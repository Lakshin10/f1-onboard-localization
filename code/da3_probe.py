"""Depth Anything 3 camera-pose yaw for onboard clips, compared with telemetry and with our learned yaw.

DA3 (any-view mode) predicts camera extrinsics for a set of frames. We decode each clip at --fps,
run DA3 on windows of --win frames that share their end frames, take the relative rotation between
consecutive frames, and read the yaw (rotation about the camera's vertical axis).

Probe (held-out clips with telemetry):
  python da3_probe.py --data_dir ../data --ids ../feats/fs14_unknown.txt --n 150 \
      --model /scratch/ln2614/f1/hf/DA3-LARGE-1.1 --configs c60,c100,c60ray --ours ../feats/yaw_mix3_h \
      --out_dir ../feats/da3_probe
Writes per config: <out_dir>/<config>/<clip>.npz (frame times, cumulative heading) and, when --ours is given,
a yaw file on our 40 ms grid (<out_dir>/<config>_yaw/<clip>.npz, speed copied from --ours) usable by match.py.
Prints heading-error tables (DA3 raw, DA3 with fitted gain, ours, average of both) at the end.
"""
import argparse
import re
import glob
import os
import subprocess
import sys
import time
import types
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
# DA3 imports export/visualisation and evaluation helpers we do not need: stub them so only light deps are required
_m = types.ModuleType("depth_anything_3.utils.export"); _m.export = lambda *a, **k: None
sys.modules["depth_anything_3.utils.export"] = _m
for _n in ["evo", "evo.core", "evo.core.trajectory"]:
    sys.modules.setdefault(_n, types.ModuleType(_n))
sys.modules["evo.core.trajectory"].PosePath3D = object

nfc = lambda s: unicodedata.normalize("NFC", s)
W_DEC = 672  # decode width (16:9 -> 672x378)


def find_video(data_dir, cid):
    for sp in ["train", "validation", "val", "test"]:
        p = os.path.join(data_dir, sp, cid + ".mp4")
        if os.path.exists(p):
            return p
    return None


def decode(path, fps):
    fh = 378  # 16:9 at width 672
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", f"fps={fps},scale={W_DEC}:{fh}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:"]
    raw = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True).stdout
    n = len(raw) // (W_DEC * fh * 3)
    return np.frombuffer(raw[: n * W_DEC * fh * 3], np.uint8).reshape(n, fh, W_DEC, 3)


def rel_yaw_deg(ext):
    """ext: (N,3,4) world-to-camera. Yaw of camera k relative to camera k-1, about the camera y axis."""
    R = ext[:, :3, :3].astype(np.float64)
    out = []
    for k in range(1, len(R)):
        M = R[k] @ R[k - 1].T  # maps cam(k-1) coords -> cam(k) coords
        out.append(np.degrees(np.arctan2(M[0, 2], M[2, 2])))
    return np.array(out)


def da3_heading(model, frames, win, process_res, ray):
    """Cumulative heading (deg, starts at 0) per frame; windows share their end frame."""
    n = len(frames); d = np.zeros(max(n - 1, 0))
    s = 0
    while s < n - 1:
        e = min(s + win, n)  # frames s..e-1
        idx = list(range(s, e))
        if len(idx) < 2:
            break
        p = model.inference([frames[i] for i in idx], process_res=process_res, use_ray_pose=ray)
        d[s: e - 1] = rel_yaw_deg(p.extrinsics)
        s = e - 1
    return np.concatenate([[0.0], np.cumsum(d)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--n", type=int, default=150, help="0 = all ids")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--win", type=int, default=16)
    ap.add_argument("--process_res", type=int, default=504)
    ap.add_argument("--configs", default="c60", help="cNN = keep top NN%% of the image; suffix 'ray' = ray-based pose")
    ap.add_argument("--ours", default=None, help="our yaw dir (same clips) for comparison and for the output yaw grid")
    ap.add_argument("--telemetry", default=None, help="default <data_dir>/train_telemetry.csv; 'none' to skip eval")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--decode_workers", type=int, default=6)
    ap.add_argument("--sign", type=float, default=0, help="yaw sign for the output yaw files; 0 = fit from telemetry")
    ap.add_argument("--sign_from", default=None, help="fit.json of an earlier run: take the sign of each config from it")
    ap.add_argument("--random_init", action="store_true", help="testing only: untrained model named by --model")
    a = ap.parse_args()

    import torch
    from depth_anything_3.api import DepthAnything3
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (DepthAnything3(model_name=a.model) if a.random_init else DepthAnything3.from_pretrained(a.model)).to(dev).eval()
    import logging
    logging.disable(logging.INFO)
    try:
        from depth_anything_3.utils.logger import logger as _lg
        _lg.info = lambda *x, **k: None
    except Exception:
        pass
    print(f"[da3] model {a.model} on {dev}", flush=True)

    ids = [nfc(l.strip()) for l in open(a.ids) if l.strip()]
    rng = np.random.default_rng(a.seed); rng.shuffle(ids)
    ids = [c for c in ids if find_video(a.data_dir, c)]
    if a.ours:
        ids = [c for c in ids if os.path.exists(os.path.join(a.ours, c + ".npz"))]
    if a.n > 0:
        ids = ids[: a.n]
    cfgs = [c for c in a.configs.split(",") if c]
    for c in cfgs:
        os.makedirs(os.path.join(a.out_dir, c), exist_ok=True)
        if a.ours:
            os.makedirs(os.path.join(a.out_dir, c + "_yaw"), exist_ok=True)
    print(f"[da3] {len(ids)} clips, configs {cfgs}, fps {a.fps}, win {a.win}", flush=True)

    todo = [c for c in ids if not all(os.path.exists(os.path.join(a.out_dir, g, c + ".npz")) for g in cfgs)]
    t0 = time.time()
    with ThreadPoolExecutor(a.decode_workers) as ex:
        futs = {c: ex.submit(decode, find_video(a.data_dir, c), a.fps) for c in todo[: 2 * a.decode_workers]}
        nxt = 2 * a.decode_workers
        for k, c in enumerate(todo):
            frames = futs.pop(c).result()
            if nxt < len(todo):
                futs[todo[nxt]] = ex.submit(decode, find_video(a.data_dir, todo[nxt]), a.fps); nxt += 1
            tf = np.arange(len(frames)) / a.fps
            for g in cfgs:
                keep = int(re.match(r"c(\d+)", g).group(1)) / 100.0
                ray = g.endswith("ray")
                fr = [f[: int(round(f.shape[0] * keep / 2)) * 2] for f in frames]
                h = da3_heading(model, fr, a.win, a.process_res, ray)
                np.savez_compressed(os.path.join(a.out_dir, g, c + ".npz"), t=tf, h=h)
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                el = (time.time() - t0) / 60
                print(f"[da3] {k+1}/{len(todo)} clips  {el:.1f} min  ({el / (k + 1) * 60:.1f} s/clip)", flush=True)

    def write_yaw(g, sign):
        if not a.ours:
            return
        m = 0
        for c in ids:
            f = os.path.join(a.out_dir, g, c + ".npz")
            if not os.path.exists(f):
                continue
            zz = np.load(f); z = dict(np.load(os.path.join(a.ours, c + ".npz")))
            hz = np.interp(z["t"][: len(z["yaw"]) + 1], zz["t"], sign * zz["h"])
            z["yaw"] = np.diff(hz)
            np.savez_compressed(os.path.join(a.out_dir, g + "_yaw", c + ".npz"), **z); m += 1
        print(f"[da3] {g}: wrote {m} yaw files (sign {sign:+.0f}) -> {os.path.join(a.out_dir, g + '_yaw')}", flush=True)

    import json
    if a.sign_from:
        fit = json.load(open(a.sign_from))
        for g in cfgs:
            write_yaw(g, fit[g]["sign"])
        print("[da3] signs from", a.sign_from, "-> done"); return
    tel_path = a.telemetry or os.path.join(a.data_dir, "train_telemetry.csv")
    if a.sign != 0 or tel_path == "none" or not os.path.exists(tel_path):
        for g in cfgs:
            write_yaw(g, a.sign if a.sign != 0 else 1.0)
        print("[da3] no telemetry evaluation -> done"); return
    tel = pd.read_csv(tel_path, usecols=["clip_id", "t_s", "heading_deg"])
    tel["clip_id"] = tel.clip_id.map(nfc)
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    fit = {}
    for g in cfgs:
        rows = []
        for c in ids:
            f = os.path.join(a.out_dir, g, c + ".npz")
            if c not in tel.groups or not os.path.exists(f):
                continue
            z = np.load(f); tf, h = z["t"], z["h"]
            gt = tel.get_group(c)
            ht = np.interp(tf, gt.t_s.to_numpy(), np.unwrap(np.radians(gt.heading_deg.to_numpy())) * 180 / np.pi)
            ht = ht - ht[0]
            r = dict(clip=c, h=h, ht=ht)
            if a.ours:
                zo = np.load(os.path.join(a.ours, c + ".npz"))
                ho = np.concatenate([[0.0], np.cumsum(zo["yaw"])])
                r["ho"] = np.interp(tf, zo["t"][: len(ho)], ho)
            rows.append(r)
        if not rows:
            print(f"[da3] {g}: no clips with telemetry"); continue
        H = np.concatenate([r["h"] for r in rows]); HT = np.concatenate([r["ht"] for r in rows])
        sign = 1.0 if H @ HT >= 0 else -1.0
        gain = (H @ HT) / max(H @ H, 1e-9)  # includes the sign
        def stats(key, scale=1.0, mix=False):
            rms, end = [], []
            for r in rows:
                p = r[key] * scale if not mix else 0.5 * (r["h"] * gain + r["ho"])
                rms.append(np.sqrt(np.mean((p - r["ht"]) ** 2))); end.append(abs(p[-1] - r["ht"][-1]))
            return np.median(rms), np.percentile(rms, 90), np.median(end)
        print(f"\n==== DA3 {g}: {len(rows)} clips, sign {'+' if sign > 0 else '-'}, fitted gain {gain:+.3f} ====")
        print(f"  {'':22s} head_rms_med  head_rms_p90  end_err_med (deg)")
        for name, args in [("DA3 (sign only)", ("h", sign)), ("DA3 (fitted gain)", ("h", gain))] + \
                          ([("ours", ("ho", 1.0)), ("avg DA3+ours", ("h", 1.0, True))] if a.ours else []):
            m, p90, e = stats(*args)
            print(f"  {name:22s} {m:12.2f}  {p90:12.2f}  {e:11.2f}")
            fit.setdefault(g, {"sign": sign, "gain": float(gain), "n": len(rows)})[name] = [float(m), float(p90), float(e)]
        write_yaw(g, sign)
    json.dump(fit, open(os.path.join(a.out_dir, "fit.json"), "w"), indent=1)
    print("[da3] done")


if __name__ == "__main__":
    main()
