"""Diagnose per-step yaw estimators against train telemetry.

For N train clips, computes per frame step (at --fps):
  E      : essential matrix + recoverPose (what extract_yaw.py uses)
  E_clip : E, but steps with |yaw| > --max_step_deg replaced by interpolation
  FLOW   : median horizontal flow of usable features, yaw = atan(dx/f)
  FLOWUP : same, only features in the upper part of the image (far scene)
  HOMO   : RANSAC homography on upper features, R ~ K^-1 H K (rotation-only)
and compares each with the telemetry heading change over the same step.

  python diag_yaw.py --data_dir ../data --ids ../data/val_ids.txt --n 60 --workers 22
"""
import argparse
import multiprocessing as mp
import os
import time

import cv2
import numpy as np
import pandas as pd

import extract_yaw as ey

cv2.setNumThreads(1)
A = None
NAMES = ["E", "E_clip", "FLOW", "FLOWUP", "HOMO"]


def ypr_from_R(R):
    return ey.rot_to_ypr(R)[0]


def homography_yaw(q0, q1, K):
    if len(q0) < 12:
        return np.nan
    H, m = cv2.findHomography(q0, q1, cv2.RANSAC, 1.0)
    if H is None:
        return np.nan
    R = np.linalg.inv(K) @ H @ K
    R = R / np.cbrt(np.linalg.det(R))
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    return ypr_from_R(R)


def one(path):
    a = A
    cid = os.path.splitext(os.path.basename(path))[0]
    frames, times, native, scale, nraw = ey.decode(path, a.fps, a.width)
    n = len(frames)
    fps_eff = (n - 1) / max(times[-1] - times[0], 1e-6)
    h, w = frames[0].shape
    f = 980.0 * scale
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]])
    masks = ey.windowed_masks(frames, fps_eff)
    est = {k: np.full(n - 1, np.nan) for k in NAMES}
    ninl = np.zeros(n - 1)
    for i in range(n - 1):
        m = masks[i].astype(np.uint8) * 255
        p0 = cv2.goodFeaturesToTrack(frames[i], 600, 0.005, 7, mask=m, blockSize=7)
        if p0 is None or len(p0) < 20:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(frames[i], frames[i + 1], p0, None, winSize=(21, 21), maxLevel=4)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(frames[i + 1], frames[i], p1, None, winSize=(21, 21), maxLevel=4)
        fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
        d = (p1 - p0).reshape(-1, 2)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0) & (np.linalg.norm(d, axis=1) > 0.25)
        q0 = p0.reshape(-1, 2)[good]; q1 = p1.reshape(-1, 2)[good]; dd = d[good]
        if len(q0) < 15:
            continue
        # scene moves right (dx>0) when the camera turns left -> yaw + = left
        est["FLOW"][i] = np.degrees(np.arctan(np.median(dd[:, 0]) / f))
        up = q0[:, 1] < a.up_frac * h
        if up.sum() >= 10:
            est["FLOWUP"][i] = np.degrees(np.arctan(np.median(dd[up, 0]) / f))
            est["HOMO"][i] = homography_yaw(q0[up], q1[up], K)
        E, em = cv2.findEssentialMat(q0, q1, K, method=cv2.RANSAC, prob=0.999, threshold=0.75)
        if E is not None and E.shape == (3, 3):
            nin, R, t, _ = cv2.recoverPose(E, q0, q1, K, mask=em)
            est["E"][i] = ypr_from_R(R); ninl[i] = nin
    e = est["E"].copy()
    bad = np.abs(e) > a.max_step_deg
    e[bad] = np.nan
    est["E_clip"] = e
    return cid, times, est, ninl


def fill(x):
    x = x.copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    idx = np.arange(len(x))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--up_frac", type=float, default=0.40)
    ap.add_argument("--max_step_deg", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=8)
    A = ap.parse_args()
    ids = [l.strip() for l in open(A.ids) if l.strip()]
    rng = np.random.default_rng(0)
    ids = list(rng.choice(ids, size=min(A.n, len(ids)), replace=False))
    paths = [os.path.join(A.data_dir, "train", i + ".mp4") for i in ids]
    tel = pd.read_csv(f"{A.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg", "speed_mps"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    t0 = time.time()
    res = []
    with mp.get_context("fork").Pool(A.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(one, paths), 1):
            res.append(r)
            if k % 10 == 0 or k == len(paths):
                print(f"[diag] {k}/{len(paths)}  {time.time()-t0:.0f}s", flush=True)

    rows = []
    stepdump = []
    for cid, times, est, ninl in res:
        tc = tel.get_group(cid)
        ht = np.interp(times, tc.t_s.to_numpy(), tc.heading_deg.to_numpy())
        dt_true = np.diff(ht)
        vmean = tc.speed_mps.mean()
        for k in NAMES:
            x = est[k]
            nan_frac = np.isnan(x).mean()
            xf = fill(x)
            ok = np.isfinite(x)
            corr = np.corrcoef(x[ok], dt_true[ok])[0, 1] if ok.sum() > 5 and np.std(x[ok]) > 0 else np.nan
            hest = np.concatenate([[0], np.cumsum(xf)])
            rows.append(dict(clip=cid, est=k, nan=nan_frac, corr=corr,
                             step_rmse=np.sqrt(np.nanmean((x - dt_true) ** 2)),
                             big_steps=(np.abs(x[ok]) > A.max_step_deg).mean() if ok.any() else np.nan,
                             head_rms=np.sqrt(np.mean((hest - ht) ** 2)),
                             end_err=abs(hest[-1] - ht[-1]), true_turn=np.abs(dt_true).sum(),
                             gain=(xf @ dt_true) / max(xf @ xf, 1e-9), speed=vmean))
        stepdump.append(pd.DataFrame({"clip": cid, "t": times[:-1], "true": dt_true, **{k: est[k] for k in NAMES},
                                      "ninl": ninl}))
    df = pd.DataFrame(rows)
    pd.concat(stepdump).to_csv("../feats/diag_steps.csv", index=False)
    df.to_csv("../feats/diag_clips.csv", index=False)
    print("\nper-estimator medians over clips (deg; step = one frame step at --fps):")
    print(df.groupby("est")[["nan", "corr", "step_rmse", "big_steps", "head_rms", "end_err", "gain"]]
          .median().round(3).to_string())
    print("\nmean |true step| deg: %.3f   median true total turning per clip: %.1f deg"
          % (pd.concat(stepdump)["true"].abs().mean(), df[df.est == "E"].true_turn.median()))
    best = df.groupby("est").head_rms.median().idxmin()
    print(f"\nbest by median heading rms: {best}")
    print("\nworst 5 clips for E (head_rms):")
    print(df[df.est == "E"].sort_values("head_rms").tail(5)[["clip", "head_rms", "big_steps", "nan", "speed"]].to_string(index=False))


if __name__ == "__main__":
    main()
