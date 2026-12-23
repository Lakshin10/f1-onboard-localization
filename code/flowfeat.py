"""Dense-flow masks, yaw estimators and per-step features (CPU).

Dense optical flow (OpenCV DIS) on 320x180 frames at --fps.

Masks (True = usable scene pixel):
  A_current : extract_yaw.py windowed edge/intensity mask
  B_motion  : pixels whose 90th-percentile flow over the whole clip stays
              below --static_px (never moves = car body / broadcast logo)
  C_top     : top 33% of the image only (crude reference)
  D_mot_top : B_motion and top 45%
  E_Aglob_and_B : B_motion and a strict whole-clip edge/intensity persistence
              mask (catches thin static structures that dense flow smears)
  F_E_top   : E and top 45%
All masks are additionally gated per frame by texture (gradient > 20), since
dense flow on featureless pixels is only interpolated. extract: B_motion +
texture for cell features and speed cues, plus rotation estimates under D.

Yaw estimators per frame step:
  FLOWUP : median horizontal flow of usable pixels in the top 40%, atan(u/f)
  ROT3   : depth-free rotation fit assuming forward translation. With
           normalised coords (x, y) and flow (u, v):
               y*u - x*v = -x*wx - y*wy + (x^2 + y^2)*wz
           (translation parallax cancels exactly). Robust IRLS; yaw = -wy.

Modes:
  diag    : compare masks x estimators against telemetry on N train clips
  extract : per-step feature matrix for every clip of a split -> npz per clip
"""
import argparse
import glob
import multiprocessing as mp
import os
import time

import cv2
import numpy as np
import pandas as pd

import extract_yaw as ey

cv2.setNumThreads(1)
A = None
FW, FH = 320, 180
F_SMALL = 980.0 * FW / 1920.0
GR, GC = 6, 8
XS = ((np.arange(FW) + 0.5) - FW / 2) / F_SMALL
YS = ((np.arange(FH) + 0.5) - FH / 2) / F_SMALL
XX, YY = np.meshgrid(XS, YS)
SUB = (slice(2, FH, 4), slice(2, FW, 4))          # sample grid for the fits
GLOBAL_NAMES = ["wx", "wy", "wz", "yaw_rot3", "yaw_flowup", "gp_speed", "exp_up", "mean_mag", "usable",
                "D_wx", "D_wy", "D_wz", "D_yaw_rot3", "D_yaw_flowup", "D_usable"]


def load_clip(path, fps):
    frames, times, native, scale, nraw = ey.decode(path, fps, 640)
    small = [cv2.resize(f, (FW, FH), interpolation=cv2.INTER_AREA) for f in frames]
    return frames, small, times, native, nraw


def texture_masks(small, thr=20.0):
    out = []
    for g in small:
        b = cv2.GaussianBlur(g, (3, 3), 0)
        mag = cv2.magnitude(cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3))
        out.append(mag > thr)
    return out


def a_global_small(frames, times, persist=0.9):
    """Edge/intensity persistence over the WHOLE clip (strict): catches thin
    camera-rigid structures (halo pillar edges) that dense flow smears over."""
    fps_eff = (len(frames) - 1) / max(times[-1] - times[0], 1e-6)
    m = ey.static_mask(frames, fps_eff, persist=persist)
    return cv2.resize(m.astype(np.uint8), (FW, FH), interpolation=cv2.INTER_NEAREST) > 0


def a_masks_small(frames, times):
    fps_eff = (len(frames) - 1) / max(times[-1] - times[0], 1e-6)
    mA = ey.windowed_masks(frames, fps_eff)
    cache = {}
    out = []
    for m in mA:
        k = id(m)
        if k not in cache:
            cache[k] = cv2.resize(m.astype(np.uint8), (FW, FH), interpolation=cv2.INTER_NEAREST) > 0
        out.append(cache[k])
    return out


def dense_flows(small):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return np.stack([dis.calc(small[i], small[i + 1], None) for i in range(len(small) - 1)])


def motion_mask(flows, thr, pct=90):
    mag = np.linalg.norm(flows, axis=-1)
    p = np.percentile(mag, pct, axis=0)
    static = (p < thr).astype(np.uint8)
    static = cv2.morphologyEx(static, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    static = cv2.morphologyEx(static, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    static = cv2.dilate(static, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    usable = static == 0
    usable[:4] = usable[-4:] = False
    usable[:, :4] = usable[:, -4:] = False
    return usable


def rot3(u, v, x, y, iters=4):
    """u, v, x, y: 1-D normalised. Returns (wx, wy, wz) radians per step."""
    if len(u) < 30:
        return np.nan, np.nan, np.nan
    Am = np.stack([-x, -y, x * x + y * y], 1)
    b = y * u - x * v
    w = np.ones(len(b))
    sol = np.zeros(3)
    for _ in range(iters):
        sw = np.sqrt(w)
        sol, *_ = np.linalg.lstsq(Am * sw[:, None], b * sw, rcond=None)
        r = np.abs(Am @ sol - b)
        s = 1.4826 * np.median(r) + 1e-9
        w = np.minimum(1.0, 1.5 * s / np.maximum(r, 1e-12))   # Huber weights
    return tuple(sol)


def step_estimates(fl, usable):
    """fl: (H,W,2) pixel flow for one step. Returns dict of globals."""
    u = fl[..., 0] / F_SMALL
    v = fl[..., 1] / F_SMALL
    m = usable[SUB]
    us, vs, xs, ys = u[SUB][m], v[SUB][m], XX[SUB][m], YY[SUB][m]
    wx, wy, wz = rot3(us, vs, xs, ys)
    up = m & (np.arange(FH)[SUB[0]][:, None] < 0.40 * FH)
    yaw_fu = np.degrees(np.arctan(np.median(u[SUB][up]))) if up.sum() >= 10 else np.nan
    gp = exp_up = np.nan
    if np.isfinite(wy):
        ur = xs * ys * wx - (1 + xs ** 2) * wy + ys * wz
        vr = (1 + ys ** 2) * wx - xs * ys * wy - xs * wz
        ut, vt = us - ur, vs - vr
        rr = xs ** 2 + ys ** 2
        ok = rr > 0.15 ** 2
        sdiv = np.where(ok, (xs * ut + ys * vt) / np.maximum(rr, 1e-9), np.nan)
        road = ok & (ys > 0.08)
        if road.sum() >= 10:
            gp = np.nanmedian(sdiv[road] / ys[road])      # ~ forward travel / camera height
        upp = ok & (ys < -0.05)
        if upp.sum() >= 10:
            exp_up = np.nanmedian(sdiv[upp])
    mag = np.linalg.norm(fl, axis=-1)
    return dict(wx=np.degrees(wx), wy=np.degrees(wy), wz=np.degrees(wz),
                yaw_rot3=-np.degrees(wy), yaw_flowup=yaw_fu, gp_speed=gp, exp_up=exp_up,
                mean_mag=float(mag[usable].mean()) if usable.any() else np.nan,
                usable=float(usable.mean()))


def cell_features(flows, usable):
    m = flows.shape[0]
    U = np.where(usable, flows[..., 0], np.nan).reshape(m, GR, FH // GR, GC, FW // GC)
    V = np.where(usable, flows[..., 1], np.nan).reshape(m, GR, FH // GR, GC, FW // GC)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        cu = np.nanmedian(U, axis=(2, 4)).reshape(m, -1)
        cv = np.nanmedian(V, axis=(2, 4)).reshape(m, -1)
    frac = usable.reshape(m, GR, FH // GR, GC, FW // GC).mean(axis=(2, 4)).reshape(m, -1)
    return np.nan_to_num(cu), np.nan_to_num(cv), frac


# ----------------------------------------------------------------------------
def diag_one(path):
    a = A
    cid = os.path.splitext(os.path.basename(path))[0]
    frames, small, times, native, nraw = load_clip(path, a.fps)
    fl = dense_flows(small)
    tex = texture_masks(small)
    mA = a_masks_small(frames, times)
    Ag = a_global_small(frames, times)
    B = motion_mask(fl, a.static_px)
    rows = np.arange(FH)[:, None]
    C = np.repeat(rows < 0.33 * FH, FW, 1)
    D = B & np.repeat(rows < 0.45 * FH, FW, 1)
    out = {}
    for name in ["A_current", "B_motion", "C_top", "D_mot_top", "E_Aglob_and_B", "F_E_top"]:
        yr, yf = [], []
        for i in range(len(fl)):
            mk = {"A_current": mA[i], "B_motion": B, "C_top": C, "D_mot_top": D,
                  "E_Aglob_and_B": Ag & B, "F_E_top": Ag & D}[name]
            e = step_estimates(fl[i], mk & tex[i])
            yr.append(e["yaw_rot3"]); yf.append(e["yaw_flowup"])
        out[name] = (np.array(yr), np.array(yf), float(B.mean()) if name == "B_motion" else np.nan)
    return cid, times, out, B


def fill(x):
    x = np.asarray(x, float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    i = np.arange(len(x))
    x[~ok] = np.interp(i[~ok], i[ok], x[ok])
    return x


def run_diag():
    ids = [l.strip() for l in open(A.ids) if l.strip()]
    rng = np.random.default_rng(0)
    ids = list(rng.choice(ids, size=min(A.n, len(ids)), replace=False))
    paths = [os.path.join(A.data_dir, "train", i + ".mp4") for i in ids]
    tel = pd.read_csv(f"{A.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "heading_deg"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    t0 = time.time(); res = []
    with mp.get_context("fork").Pool(A.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(diag_one, paths), 1):
            res.append(r)
            if k % 10 == 0 or k == len(paths):
                print(f"[diag] {k}/{len(paths)}  {time.time()-t0:.0f}s", flush=True)
    os.makedirs(A.debug_dir, exist_ok=True)
    recs = []
    for cid, times, out, B in res:
        tc = tel.get_group(cid)
        ht = np.interp(times, tc.t_s.to_numpy(), tc.heading_deg.to_numpy())
        dt = np.diff(ht)
        for mname, (yr, yf, _) in out.items():
            for ename, x in [("ROT3", yr), ("FLOWUP", yf)]:
                recs.append(dict(clip=cid, mask=mname, est=ename, x=x, dt=dt, ht=ht))
        if len(glob.glob(os.path.join(A.debug_dir, "*.png"))) < 20:
            img = cv2.resize(load_clip(os.path.join(A.data_dir, "train", cid + ".mp4"), 2)[1][0], (FW * 2, FH * 2))
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            bb = cv2.resize(B.astype(np.uint8), (FW * 2, FH * 2), interpolation=cv2.INTER_NEAREST) == 0
            vis[bb] = (0.4 * vis[bb] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            cv2.imwrite(os.path.join(A.debug_dir, cid + "_motionmask.png"), vis)
    df = pd.DataFrame(recs)
    rows = []
    for (mname, ename), g in df.groupby(["mask", "est"]):
        X = np.concatenate([fill(x) for x in g.x]); Y = np.concatenate(list(g.dt))
        gain = (X @ Y) / max(X @ X, 1e-9)
        corr = np.corrcoef(X, Y)[0, 1]
        hr, hrg = [], []
        for x, ht in zip(g.x, g.ht):
            h = np.concatenate([[0], np.cumsum(fill(x))])
            hr.append(np.sqrt(np.mean((h - ht) ** 2)))
            hrg.append(np.sqrt(np.mean((gain * h - ht) ** 2)))
        nanf = np.mean([np.isnan(x).mean() for x in g.x])
        rows.append(dict(mask=mname, est=ename, corr=corr, gain=gain, head_rms=np.median(hr),
                         head_rms_after_gain=np.median(hrg), nan=nanf))
    t = pd.DataFrame(rows).sort_values("head_rms_after_gain")
    print("\n(steps pooled over clips; head_rms = median per-clip heading RMS in deg)")
    print(t.round(3).to_string(index=False))
    print(f"\nmotion-mask debug PNGs -> {A.debug_dir}")


# ----------------------------------------------------------------------------
def extract_one(path):
    a = A
    cid = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(a.out_dir, cid + ".npz")
    if os.path.exists(out):
        return cid, "skip"
    try:
        frames, small, times, native, nraw = load_clip(path, a.fps)
        if len(small) < 3:
            return cid, "fail"
        fl = dense_flows(small)
        tex = texture_masks(small)
        B = motion_mask(fl, a.static_px)
        Dm = B & np.repeat(np.arange(FH)[:, None] < 0.45 * FH, FW, 1)
        M = np.stack([B & tex[i] for i in range(len(fl))])
        G = []
        for i in range(len(fl)):
            e = step_estimates(fl[i], M[i])
            d = step_estimates(fl[i], Dm & tex[i])
            e.update({"D_" + k: d[k] for k in ["wx", "wy", "wz", "yaw_rot3", "yaw_flowup", "usable"]})
            G.append([e[k] for k in GLOBAL_NAMES])
        G = np.array(G, np.float32)
        cu, cv, fr = cell_features(fl, M)
        X = np.concatenate([np.nan_to_num(G), cu, cv, fr], 1).astype(np.float32)
        np.savez_compressed(out, X=X, t=times, n_raw_frames=nraw, native_fps=native, usable=M.mean())
        return cid, "ok"
    except Exception as e:
        print(f"[error] {cid}: {e!r}", flush=True)
        return cid, "fail"


def run_extract():
    os.makedirs(A.out_dir, exist_ok=True)
    if A.ids:
        ids = [l.strip() for l in open(A.ids) if l.strip()]
        paths = [os.path.join(A.video_dir, i + ".mp4") for i in ids]
        paths = [p for p in paths if os.path.exists(p)]
    else:
        paths = sorted(glob.glob(os.path.join(A.video_dir, "*.mp4")))
    if A.limit:
        paths = paths[:A.limit]
    todo = [p for p in paths if not os.path.exists(os.path.join(A.out_dir, os.path.basename(p)[:-4] + ".npz"))]
    print(f"[feat] {len(paths)} clips, {len(todo)} to do, {A.workers} workers", flush=True)
    t0 = time.time(); fails = 0
    with mp.get_context("fork").Pool(A.workers) as pool:
        for k, (cid, st) in enumerate(pool.imap_unordered(extract_one, todo, chunksize=2), 1):
            fails += st == "fail"
            if k % 100 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[feat] {k}/{len(todo)} ({100*k/len(todo):.1f}%)  fails={fails}  elapsed {el/60:.1f} min  "
                      f"ETA {el/k*(len(todo)-k)/60:.1f} min", flush=True)
    print("[feat] finished", flush=True)


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["diag", "extract"])
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--video_dir", default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--out_dir", default="../feats/flowfeat")
    ap.add_argument("--debug_dir", default="../feats/debug_motionmask")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--static_px", type=float, default=0.35, help="flow px at 320 wide")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    A = ap.parse_args()
    run_diag() if A.mode == "diag" else run_extract()


if __name__ == "__main__":
    main()
