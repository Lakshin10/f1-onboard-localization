"""Per-clip camera rotation from onboard video (CPU, OpenCV only).

For each clip:
  1. decode, keep every (native_fps / fps)-th frame, grayscale, resize
  2. static mask: pixels that barely change over the clip (ego car, halo,
     overlays) are excluded, because they look like "no rotation"
  3. per frame pair: Shi-Tomasi corners -> LK (forward-backward checked)
     -> essential matrix with the known intrinsics (focal 980 px at 1920 wide)
     -> recoverPose -> yaw / pitch / roll increments (degrees, yaw + = left)

Writes one <clip_id>.npz per clip into --out_dir (skips existing = resumable).

Usage:
  python extract_yaw.py --video_dir DATA/validation --out_dir feats/yaw --workers 46
  python extract_yaw.py --video_dir DATA/train --ids val_ids.txt --out_dir feats/yaw --workers 46
"""
import argparse
import glob
import os
import sys
import time
import multiprocessing as mp

import cv2
import numpy as np

cv2.setNumThreads(1)

ARGS = None


def decode(path, fps_out, width):
    cap = cv2.VideoCapture(path)
    native = cap.get(cv2.CAP_PROP_FPS) or 50.0
    step = max(1, int(round(native / fps_out)))
    frames, times, i = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            h, w = fr.shape[:2]
            scale = width / w
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            frames.append(g)
            times.append(i / native)
        i += 1
    cap.release()
    return frames, np.array(times), native, (scale if frames else 1.0), i


def windowed_masks(frames, fps_eff, win_s=2.0):
    """One static mask per ~win_s window, so scenery that sits still on a
    straight is not masked during the following corner. Returns a list with
    one mask per frame (pair index i uses masks[i])."""
    n = len(frames)
    w = max(10, int(round(win_s * fps_eff)))
    starts = list(range(0, n, w))
    if len(starts) > 1 and n - starts[-1] < w // 2:
        starts.pop()  # merge a short tail into the previous window
    out = [None] * n
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        m = static_mask(frames[s:e], fps_eff)
        for i in range(s, e):
            out[i] = m
    return out


def static_mask(frames, fps_eff, thresh=3.0, persist=0.8):
    """True where usable (moving scene); False on camera-rigid pixels.

    Two cues, OR-ed:
      * edge persistence: an edge at the same pixel in >= `persist` of the
        sampled frames is car body / halo / broadcast logo. Robust to the
        reflections and shadows that sweep over the car.
      * intensity: pixels whose brightness barely changes (plain bodywork).
    """
    n = len(frames)
    idx = np.linspace(0, n - 1, num=min(40, n), dtype=int)
    acc = np.zeros(frames[0].shape, np.float32)
    for i in idx:
        g = cv2.GaussianBlur(frames[i], (3, 3), 0)
        mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
                            cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        acc += mag > max(float(np.percentile(mag, 75)), 25.0)
    edge_static = (acc / len(idx)) >= persist
    gap = max(1, int(round(0.4 * fps_eff)))
    idx2 = np.linspace(0, n - 1 - gap, num=min(40, max(1, n - gap)), dtype=int)
    diffs = []
    for i in idx2:
        a = cv2.GaussianBlur(frames[i], (5, 5), 0).astype(np.int16)
        b = cv2.GaussianBlur(frames[min(i + gap, n - 1)], (5, 5), 0).astype(np.int16)
        diffs.append(np.abs(a - b).astype(np.uint8))
    int_static = np.median(np.stack(diffs), axis=0) < thresh
    static = (edge_static | int_static).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    static = cv2.morphologyEx(static, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    static = cv2.morphologyEx(static, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    static = cv2.dilate(static, k, iterations=2)                # grow car region
    usable = static == 0
    b = 8
    usable[:b] = usable[-b:] = False
    usable[:, :b] = usable[:, -b:] = False
    return usable


def rot_to_ypr(R):
    """OpenCV camera frame (x right, y down, z fwd). R maps frame-1 coords to
    frame-2 coords. Camera turning left by th gives R = Ry(th)."""
    yaw = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-R[1, 2], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[1, 1]))
    return yaw, pitch, roll


def process(path):
    a = ARGS
    cid = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(a.out_dir, cid + ".npz")
    if os.path.exists(out):
        return cid, "skip", 0.0
    t0 = time.time()
    try:
        frames, times, native, scale, nraw = decode(path, a.fps, a.width)
        n = len(frames)
        if n < 3:
            np.savez_compressed(out, t=times, yaw=np.zeros(0), ok=np.zeros(0, bool), error="too few frames")
            return cid, "fail", time.time() - t0
        fps_eff = (n - 1) / max(times[-1] - times[0], 1e-6)
        h, w = frames[0].shape
        f = a.focal * scale
        K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]])
        masks = windowed_masks(frames, fps_eff)
        masks_u8 = {id(m): m.astype(np.uint8) * 255 for m in masks}
        usable = masks[len(masks) // 2]
        m = n - 1
        yaw = np.zeros(m); pitch = np.zeros(m); roll = np.zeros(m)
        ninl = np.zeros(m, np.int32); okv = np.zeros(m, bool)
        tdir = np.zeros((m, 3)); flow = np.zeros(m)
        for i in range(m):
            p0 = cv2.goodFeaturesToTrack(frames[i], maxCorners=a.max_corners, qualityLevel=0.005,
                                         minDistance=7, blockSize=7, mask=masks_u8[id(masks[i])])
            if p0 is None or len(p0) < 20:
                continue
            p1, st, _ = cv2.calcOpticalFlowPyrLK(frames[i], frames[i + 1], p0, None,
                                                 winSize=(21, 21), maxLevel=4)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(frames[i + 1], frames[i], p1, None,
                                                  winSize=(21, 21), maxLevel=4)
            fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
            mag = np.linalg.norm((p1 - p0).reshape(-1, 2), axis=1)
            # near-zero motion = camera-rigid (car/overlay) or uninformative
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0) & (mag > a.min_flow)
            q0 = p0.reshape(-1, 2)[good]; q1 = p1.reshape(-1, 2)[good]
            if len(q0) < 15:
                continue
            flow[i] = np.median(np.linalg.norm(q1 - q0, axis=1))
            E, em = cv2.findEssentialMat(q0, q1, K, method=cv2.RANSAC, prob=0.999, threshold=0.75)
            if E is None or E.shape != (3, 3):
                continue
            nin, R, t, pm = cv2.recoverPose(E, q0, q1, K, mask=em)
            if nin < 12:
                continue
            yaw[i], pitch[i], roll[i] = rot_to_ypr(R)
            tdir[i] = t.ravel(); ninl[i] = nin; okv[i] = True
        np.savez_compressed(out, t=times, yaw=yaw, pitch=pitch, roll=roll, ok=okv, ninl=ninl,
                            tdir=tdir, flow=flow, usable_frac=float(np.mean([m.mean() for m in masks])), native_fps=native,
                            n_raw_frames=nraw, focal_scaled=f)
        if a.debug_dir and len(glob.glob(os.path.join(a.debug_dir, "*.png"))) < a.debug_n:
            vis = cv2.cvtColor(frames[0], cv2.COLOR_GRAY2BGR)
            vis[~usable] = (0.4 * vis[~usable] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
            cv2.imwrite(os.path.join(a.debug_dir, cid + "_mask.png"), vis)
        return cid, "ok", time.time() - t0
    except Exception as e:  # keep the batch going
        print(f"[error] {cid}: {e!r}", flush=True)
        return cid, "fail", time.time() - t0


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ids", default=None, help="optional txt of clip ids to process")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--focal", type=float, default=980.0, help="focal in px at native width")
    ap.add_argument("--max_corners", type=int, default=600)
    ap.add_argument("--min_flow", type=float, default=0.25, help="px at --width; drop slower points")
    ap.add_argument("--debug_dir", default=None)
    ap.add_argument("--debug_n", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ARGS = ap.parse_args()
    os.makedirs(ARGS.out_dir, exist_ok=True)
    if ARGS.debug_dir:
        os.makedirs(ARGS.debug_dir, exist_ok=True)

    if ARGS.ids:
        ids = [l.strip() for l in open(ARGS.ids) if l.strip()]
        paths = [os.path.join(ARGS.video_dir, i + ".mp4") for i in ids]
        paths = [p for p in paths if os.path.exists(p)]
    else:
        paths = sorted(glob.glob(os.path.join(ARGS.video_dir, "*.mp4")))
    if ARGS.limit:
        paths = paths[:ARGS.limit]
    todo = [p for p in paths if not os.path.exists(
        os.path.join(ARGS.out_dir, os.path.splitext(os.path.basename(p))[0] + ".npz"))]
    print(f"[yaw] {len(paths)} clips, {len(paths)-len(todo)} already done, {len(todo)} to do, "
          f"{ARGS.workers} workers", flush=True)
    t0 = time.time(); done = 0; fails = 0
    with mp.get_context("fork").Pool(ARGS.workers) as pool:
        for cid, status, dt in pool.imap_unordered(process, todo, chunksize=2):
            done += 1; fails += status == "fail"
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                eta = el / done * (len(todo) - done)
                print(f"[yaw] {done}/{len(todo)} ({100*done/len(todo):.1f}%)  fails={fails}  "
                      f"elapsed {el/60:.1f} min  ETA {eta/60:.1f} min", flush=True)
    print("[yaw] finished", flush=True)


if __name__ == "__main__":
    sys.exit(main())
