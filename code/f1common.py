"""Shared helpers for the F1 SLAM (CS-GY 6643 Project 5) baseline.

Map loading, arc-length resampling, the competition metric (re-implemented
locally), and submission checks.
"""
import glob
import os
import unicodedata

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

# The 23 circuit ids that appear in the data (NFC). The 24th map file is a
# distractor and must never be predicted.
TRACK_IDS = [
    "2025_abu_dhabi", "2025_australian", "2025_austrian", "2025_azerbaijan",
    "2025_bahrain", "2025_belgian", "2025_british", "2025_canadian",
    "2025_chinese", "2025_dutch", "2025_emilia-romagna", "2025_hungarian",
    "2025_italian", "2025_japanese", "2025_las_vegas", "2025_mexico_city",
    "2025_miami", "2025_monaco", "2025_qatar", "2025_singapore",
    "2025_spanish", "2025_são_paulo", "2025_united_states",
]
HELDOUT_TRACKS = ["2025_dutch", "2025_miami", "2025_são_paulo"]
PATH_FRACS = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
SUB_COLS = (["clip_id", "track", "fraction_start", "fraction_end"]
            + [f"{a}{i}" for i in range(1, 7) for a in ("x", "y")])


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


# ----------------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------------
def load_maps(tracks_dir, verbose=True):
    """Return {track_id (NFC): DataFrame[fraction, x_m, y_m]} for the 23 ids."""
    maps = {}
    for f in sorted(glob.glob(os.path.join(tracks_dir, "*.csv"))):
        df = pd.read_csv(f, encoding="utf-8")
        tid = nfc(df["track"].iloc[0])
        if tid not in TRACK_IDS:
            if verbose:
                print(f"[maps] ignoring map not in the 23 data circuits: {tid} ({os.path.basename(f)})")
            continue
        df = df.sort_values("fraction").reset_index(drop=True)
        maps[tid] = df[["fraction", "x_m", "y_m"]].astype(float)
    missing = [t for t in TRACK_IDS if t not in maps]
    if missing:
        print(f"[maps] WARNING missing maps for: {missing}")
    return maps


def raw_arclength(df):
    xy = df[["x_m", "y_m"]].to_numpy()
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def circ_smooth(a, sigma):
    """Gaussian smoothing of a closed-loop signal (no duplicated end point)."""
    if sigma <= 0:
        return a
    return gaussian_filter1d(a, sigma, mode="wrap")


class TrackGeom:
    """A circuit resampled at uniform arc length (ds metres)."""

    def __init__(self, tid, df, ds=1.0, sigma_xy_m=3.0, sigma_kappa_m=8.0):
        self.tid = tid
        s_raw = raw_arclength(df)
        self.L = float(s_raw[-1])                # the metric's map length
        self.frac_raw = df["fraction"].to_numpy()
        self.s_raw = s_raw
        n = int(np.floor(self.L / ds))
        s = np.arange(n) * ds                     # closed loop, last point excluded
        x = np.interp(s, s_raw, df["x_m"].to_numpy())
        y = np.interp(s, s_raw, df["y_m"].to_numpy())
        xs = circ_smooth(x, sigma_xy_m / ds)
        ys = circ_smooth(y, sigma_xy_m / ds)
        dx = np.gradient(np.concatenate([xs[-2:], xs, xs[:2]]))[2:-2]
        dy = np.gradient(np.concatenate([ys[-2:], ys, ys[:2]]))[2:-2]
        psi = np.unwrap(np.arctan2(dy, dx))
        # close the loop: append the end point s = L
        self.ds = ds
        self.s = np.append(s, self.L)
        self.x = np.append(x, x[0])
        self.y = np.append(y, y[0])
        total_turn = psi[-1] - psi[0] + np.angle(np.exp(1j * (psi[0] - psi[-1])))
        self.psi = np.append(psi, psi[0] + total_turn)   # radians, unwrapped
        self.total_turn_deg = float(np.degrees(total_turn))
        dpsi = np.diff(np.unwrap(np.append(psi, psi[0]))) / ds
        kappa = circ_smooth(dpsi, sigma_kappa_m / ds)
        self.kappa = np.append(kappa, kappa[0])          # 1/m, + = left

    def frac_to_s(self, f):
        return np.interp(f, self.frac_raw, self.s_raw)

    def s_to_frac(self, s):
        return np.interp(s, self.s_raw, self.frac_raw)

    def xy_at(self, s):
        return np.interp(s, self.s, self.x), np.interp(s, self.s, self.y)


# ----------------------------------------------------------------------------
# Metric (local re-implementation of the Kaggle scorer)
# ----------------------------------------------------------------------------
def similarity_fit(P, Q):
    """Fit s*R*P + t to Q (rotation, scale, translation; no reflection).
    P, Q: (n, 2). Returns the fitted copy of P."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    varp = (Pc ** 2).sum()
    if varp < 1e-12:
        return np.repeat(mq[None], len(P), 0)
    U, S, Vt = np.linalg.svd(Qc.T @ Pc)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, d])
    R = U @ D @ Vt
    scale = (S * np.diag(D)).sum() / varp
    return scale * Pc @ R.T + mq


def path_error(pred6, true6, length_mode="six"):
    """Relative path error. length_mode 'six' = polyline through the six true
    points (assumption; the full-clip length is the other reading)."""
    fit = similarity_fit(pred6, true6)
    rmse = np.sqrt(((fit - true6) ** 2).sum(1).mean())
    length = np.linalg.norm(np.diff(true6, axis=0), axis=1).sum()
    return rmse / max(length, 5.0)


def clip_score(track_ok, e_start_m, e_span_m, e_path_rel):
    if not track_ok:
        return 0.0, 0.0, 0.0, 0.0
    s_start = max(0.0, 1 - e_start_m / 100.0)
    s_span = max(0.0, 1 - e_span_m / 60.0)
    s_path = max(0.0, 1 - e_path_rel / 0.20)
    return 0.10 + 0.25 * s_start + 0.15 * s_span + 0.50 * s_path, s_start, s_span, s_path


def true_path_points(tel_clip, duration):
    """Six true path points from a clip's telemetry rows (sorted by t_s)."""
    t = tel_clip["t_s"].to_numpy()
    tq = PATH_FRACS * duration
    return np.stack([np.interp(tq, t, tel_clip["x_m"].to_numpy()),
                     np.interp(tq, t, tel_clip["y_m"].to_numpy())], 1)


def score_predictions(pred, truth, lengths, true_paths):
    """pred/truth: DataFrames indexed by clip_id. truth has track,
    fraction_start, fraction_end. lengths: {track: L}. true_paths:
    {clip_id: (6,2)}. Returns a per-clip DataFrame."""
    rows = []
    for cid, tr in truth.iterrows():
        p = pred.loc[cid]
        ok = nfc(p["track"]) == nfc(tr["track"])
        L = lengths[nfc(tr["track"])]
        e_start = L * abs(p["fraction_start"] - tr["fraction_start"])
        e_span = L * abs((p["fraction_end"] - p["fraction_start"])
                         - (tr["fraction_end"] - tr["fraction_start"]))
        pp = np.array([[p[f"x{i}"], p[f"y{i}"]] for i in range(1, 7)], float)
        if np.isnan(pp).any():
            e_path = np.inf
        else:
            e_path = path_error(pp, true_paths[cid])
        sc, ss, sp, sh = clip_score(ok, e_start, e_span, e_path)
        rows.append(dict(clip_id=cid, track=nfc(tr["track"]), track_ok=ok,
                         e_start_m=e_start, e_span_m=e_span, e_path=e_path,
                         s_start=ss, s_span=sp, s_path=sh, score=sc))
    return pd.DataFrame(rows).set_index("clip_id")


def summarize_scores(sc, label=""):
    ok = sc[sc.track_ok]
    per_track = sc.groupby("track")["score"].mean()
    print(f"\n==== local score {label} ({len(sc)} clips) ====")
    print(f"track accuracy          : {sc.track_ok.mean():.4f}")
    if len(ok):
        print(f"start error (correct trk): median {ok.e_start_m.median():7.1f} m   mean {ok.e_start_m.mean():7.1f} m")
        print(f"span  error (correct trk): median {ok.e_span_m.median():7.1f} m   mean {ok.e_span_m.mean():7.1f} m")
        print(f"path  error (correct trk): median {100*ok.e_path.median():6.2f} %   mean {100*ok.e_path.clip(upper=1).mean():6.2f} %")
        print(f"component means (correct): start {ok.s_start.mean():.3f}  span {ok.s_span.mean():.3f}  path {ok.s_path.mean():.3f}")
    print(f"SCORE  plain clip mean    : {sc.score.mean():.4f}")
    print(f"SCORE  per-track macro    : {per_track.mean():.4f}")
    print("per-track (n, track acc, score):")
    g = sc.groupby("track").agg(n=("score", "size"), acc=("track_ok", "mean"), score=("score", "mean"))
    print(g.round(3).to_string())
    return sc.score.mean()


# ----------------------------------------------------------------------------
# Submission checks
# ----------------------------------------------------------------------------
def check_submission(sub, sample_ids):
    errs = []
    if list(sub.columns) != SUB_COLS:
        errs.append(f"columns differ from {SUB_COLS}")
    if len(sub) != len(sample_ids):
        errs.append(f"{len(sub)} rows, expected {len(sample_ids)}")
    if set(sub.clip_id) != set(sample_ids) or sub.clip_id.duplicated().any():
        errs.append("clip_id set differs from sample_submission or has duplicates")
    bad = ~sub.track.map(nfc).isin(TRACK_IDS)
    if bad.any():
        errs.append(f"{bad.sum()} rows with an invalid track id")
    for c in ("fraction_start", "fraction_end"):
        if sub[c].isna().any() or (sub[c] < 0).any() or (sub[c] > 1).any():
            errs.append(f"{c} missing or outside [0,1]")
    if sub.isna().any().any():
        errs.append("empty fields present")
    print("[check] OK" if not errs else "[check] PROBLEMS:\n  " + "\n  ".join(errs))
    return not errs
