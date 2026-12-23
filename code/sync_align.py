"""Unseen circuits: global synchronisation of clip positions across ALL test clips of a circuit.

The bank alignment places each clip against a bank built from the other clips' current positions, one clip at a time.
Here every overlapping pair of clips gives a measurement of their RELATIVE position, and all positions are solved
jointly:

 1. frame matches: every frame's top-K most similar frames of OTHER clips of the circuit (cosine, z-scored per
    frame row, z >= z_min). A match f (clip i) ~ g (clip j) says the two frames show the same spot:
        s_j - s_i = kappa_i * d_i(f) - kappa_j * d_j(g)          (d = learned cumulative distance)
 2. pair offsets: per pair, the residual against the current positions r_ij = wrap(above - (s_j - s_i)) is taken at
    the mode of its votes (+-15 m); kept if >= min_votes support it; weight = summed z of the support.
 3. solve for corrections x (x_j - x_i ~ r_ij) with an anchor x_i ~ 0 of weight lam * median node degree:
      lsq      robust least squares (IRLS, Cauchy c=30 m on edges), from x = 0
      spec     spectral (angular) synchronisation on the lap circle with the map as an extra anchor node:
               H_ji = w exp(i 2 pi (s_j - s_i) / L), leading eigenvector -> angles -> positions (handles big moves)
      spec_lsq spectral solution refined by IRLS
 4. rows: start s + x (variant 'sync') or averaged with s when within 50 m ('avg'); span and path keep the clip's
    kappa; the path is shifted with the start.

eval (leave-3-circuits-out simulation; --rows = current aligned simulation rows): grid method x lam x variant.
test: --config <json>.
"""
import argparse
import json
import os
import pickle
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import bank_align as BA
from f1common import SUB_COLS, nfc, score_predictions, true_path_points
from heldout_bank import tables
from retrieve import load_emb

G = BA.G


def wrap(x, L):
    return (x + L / 2) % L - L / 2


def pair_offsets(clips, s_cur, k_cur, L, K=8, z_min=2.5, min_votes=3, tol=15.0):
    idx = [q for q, c in enumerate(clips) if c is not None and len(c.d_f)]
    X = np.concatenate([clips[q].desc for q in idx]).astype(np.float32)
    owner = np.concatenate([np.full(len(clips[q].d_f), q) for q in idx])
    pos = np.concatenate([k_cur[q] * clips[q].d_f for q in idx])           # kappa * d at each frame
    n = len(X); votes_i, votes_j, votes_r, votes_w = [], [], [], []
    for a in range(0, n, 2048):
        S = X[a:a + 2048] @ X.T
        own = owner[a:a + 2048]
        S[own[:, None] == owner[None, :]] = -np.inf
        fin = np.where(np.isfinite(S), S, np.nan)
        mu = np.nanmean(fin, 1, keepdims=True); sd = np.nanstd(fin, 1, keepdims=True) + 1e-6
        top = np.argpartition(-S, K, axis=1)[:, :K]
        z = (np.take_along_axis(S, top, 1) - mu) / sd
        rows = np.repeat(np.arange(a, a + len(top)), K); cols = top.ravel(); zz = z.ravel()
        ok = zz >= z_min
        rows, cols, zz = rows[ok], cols[ok], zz[ok]
        i = owner[rows]; j = owner[cols]
        off = pos[rows] - pos[cols]                                           # s_j - s_i
        r = wrap(off - (np.asarray(s_cur)[j] - np.asarray(s_cur)[i]), L)
        sw = i > j                                                            # orient i < j
        i2 = np.where(sw, j, i); j2 = np.where(sw, i, j); r = np.where(sw, -r, r)
        votes_i.append(i2); votes_j.append(j2); votes_r.append(r); votes_w.append(zz)
    V = pd.DataFrame(dict(i=np.concatenate(votes_i), j=np.concatenate(votes_j), r=np.concatenate(votes_r),
                          w=np.concatenate(votes_w)))
    E = []
    for (i, j), g in V.groupby(["i", "j"], sort=False):
        if len(g) < min_votes:
            continue
        r = g.r.to_numpy(); w = g.w.to_numpy()
        sup = (np.abs(r[:, None] - r[None, :]) <= tol) * w[None, :]
        c = int(np.argmax(sup.sum(1)))
        m = np.abs(r - r[c]) <= tol
        if m.sum() < min_votes:
            continue
        E.append((i, j, float(np.average(r[m], weights=w[m])), float(w[m].sum())))
    return np.array(E, dtype=float).reshape(-1, 4)


def solve_lsq(n, E, lam, x0=None, iters=10, c=30.0):
    if not len(E):
        return np.zeros(n)
    i = E[:, 0].astype(int); j = E[:, 1].astype(int); r = E[:, 2]; w0 = E[:, 3]
    deg = np.bincount(i, w0, n) + np.bincount(j, w0, n)
    a = lam * np.median(deg[deg > 0]) if (deg > 0).any() else lam
    x = np.zeros(n) if x0 is None else x0.copy()
    for _ in range(iters):
        e = x[j] - x[i] - r
        w = w0 / (1 + (e / c) ** 2)
        A = sp.coo_matrix((np.concatenate([w, w, -w, -w]), (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))), (n, n)).tocsr()
        A = A + sp.identity(n) * a
        b = np.bincount(j, w * r, n) - np.bincount(i, w * r, n)
        x = spl.spsolve(A.tocsc(), b)
    return x


def solve_spec(n, E, lam, s_cur, L):
    """angular synchronisation of absolute positions with the map as node n (angle 0)."""
    if not len(E):
        return np.zeros(n)
    i = E[:, 0].astype(int); j = E[:, 1].astype(int); r = E[:, 2]; w0 = E[:, 3]
    s_cur = np.asarray(s_cur, float)
    deg = np.bincount(i, w0, n) + np.bincount(j, w0, n)
    a = lam * np.median(deg[deg > 0])
    dlt = s_cur[j] - s_cur[i] + r                                            # s_j - s_i measured
    ph = np.exp(2j * np.pi * dlt / L)
    an = np.arange(n)
    rr = np.concatenate([j, i, an, np.full(n, n)]); cc = np.concatenate([i, j, np.full(n, n), an])
    vv = np.concatenate([w0 * ph, w0 * np.conj(ph), a * np.exp(2j * np.pi * s_cur / L), a * np.exp(-2j * np.pi * s_cur / L)])
    H = sp.coo_matrix((vv, (rr, cc)), (n + 1, n + 1)).tocsc()
    val, vec = spl.eigsh(H, k=1, which="LA")
    v = vec[:, 0]; v = v / (v[n] / max(abs(v[n]), 1e-12))
    s_new = (np.angle(v[:n]) % (2 * np.pi)) * L / (2 * np.pi)
    return wrap(s_new - s_cur, L)


def run(clips, s_cur, k_cur, L, E, method, lam):
    n = len(clips)
    if method == "lsq":
        return solve_lsq(n, E, lam)
    x = solve_spec(n, E, lam, s_cur, L)
    if method == "spec_lsq":
        x = solve_lsq(n, E, lam, x0=x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--rows", required=True, help="current aligned rows (start, end, path) of the clips")
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="lsq,spec,spec_lsq")
    ap.add_argument("--lams", default="0.1,0.3,1,3")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--z_min", type=float, default=2.5)
    ap.add_argument("--min_votes", type=int, default=3)
    ap.add_argument("--weights", default="../feats/w_ho.csv")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    t0 = time.time()
    pri = pickle.load(open(a.priors, "rb")); trk = tables(pri)
    rows = pd.read_csv(a.rows, encoding="utf-8"); rows["track"] = rows.track.map(nfc)
    tracks = [nfc(t) for t in a.tracks.split(",") if t]
    E_ = load_emb(a.emb); pos = {c: i for i, c in enumerate(E_["clips"])}
    G.update(trk=trk, clip_of={})
    circ = {}
    for t in tracks:
        sub = rows[rows.track == t].reset_index(drop=True); L = trk[t]["L"]
        clips = [BA.prep_clip(c, trk[t], a.yaw_dir, E_, pos) for c in sub.clip_id]
        s_cur = (sub.fraction_start.to_numpy() * L)
        span = np.clip(sub.fraction_end.to_numpy() - sub.fraction_start.to_numpy(), 0, None) * L
        k_cur = np.array([np.clip(sp_ / c.D, 0.85, 1.15) if c is not None and c.D > 1 else 1.0 for c, sp_ in zip(clips, span)])
        for c in clips:
            if c is not None:
                G["clip_of"][c.cid] = c
        tE = time.time()
        Ep = pair_offsets(clips, s_cur, k_cur, L, a.K, a.z_min, a.min_votes)
        nz = np.abs(Ep[:, 2]) > 30 if len(Ep) else np.zeros(0, bool)
        print(f"[sync] {t}: {len(sub)} clips, {len(Ep)} pair offsets (|r| > 30 m: {nz.mean()*100 if len(Ep) else 0:.1f}%), "
              f"clips with >= 1 pair {len(np.unique(Ep[:, :2])) if len(Ep) else 0}  ({time.time()-tE:.0f} s)", flush=True)
        circ[t] = dict(sub=sub, clips=clips, s_cur=s_cur, k_cur=k_cur, L=L, E=Ep)
    del E_

    def rows_of(method, lam, variant):
        sol = {}
        for t, C in circ.items():
            x = run(C["clips"], C["s_cur"], C["k_cur"], C["L"], C["E"], method, lam)
            for q, c in enumerate(C["clips"]):
                if c is None:
                    continue
                s0 = C["s_cur"][q]; sn = (s0 + x[q]) % C["L"]
                if variant == "avg":
                    sn = (s0 + 0.5 * x[q]) % C["L"] if abs(x[q]) <= 50 else sn
                sol[c.cid] = (sn, C["k_cur"][q], sn)
        return BA.rows_for(rows, sol), sol

    if a.mode == "test":
        cj = json.load(open(a.config))
        out, sol = rows_of(cj["method"], cj["lam"], cj["variant"])
        out.to_csv(a.out, index=False, encoding="utf-8")
        mv = (out.set_index("clip_id").fraction_start - rows.set_index("clip_id").fraction_start.reindex(out.clip_id).values).abs()
        print(f"[sync] test {cj}: {len(out)} rows -> {a.out}; start moved > 0.005 lap for {(mv > 0.005).sum()} clips")
        return

    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); train["track"] = train.track.map(nfc)
    ids = rows.clip_id.tolist(); truth = train.set_index("clip_id").loc[ids]
    lengths = {t: r["geom"].L for t, r in pri["tracks"].items()}
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    w = pd.read_csv(a.weights).set_index("clip_id").w if os.path.exists(a.weights) else None

    def summ(df, name):
        sc = score_predictions(df.set_index("clip_id"), truth, lengths, tps); ok = sc[sc.track_ok]
        ww = w.reindex(sc.index).fillna(0).to_numpy() if w is not None else np.ones(len(sc))
        per = {t: sc[sc.track == t].score.mean() for t in tracks}
        return dict(run=name, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), start_med=ok.e_start_m.median(),
                    start_gt100=(ok.e_start_m > 100).mean(), span_med=ok.e_span_m.median(), s_start=ok.s_start.mean(),
                    s_span=ok.s_span.mean(), s_path=ok.s_path.mean(), **{"sc_" + t[5:9]: v for t, v in per.items()})
    tab = [summ(rows[SUB_COLS], "input")]
    store = {}
    for m in a.methods.split(","):
        for lam in [float(x) for x in a.lams.split(",")]:
            for v in ("sync", "avg"):
                name = f"{m}_l{lam:g}_{v}"
                df, _ = rows_of(m, lam, v); store[name] = (m, lam, v, df)
                tab.append(summ(df, name))
        print(f"[sync] method {m} scored ({(time.time()-t0)/60:.1f} min)", flush=True)
    T = pd.DataFrame(tab)
    pd.set_option("display.width", 250)
    print("\n==== global synchronisation on the held-out simulation (input = current aligned rows) ====")
    print(T.round(4).sort_values("score_w", ascending=False).to_string(index=False))
    b = T.iloc[1:].sort_values("score_w").iloc[-1]; m, lam, v, df = store[b.run]
    per_ok = all(b["sc_" + t[5:9]] >= T.iloc[0]["sc_" + t[5:9]] for t in tracks)
    json.dump(dict(method=m, lam=lam, variant=v, score_w=float(b.score_w), input_w=float(T.iloc[0].score_w), per_ok=bool(per_ok)),
              open(a.out.replace(".csv", "_best.json"), "w"), indent=1)
    df.to_csv(a.out, index=False, encoding="utf-8")
    print(f"\n[sync] best {b.run}: weighted {b.score_w:.4f} vs input {T.iloc[0].score_w:.4f} ({b.score_w - T.iloc[0].score_w:+.4f}); "
          f"all circuits improved: {per_ok}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
