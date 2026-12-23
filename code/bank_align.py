"""Held-out circuits: align every clip's LEARNED cumulative distance to a bank of frame descriptors built from the
other test clips of its circuit (the seen-circuit v32 idea, with pseudo-labelled references).

Per clip i and candidate (start s, distance scale kappa), frame/step positions are s + kappa * d_i(t), d_i = integral of
the learned speed. Objective (higher = better):

  J(s, kappa) = w_app * A(s, kappa)            appearance: sum over frames of the contrast-normalised similarity of the
                                               frame to the bank bin at its position (bank built WITHOUT clip i)
              - sum_steps rho(h_i(t) - [psi(s + kappa d(t)) - psi(s)]) / (2 sigma^2)     heading (Cauchy rho, c=15)
              - w_v * sum_steps (r(t) - mean r)^2 / (2 sigma_v^2),  r = log v_learned - log v_profile(pos)   speed shape
              - ((kappa - 1) / 0.035)^2 / 2

Curriculum: round r admits the top 30/50/70/90 % clips (by mode margin of the previous round) into the bank, rebuilt
from scratch each round. A clip moves > 50 m only if the new mode beats the best position within 50 m of its current
one by > delta nats; otherwise it is refined locally. Variants per round: 'align' and 'avg' (start averaged with the
input start when they are within 50 m, like the seen-circuit svoteP).

eval (leave-3-circuits-out simulation): grid w_app x delta, every round and variant scored (plain and w_ho-weighted);
best -> <out>_best.json and rows -> <out>.
test: --config <json>, writes the new held-out rows.

  python bank_align.py --mode eval --priors ../feats/priors_val.pkl --emb "../feats/emb_cpu_train_s*of4.npz" \
     --yaw_dir ../feats/yaw_mix3_h --base ../feats/fsF_bank.csv --tracks 2025_hungarian,2025_canadian,2025_austrian \
     --out ../feats/fsK_align.csv
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import pickle
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points
from heldout_bank import load_clip, tables
from retrieve import load_emb
from speed_span import speed_curve

KAPPAS = np.round(np.arange(0.94, 1.0601, 0.02), 3)
GRID = 5.0       # m, candidate start spacing
BIN = 10.0       # m, bank bins
DT = 0.2         # s, heading / speed steps
SIG_H, C_H, SIG_V, SIG_K = 3.0, 15.0, 0.05, 0.035
ADMIT = [0.3, 0.5, 0.7, 0.9]
G = {}           # globals shared with forked workers


class CClip:
    pass


def prep_clip(cid, trk, yaw_dir, E, pos):
    sc = speed_curve(yaw_dir, cid)
    yc = load_clip(yaw_dir, cid, 1.0)
    if sc is None or yc is None or yc.spd is None or cid not in pos:
        return None
    tt, cum, dur = sc
    c = CClip(); c.cid = cid; c.dur = dur; c.tt = tt; c.cum = cum; c.D = float(np.interp(dur, tt, cum))
    ts = np.arange(0.0, dur, DT)
    c.d_s = np.interp(ts, tt, cum)
    c.h_s = np.interp(ts, yc.t, yc.h)
    c.lv_s = np.log(np.maximum(np.interp(ts, yc.spd[0], yc.spd[1]), 5.0))
    m = E["clip"] == pos[cid]
    tf = E["t"][m].astype(float); keep = tf <= dur
    x = E["emb"][m][keep].astype(np.float32)
    c.desc = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    c.d_f = np.interp(tf[keep], tt, cum)
    return c


def surface(c, trk, Z, w_app, w_v):
    """J over (kappa, s grid). Returns list of (kappa, sgrid, J)."""
    s, psi, v, L = trk["s"], trk["psi"], trk["v"], trk["L"]
    out = []
    for k in KAPPAS:
        smax = L - k * c.D
        if smax <= 0:
            continue
        sg = np.arange(0.0, smax, GRID)
        P = sg[:, None] + k * c.d_s[None, :]
        r = c.h_s[None, :] - (np.interp(P, s, psi) - np.interp(sg, s, psi)[:, None])
        J = -(C_H ** 2 * np.log1p((r / C_H) ** 2)).sum(1) / (2 * SIG_H ** 2)
        if w_v > 0:
            lr = c.lv_s[None, :] - np.log(np.interp(P, s, v))
            lr = lr - lr.mean(1, keepdims=True)
            J -= w_v * (lr ** 2).sum(1) / (2 * SIG_V ** 2)
        if Z is not None and w_app > 0 and len(c.d_f):
            b = np.clip(((sg[:, None] + k * c.d_f[None, :]) // BIN).astype(int), 0, Z.shape[1] - 1)
            J += w_app * Z[np.arange(len(c.d_f))[None, :], b].sum(1)
        J -= 0.5 * ((k - 1.0) / SIG_K) ** 2
        out.append((k, sg, J))
    return out


def bank_build(clips, cur, admitted, nb):
    Dm = next(c.desc.shape[1] for c in clips if c is not None)
    Ssum = np.zeros((nb, Dm), np.float32); W = np.zeros(nb, np.float32); own = {}
    for q in admitted:
        c = clips[q]; s0, k = cur[q]
        b = ((s0 + k * c.d_f) // BIN).astype(int)
        con = {}
        for off, w in ((-1, 0.5), (0, 1.0), (1, 0.5)):
            bb = np.clip(b + off, 0, nb - 1)
            np.add.at(Ssum, bb, w * c.desc); np.add.at(W, bb, w)
            for f, x in enumerate(bb):
                if x not in con:
                    con[x] = [np.zeros(Dm, np.float32), 0.0]
                con[x][0] += w * c.desc[f]; con[x][1] += w
        own[q] = con
    return Ssum, W, own


def bank_sim(c, q, Ssum, W, own):
    num = c.desc @ Ssum.T
    nrm = np.linalg.norm(Ssum, axis=1)
    Wq = W.copy()
    if q in own:
        bins = np.array(list(own[q].keys()))
        osum = np.stack([own[q][b][0] for b in bins]); ow = np.array([own[q][b][1] for b in bins])
        num[:, bins] -= c.desc @ osum.T
        nrm = nrm.copy(); nrm[bins] = np.linalg.norm(Ssum[bins] - osum, axis=1); Wq[bins] -= ow
    cos = num / np.maximum(nrm, 1e-6)[None, :]
    empty = Wq < 2.0
    cos[:, empty] = np.nan
    mu = np.nan_to_num(cos, nan=0.0); cnt = (~np.isnan(cos)).astype(np.float32)
    win = 51
    m1 = uniform_filter1d(mu, win, axis=1, mode="wrap"); m2 = uniform_filter1d(mu ** 2, win, axis=1, mode="wrap")
    n = np.maximum(uniform_filter1d(cnt, win, axis=1, mode="wrap"), 1e-3)
    mean = m1 / n; var = np.maximum(m2 / n - mean ** 2, 1e-6)
    Z = (np.nan_to_num(cos, nan=0.0) - mean) / np.sqrt(var)
    Z[:, empty] = 0.0
    return np.clip(Z, -3.0, 5.0)


def decide(surf, s_cur, delta):
    best = (-np.inf, None, None); loc = (-np.inf, None, None)
    for k, sg, J in surf:
        i = int(np.argmax(J))
        if J[i] > best[0]:
            best = (J[i], sg[i], k)
        near = np.abs(sg - s_cur) <= 50.0
        if near.any():
            j = int(np.argmax(np.where(near, J, -np.inf)))
            if J[j] > loc[0]:
                loc = (J[j], sg[j], k)
    if best[1] is None:
        return None
    second = -np.inf
    for k, sg, J in surf:
        far = np.abs(sg - best[1]) > 150.0
        if far.any():
            second = max(second, float(J[far].max()))
    margin = best[0] - second
    if loc[1] is None or abs(best[1] - s_cur) <= 50.0 or best[0] - loc[0] > delta:
        return best[1], best[2], margin
    return loc[1], loc[2], margin


def run_config(cfg):
    w_app, delta = cfg
    out = {}  # (round, variant) -> {cid: (s0, k)}
    for t, D in G["circuits"].items():
        trk = G["trk"][t]; clips = D["clips"]; n = len(clips); nb = int(np.ceil(trk["L"] / BIN))
        cur = {q: (D["s_init"][q], D["k_init"][q]) for q in range(n) if clips[q] is not None}
        conf = {}
        for q in cur:   # round 0: heading + speed only -> confidence
            sf = surface(clips[q], trk, None, 0.0, G["w_v"])
            r = decide(sf, cur[q][0], np.inf)
            conf[q] = r[2] if r else -np.inf
        admit = G.get("admit", ADMIT)
        rounds = 1 if w_app == 0 else len(admit)
        for r in range(1, rounds + 1):
            if w_app > 0:
                order = sorted(cur, key=lambda q: -conf[q])
                admitted = order[: int(admit[r - 1] * len(order))]
                Ssum, W, own = bank_build(clips, cur, admitted, nb)
            new, nconf = {}, {}
            for q in cur:
                Z = bank_sim(clips[q], q, Ssum, W, own) if w_app > 0 else None
                res = decide(surface(clips[q], trk, Z, w_app, G["w_v"]), cur[q][0], delta)
                if res is None:
                    new[q] = cur[q]; nconf[q] = conf[q]; continue
                new[q] = (res[0], res[1]); nconf[q] = res[2]
            cur, conf = new, nconf
            for q, (s0, k) in cur.items():
                cid = clips[q].cid
                si = D["s_init"][q]
                sa = 0.5 * (s0 + si) if abs(s0 - si) <= 50 else s0
                out.setdefault((r, "align"), {})[cid] = (s0, k, s0)
                out.setdefault((r, "avg"), {})[cid] = (sa, k, sa)
                out.setdefault((r, "hyb"), {})[cid] = (sa, k, s0)     # averaged start, path from the aligned start
        print(f"[align] cfg w_app={w_app} delta={delta}: {t} done ({n} clips)", flush=True)
    return cfg, out


def rows_for(base, sol, blend=0.0, pblend=0.0):
    """sol: cid -> (s0, kappa[, path start]). End = s0 + blend * D + (1 - blend) * kappa * D (blend pulls kappa to 1)."""
    rows = []
    for _, r in base.iterrows():
        cid = r.clip_id
        if cid not in sol:
            rows.append(r[SUB_COLS].to_dict()); continue
        t = r.track; trk = G["trk"][t]; c = G["clip_of"][cid]; v = sol[cid]
        s0, k = v[0], v[1]; sp0 = v[2] if len(v) > 2 else s0
        se = min(s0 + (blend + (1 - blend) * k) * c.D, trk["L"])
        sp = np.minimum(sp0 + (pblend + (1 - pblend) * k) * np.interp(PATH_FRACS * c.dur, c.tt, c.cum), trk["L"])
        px, py = trk["g"].xy_at(sp)
        d = dict(clip_id=cid, track=t, fraction_start=float(trk["g"].s_to_frac(s0)), fraction_end=float(trk["g"].s_to_frac(se)))
        for i in range(6):
            d[f"x{i+1}"] = float(px[i]); d[f"y{i+1}"] = float(py[i])
        rows.append(d)
    return pd.DataFrame(rows)[SUB_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--base", required=True, help="current held-out rows (clip_id, track, ...)")
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w_apps", default="0,2,5,10")
    ap.add_argument("--deltas", default="5,20")
    ap.add_argument("--w_v", type=float, default=1.0)
    ap.add_argument("--weights", default="../feats/w_ho.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--admit", default="0.3,0.5,0.7,0.9", help="share of clips admitted to the bank per round")
    ap.add_argument("--blends", default="0", help="span blends to score (0 = kappa * D, the original)")
    ap.add_argument("--pblends", default="0", help="path blends to score (kappa pulled to 1 for the path points)")
    ap.add_argument("--min_round", type=int, default=1, help="score only rounds >= this")
    ap.add_argument("--ref", default="", help="reference run name to print (e.g. the v39 configuration)")
    ap.add_argument("--sig_h", type=float, default=SIG_H)
    ap.add_argument("--c_h", type=float, default=C_H)
    ap.add_argument("--sig_k", type=float, default=SIG_K)
    a = ap.parse_args()
    globals()["SIG_H"], globals()["C_H"], globals()["SIG_K"] = a.sig_h, a.c_h, a.sig_k
    t0 = time.time()
    pri = pickle.load(open(a.priors, "rb")); trk = tables(pri)
    base = pd.read_csv(a.base, encoding="utf-8"); base["track"] = base.track.map(nfc)
    tracks = [nfc(t) for t in a.tracks.split(",") if t]
    E = load_emb(a.emb); pos = {c: i for i, c in enumerate(E["clips"])}
    G.update(trk=trk, circuits={}, clip_of={}, w_v=a.w_v, admit=[float(x) for x in a.admit.split(",")])
    for t in tracks:
        sub = base[base.track == t]
        L = trk[t]["L"]
        clips = [prep_clip(c, trk[t], a.yaw_dir, E, pos) for c in sub.clip_id]
        s_init = (sub.fraction_start.to_numpy() * L).tolist()
        k_init = []
        for c, fs, fe in zip(clips, sub.fraction_start, sub.fraction_end):
            k_init.append(float(np.clip((fe - fs) * L / c.D, KAPPAS[0], KAPPAS[-1])) if c is not None and c.D > 1 else 1.0)
        for c in clips:
            if c is not None:
                G["clip_of"][c.cid] = c
        G["circuits"][t] = dict(clips=clips, s_init=s_init, k_init=k_init)
        print(f"[align] {t}: {len(sub)} clips, {sum(c is not None for c in clips)} usable", flush=True)
    del E
    if a.mode == "test":
        cfgj = json.load(open(a.config))
        if "admit" in cfgj:
            G["admit"] = cfgj["admit"]
        for kk, gg in (("sig_h", "SIG_H"), ("c_h", "C_H"), ("sig_k", "SIG_K")):
            if cfgj.get(kk) is not None:
                globals()[gg] = cfgj[kk]
        if cfgj.get("w_v") is not None:
            G["w_v"] = cfgj["w_v"]
        cfg, sol = run_config((cfgj["w_app"], cfgj["delta"]))
        key = (int(cfgj["round"]), cfgj["variant"])
        out = rows_for(base, sol[key], float(cfgj.get("blend", 0.0)), float(cfgj.get("pblend", 0.0)))
        out.to_csv(a.out, index=False, encoding="utf-8")
        mv = (out.set_index("clip_id").fraction_start - base.set_index("clip_id").fraction_start.reindex(out.clip_id).values).abs()
        print(f"[align] test {cfgj}: wrote {len(out)} rows -> {a.out}; start moved > 0.005 lap for {(mv > 0.005).sum()} clips "
              f"({(time.time()-t0)/60:.1f} min)")
        return
    cfgs = [(float(w), float(d)) for w in a.w_apps.split(",") for d in a.deltas.split(",")]
    cfgs = [c for c in cfgs if not (c[0] == 0 and c[1] != float(a.deltas.split(",")[0]))]
    with mp.get_context("fork").Pool(min(a.workers, len(cfgs))) as pool:
        res = pool.map(run_config, cfgs)
    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); train["track"] = train.track.map(nfc)
    ids = base.clip_id.tolist(); truth = train.set_index("clip_id").loc[ids]
    lengths = {t: r["geom"].L for t, r in pri["tracks"].items()}
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    w = pd.read_csv(a.weights).set_index("clip_id").w if os.path.exists(a.weights) else None

    def summ(df, name):
        sc = score_predictions(df.set_index("clip_id"), truth, lengths, tps); ok = sc[sc.track_ok]
        ww = w.reindex(sc.index).fillna(0).to_numpy() if w is not None else np.ones(len(sc))
        per = {t: sc[sc.track == t].score.mean() for t in tracks}
        return dict(run=name, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww),
                    start_med=ok.e_start_m.median(), start_gt100=(ok.e_start_m > 100).mean(), span_med=ok.e_span_m.median(),
                    s_start=ok.s_start.mean(), s_span=ok.s_span.mean(), s_path=ok.s_path.mean(),
                    **{"sc_" + t[5:9]: v for t, v in per.items()})
    tab = [summ(base[SUB_COLS], "input")]
    store = {}
    blends = [float(x) for x in a.blends.split(",")]; pblends = [float(x) for x in a.pblends.split(",")]
    for cfg, out in res:
        for key, sol in out.items():
            if key[0] < a.min_round:
                continue
            for bl in blends:
                for pb in pblends:
                    name = (f"w{cfg[0]:g}_d{cfg[1]:g}_r{key[0]}_{key[1]}" + (f"_p{pb:g}" if a.pblends != "0" else "")
                            + (f"_b{bl:g}" if a.blends != "0" else ""))
                    df = rows_for(base, sol, bl, pb); store[name] = (cfg, key, bl, pb)
                    tab.append(summ(df, name))
    T = pd.DataFrame(tab)
    T.to_csv(a.out.replace(".csv", "_table.csv"), index=False)
    pd.set_option("display.width", 250)
    Ts = T.round(4).sort_values("score_w", ascending=False)
    print("\n==== bank alignment on the held-out simulation: top 30 by weighted score (input = current rows) ====")
    print(Ts.head(30).to_string(index=False))
    print("\n==== reference rows ====")
    print(Ts[Ts.run.isin(["input", a.ref])].to_string(index=False))
    T["var"] = T.run.str.extract(r"_(align|avg|hyb)")[0]; T["bl"] = T.run.str.extract(r"_b([0-9.]+)$")[0].fillna("0")
    T["pb"] = T.run.str.extract(r"_p([0-9.]+)")[0].fillna("0")
    T["w"] = T.run.str.extract(r"^w([0-9.]+)_")[0]
    for col in ("w", "var", "bl", "pb"):
        print(f"\n==== best per {col} ====")
        print(T[T.run != "input"].dropna(subset=[col]).sort_values("score_w").groupby(col).tail(1)[["run", "score_w", "score", "s_start", "s_span", "s_path"]].round(4).to_string(index=False))
    b = T.iloc[1:].sort_values("score_w").iloc[-1]
    cfg, key, bl, pb = store[b.run]
    sol = dict(res)[cfg][key]
    df = rows_for(base, sol, bl, pb)
    base_w = T.iloc[0].score_w
    rw = T[T.run == a.ref]
    json.dump(dict(w_app=cfg[0], delta=cfg[1], round=key[0], variant=key[1], blend=bl, pblend=pb, score_w=float(b.score_w), admit=G["admit"],
                   input_w=float(base_w), ref_w=float(rw.score_w.iloc[0]) if len(rw) else None,
                   sig_h=a.sig_h, c_h=a.c_h, sig_k=a.sig_k, w_v=a.w_v,
                   per={c[3:]: float(b[c]) for c in T.columns if c.startswith("sc_")}),
              open(a.out.replace(".csv", "_best.json"), "w"), indent=1)
    df.to_csv(a.out, index=False, encoding="utf-8")
    per_ok = all(b["sc_" + t[5:9]] >= T.iloc[0]["sc_" + t[5:9]] for t in tracks)
    print(f"\n[align] best {b.run}: weighted {b.score_w:.4f} vs input {base_w:.4f} ({b.score_w - base_w:+.4f}); "
          f"all circuits improved: {per_ok}  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
