"""Seen circuits: the unseen-branch alignment (bank_align.py) with a LABELLED bank.

Bank = training frames at their telemetry positions (10 m bins, fine-tuned descriptor). Each query clip (circuit from
retrieval) is re-placed by maximising
   w_app * appearance(s, kappa) - heading Cauchy cost - w_v * speed-shape cost - kappa prior
over start s and distance scale kappa (positions s + kappa * learned distance), starting from the current rows
(svoteP). A clip jumps > 50 m only if the new mode beats the best position within 50 m by > delta. Variants:
'align' and 'avg' (start averaged with the input start when within 50 m). Span is then blended as in the submission:
end = start + 0.75 * D_learned + 0.25 * span.

eval (grouped split): grid w_app x delta, scored (plain + w_seen-weighted) against the input rows.
test: --config <json>.
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

import bank_align as BA
from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points
from heldout_bank import tables
from retrieve import load_emb
from speed_span import speed_curve

G = BA.G


def run_config(cfg):
    """cfg = (w_app, delta, p2). Pass 1: labelled bank only. Pass 2 (p2 > 0): the bank also holds the top-p2 share (by
    mode margin) of the query clips of the same circuit, at their pass-1 positions (leave-one-out per clip)."""
    w_app, delta, p2, nx = cfg[0], cfg[1], cfg[2], (int(cfg[3]) if len(cfg) > 3 else 1)
    if len(cfg) > 4:                       # cost-term overrides (w_v, sig_h, sig_k, c_h)
        G["w_v"] = cfg[4]; BA.SIG_H = cfg[5]; BA.SIG_K = cfg[6]; BA.C_H = cfg[7]
    sol = {"align": {}, "avg": {}, "hyb": {}}
    for t, D in G["circuits"].items():
        trk = G["trk"][t]; clips = D["clips"]; nb = int(np.ceil(trk["L"] / BA.BIN))
        cur = {}; mg = {}
        for q, c in enumerate(clips):
            if c is None:
                continue
            Z = BA.bank_sim(c, -1, D["Ssum"], D["W"], {}) if w_app > 0 else None
            res = BA.decide(BA.surface(c, trk, Z, w_app, G["w_v"]), D["s_init"][q], delta)
            if res is None:
                continue
            cur[q] = (res[0], res[1]); mg[q] = res[2]
        for _ in range(nx if (p2 > 0 and w_app > 0 and cur) else 0):
            order = sorted(cur, key=lambda q: -mg[q])
            adm = order[: int(p2 * len(order))]
            S2, W2, own = BA.bank_build(clips, cur, adm, nb)
            Sa = D["Ssum"] + S2; Wa = D["W"] + W2
            cur2, mg2 = {}, {}
            for q in cur:
                c = clips[q]
                Z = BA.bank_sim(c, q, Sa, Wa, own)
                res = BA.decide(BA.surface(c, trk, Z, w_app, G["w_v"]), cur[q][0], delta)
                if res is not None:
                    cur2[q] = (res[0], res[1]); mg2[q] = res[2]
                else:
                    cur2[q] = cur[q]; mg2[q] = mg[q]
            cur, mg = cur2, mg2
        for q, (s0, k) in cur.items():
            si = D["s_init"][q]; cid = clips[q].cid
            sa = 0.5 * (s0 + si) if abs(s0 - si) <= 50 else s0
            sol["align"][cid] = (s0, k, s0)
            sol["avg"][cid] = (sa, k, sa)
            sol["hyb"][cid] = (sa, k, s0)     # start averaged, path from the aligned start
    print(f"[salign] cfg {cfg} done", flush=True)
    return cfg, sol


def rows_blend(base, sol, w_blend, blend_base=True, w_base=0.75, pblend=0.0):
    """rows from solutions (or the base rows), span blended: end = s0 + w*D + (1-w)*span."""
    rows = []
    for _, r in base.iterrows():
        cid = r.clip_id; t = r.track
        if t not in G["trk"]:
            rows.append(r[SUB_COLS].to_dict()); continue
        trk = G["trk"][t]; g = trk["g"]; L = trk["L"]; c = G["clip_of"].get(cid)
        if cid in sol and c is not None:
            s0, k, sp0 = sol[cid]
            sp = np.minimum(sp0 + (pblend + (1 - pblend) * k) * np.interp(PATH_FRACS * c.dur, c.tt, c.cum), L)
            px, py = g.xy_at(sp)
            span = k * c.D
        else:
            s0 = r.fraction_start * L; span = max(r.fraction_end - r.fraction_start, 0) * L
            px = np.array([r[f"x{i+1}"] for i in range(6)]); py = np.array([r[f"y{i+1}"] for i in range(6)])
        if c is not None and cid in sol:
            span = w_blend * c.D + (1 - w_blend) * span
        elif c is not None and blend_base:
            span = w_base * c.D + (1 - w_base) * span
        se = min(s0 + span, L)
        d = dict(clip_id=cid, track=t, fraction_start=float(g.s_to_frac(s0)), fraction_end=float(g.s_to_frac(se)))
        for i in range(6):
            d[f"x{i+1}"] = float(px[i]); d[f"y{i+1}"] = float(py[i])
        rows.append(d)
    return pd.DataFrame(rows)[SUB_COLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--priors", required=True)
    ap.add_argument("--bank", required=True, help="labelled bank embeddings (training clips)")
    ap.add_argument("--query", default=None, help="query embeddings (test); eval uses --bank")
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--base", required=True, help="current rows (svoteP) of the query clips")
    ap.add_argument("--ids", default=None, help="eval: validation clip ids (excluded from the bank)")
    ap.add_argument("--exclude_tracks", default="")
    ap.add_argument("--skip_ids", default=None, help="test: clip ids NOT to touch (unseen-routed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w_apps", default="320")
    ap.add_argument("--deltas", default="100")
    ap.add_argument("--p2s", default="0.7", help="share of query clips added to the bank in the extra passes (0 = off)")
    ap.add_argument("--extras", default="1", help="number of extra (query-bank) passes")
    ap.add_argument("--blend_ws", default="0.5,0.75", help="span blend weights of the learned distance for aligned clips")
    ap.add_argument("--pblends", default="0,0.5", help="path blends (kappa pulled to 1 for the path points)")
    ap.add_argument("--w_vs", default="0.5,1,2", help="speed-shape weights")
    ap.add_argument("--sig_hs", default="2,3,4.5", help="heading sigmas (deg)")
    ap.add_argument("--sig_ks", default="0.02,0.035,0.06", help="kappa prior sigmas")
    ap.add_argument("--c_hs", default="15", help="heading Cauchy scales (deg)")
    ap.add_argument("--variants", default="hyb,align")
    ap.add_argument("--ref", default="w320_d100_p0.7_x1_v1_h3_k0.035_c15_hyb_b0.5_q0", help="reference run (v43-like setting)")
    ap.add_argument("--w_v", type=float, default=1.0)
    ap.add_argument("--blend_w", type=float, default=0.75)
    ap.add_argument("--weights", default="../feats/w_seen.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    pri = pickle.load(open(a.priors, "rb")); trk = tables(pri)
    train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); train["track"] = train.track.map(nfc)
    c2t = dict(zip(train.clip_id, train.track))
    excl = set(nfc(t) for t in a.exclude_tracks.split(",") if t)
    val_ids = set(l.strip() for l in open(a.ids) if l.strip()) if a.ids else set()
    base = pd.read_csv(a.base, encoding="utf-8"); base["track"] = base.track.map(nfc)
    if a.skip_ids:
        skip = set(pd.read_csv(a.skip_ids, encoding="utf-8").clip_id)
        base = base[~base.clip_id.isin(skip)]
    base = base[base.track.isin(set(trk)) & ~base.track.isin(excl)].reset_index(drop=True)

    # ---- labelled bank ----
    bank = load_emb(a.bank)
    bclips = bank["clips"].astype(str)
    keep = np.array([(c in c2t) and (c not in val_ids) and (c2t[c] not in excl) for c in bclips])
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "track_fraction"])
    tel = tel[tel.clip_id.isin(set(bclips[keep]))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    nbins = {t: int(np.ceil(trk[t]["L"] / BA.BIN)) for t in trk}
    Dm = bank["emb"].shape[1]
    Ssum = {t: np.zeros((nbins[t], Dm), np.float32) for t in set(base.track)}
    W = {t: np.zeros(nbins[t], np.float32) for t in Ssum}
    nf = 0
    for ci in np.where(keep)[0]:
        c = bclips[ci]; t = c2t[c]
        if t not in Ssum or c not in tel.groups:
            continue
        fr = np.where(bank["clip"] == ci)[0]
        tc = tel.get_group(c)
        s = trk[t]["g"].frac_to_s(np.interp(bank["t"][fr], tc.t_s.to_numpy(), tc.track_fraction.to_numpy()))
        x = bank["emb"][fr].astype(np.float32); x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        b = (s // BA.BIN).astype(int)
        for off, w in ((-1, 0.5), (0, 1.0), (1, 0.5)):
            bb = np.clip(b + off, 0, nbins[t] - 1)
            np.add.at(Ssum[t], bb, w * x); np.add.at(W[t], bb, w)
        nf += len(fr)
    print(f"[salign] bank: {nf} labelled frames on {len(Ssum)} circuits", flush=True)
    qE = load_emb(a.query) if a.query else bank
    del bank
    pos = {c: i for i, c in enumerate(qE["clips"])}
    G.update(trk=trk, circuits={}, clip_of={}, w_v=a.w_v)
    for t in sorted(Ssum):
        sub = base[base.track == t]; L = trk[t]["L"]
        clips = [BA.prep_clip(c, trk[t], a.yaw_dir, qE, pos) for c in sub.clip_id]
        for c in clips:
            if c is not None:
                G["clip_of"][c.cid] = c
        G["circuits"][t] = dict(clips=clips, s_init=(sub.fraction_start.to_numpy() * L).tolist(), Ssum=Ssum[t], W=W[t])
    print(f"[salign] {len(base)} query clips, {len(G['clip_of'])} usable ({(time.time()-t0)/60:.1f} min)", flush=True)
    del qE

    if a.mode == "test":
        cj = json.load(open(a.config))
        cfg = (cj["w_app"], cj["delta"], cj["p2"], cj["extra"]) + ((cj["w_v"], cj["sig_h"], cj["sig_k"], cj["c_h"]) if "w_v" in cj else ())
        _, sol = run_config(cfg)
        out = rows_blend(base, sol[cj["variant"]], cj["blend_w"], blend_base=False, pblend=cj.get("pblend", 0.0))
        out.to_csv(a.out, index=False, encoding="utf-8")
        mv = (out.set_index("clip_id").fraction_start - base.set_index("clip_id").fraction_start.reindex(out.clip_id).values).abs()
        print(f"[salign] test {cj}: {len(out)} rows -> {a.out}; start moved > 0.005 lap for {(mv > 0.005).sum()} clips")
        return

    F = lambda x: [float(v) for v in x.split(",")]
    cfgs = [(w, d, p, int(x), wv, sh, sk, ch) for w in F(a.w_apps) for d in F(a.deltas) for p in F(a.p2s) for x in F(a.extras)
            for wv in F(a.w_vs) for sh in F(a.sig_hs) for sk in F(a.sig_ks) for ch in F(a.c_hs)]
    print(f"[salign] {len(cfgs)} alignment configs x variants {a.variants} x span blends {a.blend_ws} x path blends {a.pblends}", flush=True)
    with mp.get_context("fork").Pool(min(a.workers, len(cfgs))) as pool:
        res = pool.map(run_config, cfgs)
    ids = [c for c in base.clip_id if c in c2t]
    base = base[base.clip_id.isin(ids)]
    truth = train.set_index("clip_id").loc[ids]
    lengths = {t: r["geom"].L for t, r in pri["tracks"].items()}
    tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
    tel = tel[tel.clip_id.isin(set(ids))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
    tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in ids}
    w = pd.read_csv(a.weights).set_index("clip_id").w if os.path.exists(a.weights) else None

    def summ(df, name):
        sc = score_predictions(df.set_index("clip_id"), truth, lengths, tps); ok = sc[sc.track_ok]
        ww = w.reindex(sc.index).fillna(0).to_numpy() if w is not None else np.ones(len(sc))
        if ww.sum() <= 0:
            ww = np.ones(len(sc))
        return dict(run=name, score=sc.score.mean(), score_w=np.average(sc.score, weights=ww), start_med=ok.e_start_m.median(),
                    start_mean=ok.e_start_m.mean(), start_gt100=(ok.e_start_m > 100).mean(), span_med=ok.e_span_m.median(),
                    s_start=ok.s_start.mean(), s_span=ok.s_span.mean(), s_path=ok.s_path.mean())
    tab = [summ(rows_blend(base, {}, a.blend_w), "input (svoteP, blended)")]
    store = {}
    for cfg, sol in res:
        for v, s_ in sol.items():
            if v not in a.variants.split(","):
                continue
            for bw in F(a.blend_ws):
                for pb in F(a.pblends):
                    name = (f"w{cfg[0]:g}_d{cfg[1]:g}_p{cfg[2]:g}_x{cfg[3]}_v{cfg[4]:g}_h{cfg[5]:g}_k{cfg[6]:g}_c{cfg[7]:g}"
                            f"_{v}_b{bw:g}_q{pb:g}")
                    df = rows_blend(base, s_, bw, pblend=pb); store[name] = (cfg, v, bw, pb)
                    tab.append(summ(df, name))
    T = pd.DataFrame(tab)
    pd.set_option("display.width", 250)
    T.to_csv(a.out.replace(".csv", "_table.csv"), index=False)
    Ts = T.round(4).sort_values("score", ascending=False)
    print("\n==== seen-circuit alignment on the grouped split: top 25 (b = span blend weight of the learned distance) ====")
    print(Ts.head(25).to_string(index=False))
    print("\n==== reference rows ====")
    print(Ts[Ts.run.isin([a.ref, "input (svoteP, blended)"])].to_string(index=False))
    print("\n==== best per span blend ====")
    for col, rx in (("bw", r"_b([0-9.]+)_q"), ("pb", r"_q([0-9.]+)$"), ("w_v", r"_v([0-9.]+)_h"), ("sig_h", r"_h([0-9.]+)_k"),
                    ("sig_k", r"_k([0-9.]+)_c"), ("var", r"_(hyb|align|avg)_b")):
        T[col] = T.run.str.extract(rx)[0]
        print(f"\n==== best per {col} ====")
        print(T.dropna(subset=[col]).sort_values("score").groupby(col).tail(1)[["run", "score", "score_w", "s_start", "s_span", "s_path"]].round(4).to_string(index=False))
    b = T.iloc[1:].sort_values("score").iloc[-1]; cfg, v, bw, pb = store[b.run]
    ref = T[T.run == a.ref]
    ref = float(ref.score.iloc[0]) if len(ref) else float(T.iloc[0].score)    # the v42 configuration
    json.dump(dict(w_app=cfg[0], delta=cfg[1], p2=cfg[2], extra=cfg[3], w_v=cfg[4], sig_h=cfg[5], sig_k=cfg[6], c_h=cfg[7],
                   variant=v, blend_w=bw, pblend=pb, score=float(b.score), score_w=float(b.score_w),
                   input=float(T.iloc[0].score), ref=ref),
              open(a.out.replace(".csv", "_best.json"), "w"), indent=1)
    print(f"\n[salign] best {b.run}: {b.score:.4f} vs input {T.iloc[0].score:.4f} ({b.score - T.iloc[0].score:+.4f}); "
          f"weighted {b.score_w:.4f} vs {T.iloc[0].score_w:.4f}; reference {ref:.4f} ({b.score - ref:+.4f})  ({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
