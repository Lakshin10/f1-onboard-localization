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

seen_align5 (v60): same as seen_align3, plus (a) alignment geometry from the command line (--grid start spacing m,
--bin bank bin m, --kappas lo,hi,step) and (b) circuits processed in parallel (one config at a time) so a single
configuration uses all CPUs.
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


def run_config(cfg, pool=None):
    """cfg = (w_app, delta, p2). Pass 1: labelled bank only. Pass 2 (p2 > 0): the bank also holds the top-p2 share (by
    mode margin) of the query clips of the same circuit, at their pass-1 positions (leave-one-out per clip)."""
    sol = {"align": {}, "avg": {}, "hyb": {}}
    jobs = [(cfg, t) for t in G["circuits"]]
    parts = pool.map(run_circuit, jobs, chunksize=1) if pool is not None else [run_circuit(j) for j in jobs]
    for part in parts:
        for v in sol:
            sol[v].update(part[v])
    print(f"[salign] cfg w_app={cfg[0]} delta={cfg[1]} p2={cfg[2]} passes+{cfg[3] if len(cfg) > 3 else 1} done "
          f"({len(sol['hyb'])} clips)", flush=True)
    return cfg, sol


def run_circuit(job):
    cfg, t = job
    w_app, delta, p2, nx = cfg[0], cfg[1], cfg[2], (int(cfg[3]) if len(cfg) > 3 else 1)
    sol = {"align": {}, "avg": {}, "hyb": {}}
    t0 = time.time()
    if True:
        D = G["circuits"][t]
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
    print(f"[salign]   {t}: {len(cur)} clips ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return sol


def rows_blend(base, sol, w_blend, blend_base=True, w_base=0.75):
    """rows from solutions (or the base rows), span blended: end = s0 + w*D + (1-w)*span."""
    rows = []
    for _, r in base.iterrows():
        cid = r.clip_id; t = r.track
        if t not in G["trk"]:
            rows.append(r[SUB_COLS].to_dict()); continue
        trk = G["trk"][t]; g = trk["g"]; L = trk["L"]; c = G["clip_of"].get(cid)
        if cid in sol and c is not None:
            s0, k, sp0 = sol[cid]
            sp = np.minimum(sp0 + k * np.interp(PATH_FRACS * c.dur, c.tt, c.cum), L)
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
    ap.add_argument("--w_apps", default="320,640")
    ap.add_argument("--deltas", default="100")
    ap.add_argument("--p2s", default="0,0.7,1.0", help="share of query clips added to the bank in the extra passes (0 = off)")
    ap.add_argument("--extras", default="1,2", help="number of extra (query-bank) passes")
    ap.add_argument("--blend_ws", default="0,0.25,0.5,0.75", help="span blend weights of the learned distance for aligned clips")
    ap.add_argument("--ref", default="w320_d100_p0.7_x1_hyb_b0.75", help="gate reference run (the v42 configuration)")
    ap.add_argument("--w_v", type=float, default=1.0)
    ap.add_argument("--blend_w", type=float, default=0.75)
    ap.add_argument("--weights", default="../feats/w_seen.csv")
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--grid", type=float, default=5.0, help="candidate start spacing (m)")
    ap.add_argument("--bin", type=float, default=10.0, help="bank bin size (m)")
    ap.add_argument("--kappas", default="0.94,1.06,0.02", help="distance-scale grid lo,hi,step")
    a = ap.parse_args()
    BA.GRID = a.grid; BA.BIN = a.bin
    lo, hi, st = map(float, a.kappas.split(","))
    BA.KAPPAS = np.round(np.arange(lo, hi + 1e-4, st), 3)
    print(f"[salign] geometry: start grid {BA.GRID:g} m, bank bin {BA.BIN:g} m, kappas {BA.KAPPAS.min():g}-{BA.KAPPAS.max():g} "
          f"({len(BA.KAPPAS)})", flush=True)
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
        with mp.get_context("fork").Pool(a.workers) as pool:
            _, sol = run_config((cj["w_app"], cj["delta"], cj["p2"], cj["extra"]), pool)
        out = rows_blend(base, sol[cj["variant"]], cj["blend_w"], blend_base=False)
        out.to_csv(a.out, index=False, encoding="utf-8")
        mv = (out.set_index("clip_id").fraction_start - base.set_index("clip_id").fraction_start.reindex(out.clip_id).values).abs()
        print(f"[salign] test {cj}: {len(out)} rows -> {a.out}; start moved > 0.005 lap for {(mv > 0.005).sum()} clips")
        return

    cfgs = [(float(w), float(d), float(p), int(x)) for w in a.w_apps.split(",") for d in a.deltas.split(",")
            for p in a.p2s.split(",") for x in a.extras.split(",")]
    cfgs = [c for c in cfgs if not (c[2] == 0 and c[3] != int(a.extras.split(",")[0]))]
    print(f"[salign] {len(cfgs)} alignment configs x 3 variants x {len(a.blend_ws.split(','))} span blends", flush=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = [run_config(c, pool) for c in cfgs]
    ids = [c for c in base.clip_id if c in c2t]
    base = base[base.clip_id.isin(ids)]
    truth = train.set_index("clip_id").loc[ids]
    bt = base.set_index("clip_id").track.reindex(ids); tt_ = truth.track.map(nfc)
    wrong = bt != tt_
    print(f"\n==== circuit errors on the grouped split: {wrong.sum()} of {len(ids)} clips ({wrong.mean()*100:.2f}%) ====")
    if wrong.any():
        conf = pd.DataFrame(dict(true=tt_[wrong], pred=bt[wrong])).value_counts().head(12)
        print(conf.to_string())
        per = pd.DataFrame(dict(t=tt_, w=wrong)).groupby("t").w.agg(["sum", "count", "mean"]).sort_values("sum", ascending=False).head(8)
        print(per.round(3).to_string())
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
            for bw in a.blend_ws.split(","):
                bw = float(bw)
                name = f"w{cfg[0]:g}_d{cfg[1]:g}_p{cfg[2]:g}_x{cfg[3]}_{v}_b{bw:g}"
                df = rows_blend(base, s_, bw); store[name] = (cfg, v, bw)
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
    T["bw"] = T.run.str.extract(r"_b([0-9.]+)$")[0]
    print(T.dropna(subset=["bw"]).sort_values("score").groupby("bw").tail(1).round(4).to_string(index=False))
    b = T.iloc[1:].sort_values("score").iloc[-1]; cfg, v, bw = store[b.run]
    ref = T[T.run == a.ref]
    ref = float(ref.score.iloc[0]) if len(ref) else float(T.iloc[0].score)    # the v42 configuration
    json.dump(dict(w_app=cfg[0], delta=cfg[1], p2=cfg[2], extra=cfg[3], variant=v, blend_w=bw, score=float(b.score),
                   input=float(T.iloc[0].score), ref=ref),
              open(a.out.replace(".csv", "_best.json"), "w"), indent=1)
    print(f"\n[salign] best {b.run}: {b.score:.4f} vs input {T.iloc[0].score:.4f} ({b.score - T.iloc[0].score:+.4f}); "
          f"weighted {b.score_w:.4f} vs {T.iloc[0].score_w:.4f}; v42 config {ref:.4f} ({b.score - ref:+.4f})  ({(time.time()-t0)/60:.1f} min)")
    rows_blend(base, dict(res)[cfg][v], bw).to_csv(a.out, index=False, encoding="utf-8")     # rows of the best run


if __name__ == "__main__":
    main()
