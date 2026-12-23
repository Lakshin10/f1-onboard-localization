"""Label-free diagnosis of the held-out test clusters (is cluster 2 misnamed / a slow session / a mixture?).

  python diag_clusters.py --tag v29 --ho_csv ../subs/sub_heldout_bank_v33b.csv

1. per cluster: learned speed level (audio ensemble), matched speed scale alpha, heading rmse on the named map
2. cross-cluster appearance affinity: mean top-1 frame similarity of cluster A's frames to cluster B's frames
   (clusters of the same circuit should be closest to each other)
3. coverage of the named map: share of 50 m bins occupied by the cluster's clips (from their predicted spans),
   relative to the circuit's other clusters
4. per-clip map preference inside each cluster (bimodality = mixture)
"""
import argparse
import glob
import os
import pickle
import unicodedata

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

from retrieve import load_emb

nfc = lambda s: unicodedata.normalize("NFC", s)
TT = ["2025_dutch", "2025_miami", "2025_são_paulo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v29")
    ap.add_argument("--ho_csv", default="../subs/sub_heldout_bank_v33b.csv")
    ap.add_argument("--emb", default="../feats/emb_cpu_validation_s*of3.npz")
    ap.add_argument("--speed_dir", default="../feats/yaw_aens")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    cl = pd.read_csv(f"../subs/sub_heldout_cluster_{a.tag}_clusters.csv", encoding="utf-8")
    cl["track"] = cl.track.map(nfc)
    ho = pd.read_csv(a.ho_csv, encoding="utf-8").set_index("clip_id")
    cl = cl[cl.clip_id.isin(ho.index)].copy()
    D = {t: pd.read_csv(f"../feats/ho_{a.tag}test_{t}_diag.csv", encoding="utf-8").set_index("clip_id") for t in TT}
    S = np.stack([D[t].reindex(cl.clip_id)["score"].fillna(-1e6).to_numpy() for t in TT], 1)
    S = S - logsumexp(S, axis=1, keepdims=True)
    pri = pickle.load(open(a.priors, "rb"))

    # ---- 1. speed level, alpha, rmse ----
    rows = []
    allal = pd.concat([D[t].alpha for t in TT]); alo, ahi = allal.min(), allal.max()
    print(f"(speed-scale range used by the matcher: {alo:.2f}-{ahi:.2f}; 'at bound' = within 0.02 of either end)")
    for k, g in cl.groupby("cluster"):
        t = g.track.iloc[0]
        sp = []
        for c in g.clip_id:
            f = os.path.join(a.speed_dir, c + ".npz")
            if os.path.exists(f):
                sp.append(float(np.median(np.load(f)["speed"])) * 3.6)
        dg = D[t].reindex(g.clip_id)
        rows.append(dict(cluster=k, size=len(g), named=t[5:], speed_kmh_med=round(np.median(sp), 1),
                         speed_kmh_p25=round(np.percentile(sp, 25), 1), speed_kmh_p75=round(np.percentile(sp, 75), 1),
                         alpha_med=round(dg.alpha.median(), 3), alpha_at_bound_pct=round(100 * ((dg.alpha < alo + 0.02) | (dg.alpha > ahi - 0.02)).mean(), 1),
                         rmse_med=round(dg.rmse_deg.median(), 1), rmse_gt15_pct=round(100 * (dg.rmse_deg > 15).mean(), 1)))
    R = pd.DataFrame(rows)
    print("==== 1. speed level (learned, km/h), matched speed scale alpha, heading fit on the named map ====")
    print(R.to_string(index=False))

    # ---- 2. cross-cluster appearance affinity ----
    E = load_emb(a.emb)
    pos = {c: i for i, c in enumerate(E["clips"])}
    labs = sorted(cl.cluster.unique())
    F, owner = {}, {}
    for k in labs:
        ci = [pos[c] for c in cl.clip_id[cl.cluster == k] if c in pos]
        m = np.isin(E["clip"], ci)
        x = torch.from_numpy(E["emb"][m].astype(np.float32))
        F[k] = torch.nn.functional.normalize(x, dim=1)
        owner[k] = torch.from_numpy(E["clip"][m].astype(np.int64))
    M = np.zeros((len(labs), len(labs)))
    for i, ka in enumerate(labs):
        for j, kb in enumerate(labs):
            best = []
            for s0 in range(0, len(F[ka]), 4096):
                sim = F[ka][s0:s0 + 4096] @ F[kb].T
                if ka == kb:  # frames of the same clip do not count
                    sim[owner[ka][s0:s0 + 4096][:, None] == owner[kb][None, :]] = -1
                best.append(sim.max(1).values.numpy())
            M[i, j] = float(np.mean(np.concatenate(best)))
    names = [f"c{k}:{cl[cl.cluster == k].track.iloc[0][5:9]}" for k in labs]
    print("\n==== 2. appearance affinity: mean top-1 frame similarity of row cluster's frames to column cluster's frames ====")
    print("(same-circuit clusters should be each other's closest; diagonal excludes frames of the same clip)")
    print(pd.DataFrame(M, index=names, columns=names).round(3).to_string())

    # ---- 3. coverage of the named map ----
    print("\n==== 3. lap coverage: share of 50 m bins touched by each cluster's predicted spans ====")
    cov_rows = []
    for k in labs:
        g = cl[cl.cluster == k]; t = g.track.iloc[0]; L = pri["tracks"][t]["geom"].L
        nb = int(np.ceil(L / 50)); hit = np.zeros(nb)
        hh = ho.reindex(g.clip_id)
        for fs, fe in zip(hh.fraction_start, hh.fraction_end):
            i0, i1 = int(fs * L // 50), int(min(fe, 1.0) * L // 50)
            hit[i0:i1 + 1] += 1
        cov_rows.append(dict(cluster=k, named=t[5:], size=len(g), bins_touched_pct=round(100 * (hit > 0).mean(), 1),
                             clips_per_touched_bin=round(hit[hit > 0].mean(), 1),
                             gini=round(float(np.abs(hit[:, None] - hit[None, :]).mean() / (2 * hit.mean() + 1e-9)), 3)))
    print(pd.DataFrame(cov_rows).to_string(index=False))

    # ---- 4. per-clip preferences inside clusters ----
    print("\n==== 4. per-clip map preference (log-posterior margin of the named map over the best other map) ====")
    for k in labs:
        m = (cl.cluster == k).to_numpy(); t = cl[m].track.iloc[0]; ti = TT.index(t)
        other = np.max(np.delete(S[m], ti, axis=1), axis=1)
        mg = S[m, ti] - other
        q = np.percentile(mg, [10, 25, 50, 75, 90])
        print(f"  c{k} ({t[5:]}, {m.sum()} clips): margin p10/25/50/75/90 = " + " / ".join(f"{x:.1f}" for x in q)
              + f"   clips preferring another map: {100 * (mg < 0).mean():.1f}%")
    print("[diag] done")


if __name__ == "__main__":
    main()
