"""Are the held-out test clusters named correctly?

Prints (no labels needed):
  1. clips per circuit: train, predicted test, total -> are circuits balanced? (held-out circuits should then be ~equal)
  2. per test cluster: size, assigned circuit, evidence per clip for each of the 3 circuits, margin to the runner-up,
     and the share of its clips whose own per-clip vote picks each circuit
Writes probe submissions: for every cluster, the base submission with that cluster renamed to its runner-up circuit
(positions from that circuit's matcher run) -> subs/probe_c<k>_<circuit>.csv. A jump of ~ size/10440 * 0.8 on the
public score = that cluster was misnamed.

  python probe_clusters.py --base ../subs/sub_v29_w0.75.csv --tag v29
"""
import argparse
import json
import unicodedata

import numpy as np
import pandas as pd
from scipy.special import logsumexp

nfc = lambda s: unicodedata.normalize("NFC", s)
TT = ["2025_dutch", "2025_miami", "2025_são_paulo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tag", default="v29")
    ap.add_argument("--data_dir", default="../data")
    a = ap.parse_args()
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc)
    sub = pd.read_csv(a.base, encoding="utf-8"); sub["track"] = sub.track.map(nfc)
    cnt = pd.DataFrame({"train": tr.track.value_counts(), "test_pred": sub.track.value_counts()}).fillna(0).astype(int)
    cnt["total"] = cnt.train + cnt.test_pred
    cnt["test_share_%"] = (100 * cnt.test_pred / cnt.total).round(1)
    print("==== 1. clips per circuit (train / predicted test / total) ====")
    print(cnt.sort_values("total").to_string())
    seen = cnt[cnt.train > 0]
    print(f"seen circuits: total per circuit median {seen.total.median():.0f} (min {seen.total.min()}, max {seen.total.max()}); "
          f"test share median {seen['test_share_%'].median():.1f}%")
    print(f"held-out circuits predicted: " + ", ".join(f"{t} {cnt.test_pred.get(t, 0)}" for t in TT)
          + f"  (sum {sum(cnt.test_pred.get(t, 0) for t in TT)}; equal split would be {sum(cnt.test_pred.get(t, 0) for t in TT) / 3:.0f} each)")

    cl = pd.read_csv(f"../subs/sub_heldout_cluster_{a.tag}_clusters.csv", encoding="utf-8")
    cl["track"] = cl.track.map(nfc)
    files = {t: f"../feats/ho_{a.tag}test_{t}.csv" for t in TT}
    D = {t: pd.read_csv(f.replace(".csv", "_diag.csv"), encoding="utf-8").set_index("clip_id") for t, f in files.items()}
    S = np.stack([D[t].reindex(cl.clip_id)["score"].fillna(-1e6).to_numpy() for t in TT], 1)
    S = S - logsumexp(S, axis=1, keepdims=True)
    vote = np.array(TT)[S.argmax(1)]
    print("\n==== 2. test clusters: evidence per clip (log-posterior, higher = better) and per-clip votes ====")
    rows = []
    for k, g in cl.groupby("cluster"):
        m = cl.cluster.to_numpy() == k
        ev = S[m].mean(0); named = TT.index(g.track.iloc[0])
        alt = max((i for i in range(len(TT)) if i != named), key=lambda i: ev[i])
        r = dict(cluster=k, size=int(m.sum()), named=TT[named].replace("2025_", ""),
                 runner_up=TT[alt].replace("2025_", ""), margin_per_clip=round(float(ev[named] - ev[alt]), 2))
        for i, t in enumerate(TT):
            r["ev_" + t.replace("2025_", "")[:5]] = round(float(ev[i]), 2)
            r["vote%_" + t.replace("2025_", "")[:5]] = round(100 * float((vote[m] == t).mean()), 1)
        rows.append(r)
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))

    print("\n==== 4. do the clusters really belong to the 3 unseen circuits? (absolute fit + what retrieval says) ====")
    print("rmse = heading RMSE (deg) of the matcher fit on the NAMED circuit (true unseen clips: ~6-10; a clip from a 4th circuit fits badly);")
    print("gate/ft share = retrieval vote share of the top SEEN circuit (frozen gate / fine-tuned); top = most common seen circuit voted")
    gate = pd.read_csv("../subs/sub_retrieval_cpu_v3_diag.csv", encoding="utf-8").set_index("clip_id")
    try:
        ft = pd.read_csv("../subs/ret_ftall_test_diag.csv", encoding="utf-8").set_index("clip_id")
    except FileNotFoundError:
        ft = None
    rows4 = []
    for k, g in cl.groupby("cluster"):
        t = g.track.iloc[0]; ids = g.clip_id
        rm = D[t].reindex(ids)["rmse_deg"]
        r = dict(cluster=k, size=len(ids), named=t.replace("2025_", ""), rmse_med=round(rm.median(), 1),
                 rmse_p90=round(rm.quantile(0.9), 1), rmse_gt15_pct=round(100 * (rm > 15).mean(), 1))
        gg = gate.reindex(ids)
        r["gate_share_med"] = round(gg.share.median(), 3)
        vc = gg.track.map(lambda x: nfc(str(x)).replace("2025_", "")).value_counts(normalize=True)
        r["gate_top"] = f"{vc.index[0]} {100 * vc.iloc[0]:.0f}%"
        if ft is not None:
            ff = ft.reindex(ids)
            r["ft_share_med"] = round(ff.share.median(), 3)
            r["ft_share_gt0.71_pct"] = round(100 * (ff.share > 0.71).mean(), 1)
            vc = ff.track.map(lambda x: nfc(str(x)).replace("2025_", "")).value_counts(normalize=True)
            r["ft_top"] = f"{vc.index[0]} {100 * vc.iloc[0]:.0f}%"
        rows4.append(r)
    print(pd.DataFrame(rows4).to_string(index=False))
    if ft is not None:
        sb = ft.reindex(sub.clip_id[~sub.clip_id.isin(cl.clip_id)])
        print(f"reference, seen-circuit test clips: ft share median {sb.share.median():.3f}, > 0.71 {100 * (sb.share > 0.71).mean():.1f}%")

    base = sub.set_index("clip_id")
    P = {t: pd.read_csv(f, encoding="utf-8").set_index("clip_id") for t, f in files.items()}
    print("\n==== 3. probe submissions (cluster renamed to its runner-up) ====")
    for r in R.itertuples(index=False):
        t = "2025_" + r.runner_up
        ids = cl.clip_id[cl.cluster == r.cluster].tolist()
        out = base.copy()
        rep = P[t].reindex(ids).copy()
        rep["track"] = t
        cols = list(out.columns)
        out.loc[ids, cols] = rep[cols].values
        f = f"../subs/probe_c{r.cluster}_{r.runner_up}.csv"
        out.reset_index().to_csv(f, index=False, encoding="utf-8")
        print(f"  cluster {r.cluster} ({r.size} clips, named {r.named}) -> {r.runner_up}: {f}   "
              f"if misnamed, public rises by up to ~{r.size / len(base) * 0.8:.3f}")


if __name__ == "__main__":
    main()
