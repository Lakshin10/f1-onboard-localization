"""Held-out circuits: cluster unknown clips by appearance, name clusters by geometry.

1. unknown clips = retrieval diag rows with vote share < --share_thr
2. frame kNN among unknown clips (other clips only) -> clip affinity graph
   -> spectral clustering into k groups (one per held-out circuit)
3. match.py restricted to each held-out circuit gives, per clip, a match
   score and a full prediction row (start/end/path) on that circuit
4. per cluster, sum the per-clip log-posterior over circuits; Hungarian
   assignment cluster -> circuit; each clip takes the row of its cluster's
   circuit

  python heldout.py --mode test --data_dir ../data --emb "../feats/emb_cpu_validation_s*of3.npz" \
     --ret_diag ../subs/sub_retrieval_cpu_v3_diag.csv --share_thr 0.71 \
     --tracks 2025_dutch,2025_miami,2025_são_paulo \
     --preds ../feats/ho_dutch.csv,../feats/ho_miami.csv,../feats/ho_saopaulo.csv \
     --out ../subs/sub_heldout_cluster.csv
  eval mode: same on validation clips of the simulated held-out circuits,
  scored with the Kaggle metric (needs --ids-style match eval preds).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.cluster import SpectralClustering

from f1common import SUB_COLS, nfc, score_predictions, summarize_scores, true_path_points
from retrieve import load_emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--ret_diag", required=True, help="retrieve.py *_diag.csv (conf, share per clip)")
    ap.add_argument("--share_thr", type=float, required=True)
    ap.add_argument("--unknown_ids_out", default=None, help="write the unknown clip ids and stop")
    ap.add_argument("--tracks", default="")
    ap.add_argument("--preds", default="", help="comma list of match.py csvs, same order as --tracks")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--clusters_per_track", type=int, default=2,
                    help="over-cluster, then name each cluster by its own evidence (many-to-one)")
    ap.add_argument("--priors", default=None, help="eval: priors pickle for map lengths")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dg = pd.read_csv(a.ret_diag, encoding="utf-8")
    unk = dg[dg.share < a.share_thr].clip_id.astype(str).tolist()
    print(f"[ho] {len(unk)} unknown clips (share < {a.share_thr:.3f}) of {len(dg)}", flush=True)
    if a.unknown_ids_out:
        open(a.unknown_ids_out, "w").write("\n".join(unk) + "\n")
        print(f"[ho] wrote {a.unknown_ids_out}")
        return
    tracks = [nfc(t) for t in a.tracks.split(",") if t]
    files = [f for f in a.preds.split(",") if f]
    assert len(tracks) == len(files) >= 2

    # ---- appearance clustering ----
    E = load_emb(a.emb)
    clips = E["clips"]; pos = {c: i for i, c in enumerate(clips)}
    uidx = np.array([pos[c] for c in unk if c in pos])
    fm = np.isin(E["clip"], uidx)
    F = torch.from_numpy(E["emb"][fm].astype(np.float32))
    fclip = E["clip"][fm]
    remap = {ci: j for j, ci in enumerate(uidx)}
    fc = np.array([remap[c] for c in fclip])
    n = len(uidx)
    Aff = np.zeros((n, n), np.float32)
    for i in range(0, len(F), 4096):
        s = F[i:i + 4096] @ F.T
        same = torch.from_numpy(fc[i:i + 4096][:, None] == fc[None, :])
        s[same] = -1
        v, j = torch.topk(s, a.k, dim=1)
        v = v.numpy(); j = j.numpy()
        src = np.repeat(fc[i:i + 4096], a.k); dst = fc[j.ravel()]
        np.add.at(Aff, (src, dst), np.exp((v.ravel() - 1.0) / 0.05))
    Aff = Aff + Aff.T
    deg = Aff.sum(1)
    print(f"[ho] affinity graph: {n} clips, isolated clips {(deg == 0).sum()}", flush=True)
    Aff += 1e-6
    nclu = len(tracks) * a.clusters_per_track
    labels = SpectralClustering(n_clusters=nclu, affinity="precomputed", random_state=0,
                                assign_labels="cluster_qr").fit_predict(Aff)
    ucl = [clips[i] for i in uidx]
    lab = pd.Series(labels, index=ucl)
    print("[ho] cluster sizes:", lab.value_counts().sort_index().to_dict(), flush=True)

    # ---- geometric naming ----
    P = {t: pd.read_csv(f, encoding="utf-8").set_index("clip_id") for t, f in zip(tracks, files)}
    D = {t: pd.read_csv(f.replace(".csv", "_diag.csv"), encoding="utf-8").set_index("clip_id") for t, f in zip(tracks, files)}
    S = np.stack([D[t].reindex(ucl)["score"].fillna(-1e6).to_numpy() for t in tracks], 1)
    S = S - logsumexp(S, axis=1, keepdims=True)
    M = np.zeros((nclu, len(tracks)))
    for c in range(nclu):
        M[c] = S[labels == c].sum(0)
    if a.clusters_per_track == 1:
        r, cidx = linear_sum_assignment(-M)
        assign = {int(ci): tracks[t] for ci, t in zip(r, cidx)}
    else:
        assign = {c: tracks[int(np.argmax(M[c]))] for c in range(nclu)}
        missing = [t for t in tracks if t not in assign.values()]
        if missing:
            print(f"[ho] WARNING no cluster named {missing}; check the matrix below")
    print("[ho] cluster x circuit summed log-posterior (size in last column):")
    Mt = pd.DataFrame(M, columns=tracks).round(1); Mt["size"] = np.bincount(labels, minlength=nclu)
    print(Mt.to_string())
    print(f"[ho] assignment: {assign}")
    per_clip_vote = pd.Series([tracks[k] for k in S.argmax(1)], index=ucl)
    agree = np.mean([per_clip_vote[c] == assign[lab[c]] for c in ucl])
    print(f"[ho] per-clip geometric vote agrees with cluster assignment for {100*agree:.1f}% of clips")

    rows = []
    for c in ucl:
        t = assign[int(lab[c])]
        row = P[t].loc[c].to_dict(); row["clip_id"] = c; row["track"] = t
        rows.append(row)
    out = pd.DataFrame(rows)[SUB_COLS]
    out.to_csv(a.out, index=False, encoding="utf-8")
    pd.DataFrame({"clip_id": ucl, "cluster": labels, "track": [assign[int(l)] for l in labels]}).to_csv(
        a.out.replace(".csv", "_clusters.csv"), index=False, encoding="utf-8")
    json.dump({"assignment": assign, "sizes": lab.value_counts().to_dict(), "tracks": tracks,
               "evidence": M.tolist()}, open(a.out.replace(".csv", "_info.json"), "w"), default=str)
    print(f"[ho] wrote {len(out)} rows -> {a.out}")

    if a.mode == "eval":
        import pickle
        train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8")
        train["track"] = train.track.map(nfc)
        truth = train.set_index("clip_id").loc[out.clip_id]
        pri = pickle.load(open(a.priors, "rb"))
        lengths = {t: r["geom"].L for t, r in pri["tracks"].items()}
        tel = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        tel = tel[tel.clip_id.isin(set(out.clip_id))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        tps = {c: true_path_points(tel.get_group(c), truth.loc[c, "duration_s"]) for c in out.clip_id}
        print("[ho] cluster purity (true track counts per cluster):")
        print(pd.crosstab(lab.reindex(out.clip_id).values, truth.track.values).to_string())
        sc = score_predictions(out.set_index("clip_id"), truth, lengths, tps)
        sc.to_csv(a.out.replace(".csv", "_scores.csv"), encoding="utf-8")
        summarize_scores(sc, "held-out pipeline on unknown validation clips")


if __name__ == "__main__":
    main()
