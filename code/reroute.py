"""Send test clips that the gate called 'unseen' back to the seen-circuit pipeline when the fine-tuned retrieval
is confident they belong to a seen circuit (e.g. a cluster of night-race Abu Dhabi clips).

  python reroute.py --tag v33a --clusters 0
  python reroute.py --tag v33b --clusters 0 --clip_share 0.95 --clip_rmse 12
writes ../subs/tmp_<tag>.csv (seen rows from --seen_csv, held-out rows from --ho_csv) and
../subs/sub_heldout_bank_<tag>.csv (held-out rows without the rerouted clips) for speed_span.py.
"""
import argparse
import unicodedata

import pandas as pd

nfc = lambda s: unicodedata.normalize("NFC", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--clusters", default="", help="comma list of whole clusters to reroute")
    ap.add_argument("--clip_share", type=float, default=None, help="also reroute single clips with ft share >= this ...")
    ap.add_argument("--clip_rmse", type=float, default=12.0, help="... and heading rmse on the named unseen circuit > this (deg)")
    ap.add_argument("--cluster_csv", default="../subs/sub_heldout_cluster_v29_clusters.csv")
    ap.add_argument("--ho_csv", default="../subs/sub_heldout_bank_v29.csv")
    ap.add_argument("--seen_csv", default="../subs/ret_ftallP_test.csv")
    ap.add_argument("--match_tag", default="v29")
    a = ap.parse_args()
    cl = pd.read_csv(a.cluster_csv, encoding="utf-8"); cl["track"] = cl.track.map(nfc)
    ho = pd.read_csv(a.ho_csv, encoding="utf-8").set_index("clip_id")
    seen = pd.read_csv(a.seen_csv, encoding="utf-8").set_index("clip_id")
    ft = pd.read_csv(a.seen_csv.replace(".csv", "_diag.csv"), encoding="utf-8").set_index("clip_id")
    cls = [int(c) for c in a.clusters.split(",") if c != ""]
    move = set(cl.clip_id[cl.cluster.isin(cls)])
    print(f"[reroute] whole clusters {cls}: {len(move)} clips")
    if a.clip_share is not None:
        extra = []
        for t, g in cl.groupby("track"):
            d = pd.read_csv(f"../feats/ho_{a.match_tag}test_{t}_diag.csv", encoding="utf-8").set_index("clip_id")
            rm = d.reindex(g.clip_id)["rmse_deg"]
            sh = ft.reindex(g.clip_id)["share"]
            sel = g.clip_id[(sh.to_numpy() >= a.clip_share) & (rm.to_numpy() > a.clip_rmse)]
            extra += [c for c in sel if c not in move]
        print(f"[reroute] single clips with ft share >= {a.clip_share} and rmse > {a.clip_rmse}: {len(extra)}")
        move |= set(extra)
    mv = sorted(move)
    print("[reroute] seen circuits they go to:", seen.loc[mv, "track"].map(lambda x: nfc(x).replace("2025_", "")).value_counts().head(8).to_dict())
    print(f"[reroute] their ft share: median {ft.reindex(mv).share.median():.3f}, min {ft.reindex(mv).share.min():.3f}")
    out = seen.copy()
    keep = ho.index.difference(mv)
    out.loc[keep, ho.columns] = ho.loc[keep].values
    out.reset_index().to_csv(f"../subs/tmp_{a.tag}.csv", index=False, encoding="utf-8")
    ho.loc[keep].reset_index().to_csv(f"../subs/sub_heldout_bank_{a.tag}.csv", index=False, encoding="utf-8")
    print(f"[reroute] {len(mv)} clips moved to seen rows; held-out rows left {len(keep)} -> ../subs/tmp_{a.tag}.csv")


if __name__ == "__main__":
    main()
