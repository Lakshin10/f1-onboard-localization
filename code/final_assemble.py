"""Collect the overnight results (v44-v50) and write the candidate submissions + a summary.

Seen rows : v42 (public 0.89163, grouped 0.8608) | v43 setting (grouped 0.8623) | v45 grid best (if it passed).
Unseen rows: v39 (sim 0.8756) | v44 alignment port | v46 self-calibration | v47 synchronisation | v48 pseudo-label
             descriptor | v50 cost terms  - each with its simulation score when available.
Writes subs/final_<seen>_<unseen>.csv for the best seen rows x every available unseen variant, plus
subs/final_<seen>_v39.csv (isolates the seen change on public), and prints the recommended submission order.
"""
import json
import os

import pandas as pd

S = "../subs/"; F = "../feats/"


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    base = pd.read_csv(S + "sub_v39.csv", encoding="utf-8").set_index("clip_id")
    ho_ids = pd.read_csv(S + "sub_heldout_align_v39.csv", encoding="utf-8").clip_id
    # ---------------- seen ----------------
    seen = [("v42", None, 0.8608)]
    if os.path.exists(S + "sub_seen_align_v43.csv"):
        seen.append(("v43", S + "sub_seen_align_v43.csv", 0.8623))
    b45 = jl(F + "salign4_val_best.json")
    if b45 and os.path.exists(S + "sub_seen_align_v45.csv"):
        seen.append(("v45", S + "sub_seen_align_v45.csv", b45["score"]))
    print("==== seen rows (grouped split) ====")
    for n, f, sc in seen:
        print(f"  {n:4s} grouped {sc:.4f}  {f or 'sub_v42.csv seen rows'}")
    if b45:
        print(f"  (v45 cost-term grid best {b45['score']:.4f}: w_v {b45['w_v']:g} sig_h {b45['sig_h']:g} sig_k {b45['sig_k']:g} "
              f"{b45['variant']} blend {b45['blend_w']:g} pblend {b45['pblend']:g})")
    sn, sf, ssc = max(seen, key=lambda x: x[2])
    v42 = pd.read_csv(S + "sub_v42.csv", encoding="utf-8").set_index("clip_id")
    seen_rows = v42.drop(index=ho_ids, errors="ignore") if sf is None else pd.read_csv(sf, encoding="utf-8").set_index("clip_id")
    # ---------------- unseen ----------------
    pk = jl(F + "v44_pick.json") or {}
    un = [("v39", S + "sub_heldout_align_v39.csv", 0.8756, "current")]
    if pk.get("go"):
        un.append(("v44", S + "sub_heldout_align_v44.csv", pk["score_w"], f"alignment port, descriptor {pk['desc']}"))
    for tag, js, key, desc in (("v46", F + "v46_best.json", "score_w", "self-calibrated speed profile"),
                               ("v47", F + "fsU_sync_best.json", "score_w", "global synchronisation"),
                               ("v48", F + "fsS_ftps_align_best.json", "score_w", "pseudo-label descriptor"),
                               ("v50", F + "v50_best.json", "score_w", "cost terms")):
        j = jl(js); f = S + f"sub_heldout_{tag}.csv"
        if j is not None:
            print(f"  [{tag}] sim {j[key]:.4f} ({desc}); rows {'written' if os.path.exists(f) else 'not written (gate)'}")
        if j is not None and os.path.exists(f):
            un.append((tag, f, j[key], desc))
    for d in ("cpu", "ft"):
        j = jl(F + f"fsR_{d}_align_best.json")
        if j:
            print(f"  [v44 {d}] sim best {j['score_w']:.4f}: w{j['w_app']:g} r{j['round']} {j['variant']} blend {j['blend']:g} "
                  f"pblend {j['pblend']:g}  per {j['per']}")
    print("\n==== unseen rows (simulation, weighted) ====")
    for n, f, sc, d in sorted(un, key=lambda x: -x[2]):
        print(f"  {n:4s} {sc:.4f} ({sc - 0.8756:+.4f} vs v39)  {d}")
    # ---------------- write ----------------
    out = []
    for n, f, sc, d in sorted(un, key=lambda x: -x[2]):
        s = base.copy()
        s.loc[seen_rows.index, seen_rows.columns] = seen_rows.values
        h = pd.read_csv(f, encoding="utf-8").set_index("clip_id")
        s.loc[h.index, h.columns] = h.values
        name = f"final_{sn}_{n}.csv"
        s.reset_index().to_csv(S + name, index=False, encoding="utf-8")
        out.append((name, n, sc))
    print(f"\n==== candidate submissions (seen rows = {sn}, grouped {ssc:.4f}) ====")
    for name, n, sc in out:
        print(f"  subs/{name:28s} unseen {n} (sim {sc:.4f})")
    print("\n==== suggested order ====")
    print(f"  1. subs/final_{sn}_v39.csv      - seen change only (public moves mostly with seen rows)")
    best_u = max(un, key=lambda x: x[2])
    if best_u[0] != "v39":
        print(f"  2. subs/final_{sn}_{best_u[0]}.csv - best seen + best unseen (private candidate)")
    print("  then the other unseen variants if submissions are left; final picks: best public + best unseen-sim.")


if __name__ == "__main__":
    main()
