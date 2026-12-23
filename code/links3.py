"""Use the shared-end structure of the clips: groups of windows that END on the same frame of one source video.

Groups: union-find over every pair of clips (train + test) whose LAST frames match exactly (thumbnail distance
< --thr; train-train pairs only if their labels give the same end). Then, per clip:
  rule A (group has a labelled TRAIN clip):
     A_exact  a train member at least as long as the clip -> the clip is the last part of that window: start, end and
              path points come straight from the train clip's telemetry (track_fraction, x, y)
     A_end    only shorter train members -> the end is known exactly; the clip is shifted so its end matches
              (start + same shift; path unchanged)
  rule C (test-only group of >= 2 clips on the same circuit, predicted ends within 100 m): consensus end =
     duration-weighted median of the members' predicted ends; every member shifted to it.
Validation: seen = grouped split (val clips vs the bank, rows from the current seen setting), unseen = the
3-circuit simulation (rule C only, rows of the current unseen setting). Each rule is applied to test only if it
improves its validation clips.
"""
import argparse
import glob
import os
import pickle
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from f1common import PATH_FRACS, SUB_COLS, nfc, score_predictions, true_path_points


def dur_of(path):
    cap = cv2.VideoCapture(path); n = cap.get(cv2.CAP_PROP_FRAME_COUNT); f = cap.get(cv2.CAP_PROP_FPS) or 50.0
    cap.release()
    return os.path.basename(path)[:-4], n / f


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


def exact_pairs(L, thr, bs=2048):
    d2 = (L ** 2).sum(1); out = []
    for a in range(0, len(L), bs):
        q = L[a:a + bs]
        dist = ((q ** 2).sum(1)[:, None] + d2[None] - 2 * q @ L.T) / L.shape[1]
        i, j = np.where(dist < thr)
        m = (i + a) < j
        out.append(np.stack([i[m] + a, j[m]], 1))
    return np.concatenate(out)


def wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, 0.5 * c[-1])]


def apply_rules(rows, groups, members_lab, dur, tel, L, rules, max_shift=60.0):
    """rows: DataFrame indexed by clip_id (to modify: the 'query' clips). groups: clip -> group id.
    members_lab: group id -> list of labelled clip ids (with label rows in `lab`). Returns modified rows + rule per clip."""
    out = rows.copy(); used = {}
    lab = members_lab["_lab"]
    for cid in rows.index:
        g = groups.get(cid)
        if g is None:
            continue
        r = rows.loc[cid]; t = nfc(r.track); Lt = L.get(t)
        tm = [m for m in members_lab.get(g, []) if m != cid]
        if tm and ("A_exact" in rules or "A_end" in rules):
            ends = lab.loc[tm]
            if (ends.track.map(nfc) != t).any():
                continue
            e = float(np.median(ends.fraction_end))
            if abs(e - r.fraction_end) * Lt > max_shift:
                continue
            longer = [m for m in tm if dur.get(m, 0) >= dur.get(cid, 1e9) - 0.03]
            if "A_exact" in rules and longer:
                m = max(longer, key=lambda x: dur[x]); T = tel[m]; o = dur[m] - dur[cid]
                ts = T.t_s.to_numpy()
                out.loc[cid, "fraction_start"] = float(np.interp(o, ts, T.track_fraction.to_numpy()))
                out.loc[cid, "fraction_end"] = float(np.interp(dur[m], ts, T.track_fraction.to_numpy()))
                tq = o + PATH_FRACS * dur[cid]
                for k in range(6):
                    out.loc[cid, f"x{k+1}"] = float(np.interp(tq[k], ts, T.x_m.to_numpy()))
                    out.loc[cid, f"y{k+1}"] = float(np.interp(tq[k], ts, T.y_m.to_numpy()))
                used[cid] = "A_exact"
            elif "A_end" in rules:
                d = e - r.fraction_end
                out.loc[cid, "fraction_start"] = min(max(r.fraction_start + d, 0.0), 1.0)
                out.loc[cid, "fraction_end"] = min(max(e, 0.0), 1.0)
                used[cid] = "A_end"
    if "C" in rules:
        grp = pd.Series({c: groups[c] for c in rows.index if c in groups and c not in used})
        for g, cs in grp.groupby(grp).groups.items():
            cs = list(cs)
            if len(cs) < 2:
                continue
            R = rows.loc[cs]; tr_ = R.track.map(nfc)
            if tr_.nunique() != 1:
                continue
            Lt = L.get(tr_.iloc[0]); e = R.fraction_end.to_numpy(float)
            E = wmedian(e, np.array([dur.get(c, 5.0) for c in cs]))
            if np.abs(e - E).max() * Lt > 100:
                continue
            for c, ei in zip(cs, e):
                d = E - ei
                out.loc[c, "fraction_start"] = min(max(rows.loc[c, "fraction_start"] + d, 0.0), 1.0)
                out.loc[c, "fraction_end"] = min(max(E, 0.0), 1.0)
                used[c] = "C"
    return out, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data")
    ap.add_argument("--ends", default="../feats/clip_ends.npz")
    ap.add_argument("--thr", type=float, default=0.005)
    ap.add_argument("--val_rows", required=True, help="seen grouped-split rows (current setting)")
    ap.add_argument("--val_ids", default="../data/val_grp_ids.txt")
    ap.add_argument("--sim_rows", required=True, help="unseen simulation rows (current setting)")
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out_sub", required=True)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    z = np.load(a.ends, allow_pickle=True)
    ids = z["ids"].astype(str); Lf = z["L"].astype(np.float32); sp = z["split"].astype(str)
    tr = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); tr["track"] = tr.track.map(nfc); tr = tr.set_index("clip_id")
    LV = {nfc(t): r["geom"].L for t, r in pickle.load(open("../feats/priors_val.pkl", "rb"))["tracks"].items()}
    LF = {nfc(t): r["geom"].L for t, r in pickle.load(open("../feats/priors_full.pkl", "rb"))["tracks"].items()}
    # durations
    dur = tr.duration_s.to_dict()
    vids = sorted(glob.glob(f"{a.data_dir}/validation/**/*.mp4", recursive=True))
    with Pool(a.workers) as p:
        dur.update(dict(p.map(dur_of, vids, chunksize=32)))
    # groups
    P = exact_pairs(Lf, a.thr)
    uf = UF(len(ids)); n_skip = 0
    for i, j in P:
        if sp[i] == "train" and sp[j] == "train":
            A, B = tr.loc[ids[i]], tr.loc[ids[j]]
            if A.track != B.track or abs(A.fraction_end - B.fraction_end) > 1e-5:
                n_skip += 1; continue
        uf.u(i, j)
    root = np.array([uf.f(i) for i in range(len(ids))])
    size = pd.Series(root).value_counts()
    groups = {ids[i]: int(root[i]) for i in range(len(ids)) if size[root[i]] >= 2}
    print(f"[links] {len(P)} exact last-frame pairs (thr {a.thr}), {n_skip} train-train pairs rejected (labels differ); "
          f"{len(set(groups.values()))} groups of >= 2 clips covering {len(groups)} clips")
    te = [c for c in ids[sp == "test"]]
    spd = dict(zip(ids, sp))
    gtr = {g for c, g in groups.items() if spd[c] == "train"}
    n_a = sum(1 for c in te if groups.get(c) in gtr); n_c = sum(1 for c in te if c in groups and groups[c] not in gtr)
    print(f"[links] test clips in a group with a train clip: {n_a} ({100*n_a/len(te):.1f}%); in test-only groups: {n_c} ({100*n_c/len(te):.1f}%)")

    def lab_members(ok_ids):
        d = {"_lab": tr}
        for c in ok_ids:
            if c in groups:
                d.setdefault(groups[c], []).append(c)
        return d

    tel_all = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m", "track_fraction"])

    def score(df, truth, Ld, tps):
        sc = score_predictions(df.loc[truth.index], truth, Ld, tps); return sc

    keep = {}
    # ---- validation: seen (grouped split) ----
    val = set(l.strip() for l in open(a.val_ids) if l.strip())
    VR = pd.read_csv(a.val_rows, encoding="utf-8").set_index("clip_id"); VR["track"] = VR.track.map(nfc)
    VR = VR[VR.index.isin(val) & VR.index.isin(tr.index)]
    bank = [c for c in tr.index if c not in val]
    need = set(bank) | set(VR.index)
    tel = {c: g.sort_values("t_s") for c, g in tel_all[tel_all.clip_id.isin(need)].groupby("clip_id")}
    truth = tr.loc[VR.index]
    tps = {c: true_path_points(tel[c], truth.loc[c, "duration_s"]) for c in truth.index}
    base_sc = score(VR, truth, LV, tps)
    print("\n==== validation: seen clips (grouped split; bank = non-validation train clips) ====")
    for rules in (["A_exact"], ["A_end"], ["A_exact", "A_end"], ["C"], ["A_exact", "A_end", "C"]):
        mem = lab_members(bank) if any(r.startswith("A") for r in rules) else {"_lab": tr}
        mod, used = apply_rules(VR, groups, mem, dur, tel, LV, rules)
        sc = score(mod, truth, LV, tps); m = sc.index.isin(list(used))
        d = sc.score.mean() - base_sc.score.mean()
        print(f"  {'+'.join(rules):18s}: {m.sum():5d} clips changed; their score {base_sc.score[m].mean():.4f} -> {sc.score[m].mean():.4f}; "
              f"all val {base_sc.score.mean():.4f} -> {sc.score.mean():.4f} ({d:+.4f})")
        for r in rules:
            keep.setdefault(r, []).append(d)
    # ---- validation: unseen simulation (rule C) ----
    SR = pd.read_csv(a.sim_rows, encoding="utf-8").set_index("clip_id"); SR["track"] = SR.track.map(nfc)
    SR = SR[SR.index.isin(tr.index)]
    tel2 = {c: g.sort_values("t_s") for c, g in tel_all[tel_all.clip_id.isin(set(SR.index))].groupby("clip_id")}
    truth2 = tr.loc[SR.index]; tps2 = {c: true_path_points(tel2[c], truth2.loc[c, "duration_s"]) for c in truth2.index}
    b2 = score(SR, truth2, LV, tps2)
    mod, used = apply_rules(SR, groups, {"_lab": tr}, dur, tel2, LV, ["C"])
    s2 = score(mod, truth2, LV, tps2); m = s2.index.isin(list(used))
    dC = s2.score.mean() - b2.score.mean()
    print(f"\n==== validation: unseen simulation, rule C: {m.sum()} clips changed; their score {b2.score[m].mean():.4f} -> "
          f"{s2.score[m].mean():.4f}; all {b2.score.mean():.4f} -> {s2.score.mean():.4f} ({dC:+.4f})")
    # ---- test ----
    ok_rules = [r for r in ("A_exact", "A_end") if max(keep.get(r, [-1])) > 0]
    if keep.get("C") and max(keep["C"]) > 0 and dC > 0:
        ok_rules.append("C")
    print(f"\n[links] rules applied to test: {ok_rules}")
    S = pd.read_csv(a.sub, encoding="utf-8").set_index("clip_id"); S["track"] = S.track.map(nfc)
    T = S[S.index.isin(te)]
    tr_ids = list(tr.index)
    tel3 = {c: g.sort_values("t_s") for c, g in tel_all[tel_all.clip_id.isin(set(c for c in tr_ids if c in groups))].groupby("clip_id")}
    mod, used = apply_rules(T, groups, lab_members(tr_ids), dur, tel3, LF, ok_rules)
    S.loc[mod.index, mod.columns] = mod.values
    S = S.reset_index()[SUB_COLS]
    S.to_csv(a.out_sub, index=False, encoding="utf-8")
    u = pd.Series(used).value_counts()
    print(f"[links] {a.out_sub}: changed {len(used)} test rows: {u.to_dict()}")


if __name__ == "__main__":
    main()
