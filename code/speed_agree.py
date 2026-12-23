"""Label-free check on TEST: which speed model agrees best with the (independent) retrieval span?

For seen test clips the fine-tuned retrieval + joint fit gives a span (metres) that does not use
any learned speed. Each speed model's integrated distance is compared with it: the model whose
distance agrees better with retrieval is more accurate on test (retrieval error is common to all).
Also builds fused speed dirs (geometric mean of models).
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd

from f1common import nfc


def dist(d, c, dur):
    f = os.path.join(d, c + ".npz")
    if not os.path.exists(f):
        return np.nan
    z = np.load(f); t = z["t"].astype(float); v = z["speed"].astype(float)
    n = min(len(v), len(t) - 1)
    D = (v[:n] * np.diff(t[: n + 1])).sum()
    return D * dur / max(t[n] - t[0], 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="../subs/ret_ftall_test.csv")
    ap.add_argument("--heldout_csv", default="../subs/sub_heldout_bank_v19.csv")
    ap.add_argument("--priors", default="../feats/priors_full.pkl")
    ap.add_argument("--dirs", default="ens:../feats/yaw_ens,audio:../feats/yaw_seq_a,flow_g1:../feats/yaw_seq_g1")
    ap.add_argument("--data_dir", default="../data")
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))
    r = pd.read_csv(a.rows, encoding="utf-8"); r["track"] = r.track.map(nfc)
    ho = set(pd.read_csv(a.heldout_csv).clip_id)
    r = r[~r.clip_id.isin(ho)]
    L = r.track.map(lambda t: pri["tracks"][t]["geom"].L)
    r["span_ret"] = (r.fraction_end - r.fraction_start).clip(lower=0) * L
    import glob
    dur = {}
    for c in r.clip_id:
        f = os.path.join("../feats/flowfeat/validation", c + ".npz")
        if os.path.exists(f):
            z = np.load(f); dur[c] = (int(z["n_raw_frames"]) - 1) / float(z["native_fps"])
    r = r[r.clip_id.isin(dur)]
    D = {}
    for spec in a.dirs.split(","):
        n, d = spec.split(":", 1)
        D[n] = np.array([dist(d, c, dur[c]) for c in r.clip_id])
    if "ens" in D and "audio" in D:
        D["fused(ens,audio)"] = np.sqrt(D["ens"] * D["audio"])
    ok = (r.span_ret.to_numpy() > 100)
    print(f"[agree] {ok.sum()} seen test clips with retrieval span > 100 m")
    for n, x in D.items():
        e = np.log(x[ok] / r.span_ret.to_numpy()[ok])
        e = e[np.isfinite(e)]
        print(f"  {n:18s} |log(D/span_retrieval)| median {100*np.median(np.abs(e)):.2f}%  mean {100*np.mean(np.abs(e)):.2f}%  "
              f"bias {100*np.median(e):+.2f}%  within 3% {100*np.mean(np.abs(e) < .03):.0f}%")
    if "ens" in D and "audio" in D:
        x = np.log(D["audio"] / D["ens"]); x = x[np.isfinite(x)]
        print(f"  audio vs ens: median {100*np.median(x):+.2f}%, |diff| median {100*np.median(np.abs(x)):.2f}%")


if __name__ == "__main__":
    main()
