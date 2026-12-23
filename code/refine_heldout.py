"""Refine held-out circuits: naming check, joint positioning, circuit speed profile.

Input: heldout.py outputs (rows + *_clusters.csv), learned yaw/speed files,
frame embeddings, priors (lap-sim speed for the held-out circuits).

1. naming check: per cluster, the share of left turning in the learned yaw
   vs each map's share of left turning; --force_assign overrides names
2. joint positioning (per circuit, iterated): each clip's frames get lap
   positions from its current (s0, alpha); every clip then votes on its own
   start from look-alike frames of OTHER clips (weighted by their yaw fit
   and turning). Candidate starts {current, vote mode} are re-fitted to the
   clip's yaw curve; the best of  mse/2sigma^2 - lambda*log(vote support)  wins.
3. speed profile: learned per-step speed averaged along the lap from the
   placed clips. Modes: sim (lap-sim), scaled (lap-sim x global ratio),
   learned (binned learned speed, lap-sim-scaled fill). eval scores all three
   and saves the best in <out>_meta.json; test uses --speed_mode.
"""
import argparse
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import match as M
from f1common import PATH_FRACS, SUB_COLS, circ_smooth, nfc, score_predictions, summarize_scores, true_path_points
from retrieve import _vote, load_emb

M.G["args"] = SimpleNamespace(fit_drift=False)
ALPHAS = np.linspace(0.85, 1.15, 13)


class Circuit:
    def __init__(self, rec):
        self.g = rec["geom"]; self.s = self.g.s; self.L = self.g.L
        self.psi = np.degrees(self.g.psi); self.v_sim = rec["v_sim"]
        self.set_speed(self.v_sim)

    def set_speed(self, v):
        v = np.maximum(v, 5.0); self.v = v
        self.T = np.concatenate([[0.0], np.cumsum(np.diff(self.s) / (0.5 * (v[1:] + v[:-1])))])

    def trk(self):
        return dict(T=self.T, s=self.s, psi=self.psi, L=self.L)

    def s_at(self, s0, alpha, t):
        T0 = np.interp(s0, self.s, self.T)
        return np.interp(np.minimum(T0 + alpha * np.asarray(t), self.T[-1]), self.T, self.s)

    def left_frac(self):
        d = np.diff(self.psi)
        return float(np.clip(d, 0, None).sum() / max(np.abs(d).sum(), 1e-9))


def load_clip(yaw_dir, cid, gain, dt=0.2):
    d = np.load(f"{yaw_dir}/{cid}.npz")
    t = d["t"]; yaw = d["yaw"].astype(float) * gain
    h = np.concatenate([[0.0], np.cumsum(yaw)])
    dur = (int(d["n_raw_frames"]) - 1) / float(d["native_fps"])
    tau = np.append(np.arange(0, dur, dt), dur)
    sp = d["speed"].astype(float) if "speed" in d.files else None
    return dict(tau=tau, hobs=np.interp(tau, t[: len(h)], h), dur=dur, sp=sp,
                tmid=0.5 * (t[1:len(yaw) + 1] + t[:len(yaw)]), yaw=yaw, turn=float(np.abs(yaw).sum()))


def yaw_fit(circ, clip, s_center, half=12.0, step=1.0):
    s0 = np.clip(np.arange(s_center - half, s_center + half + 1e-9, step), 0, circ.L - 1)
    mse, _ = M.hyp_errors(circ.trk(), clip["tau"], clip["hobs"], s0, ALPHAS)
    if not np.isfinite(mse).any():
        return float(s_center), 1.0, 1e6
    i, j = np.unravel_index(np.argmin(mse), mse.shape)
    return float(s0[i]), float(ALPHAS[j]), float(mse[i, j])


def rows_for(circ, tid, ids, clips, st):
    rows = []
    for c in ids:
        s0, al = st[c][0], st[c][1]
        D = clips[c]["dur"]
        se = circ.s_at(s0, al, D)
        px, py = circ.g.xy_at(circ.s_at(s0, al, PATH_FRACS * D))
        r = dict(clip_id=c, track=tid, fraction_start=float(circ.g.s_to_frac(s0)), fraction_end=float(circ.g.s_to_frac(se)))
        for k in range(6):
            r[f"x{k+1}"] = px[k]; r[f"y{k+1}"] = py[k]
        rows.append(r)
    return rows


def speed_profiles(circ, ids, clips, st, w, bin_m=10.0, min_n=8):
    S, V = [], []
    for c in ids:
        if clips[c]["sp"] is None or w[c] < 0.2:
            continue
        S.append(circ.s_at(st[c][0], st[c][1], clips[c]["tmid"])); V.append(clips[c]["sp"])
    nb = int(np.ceil(circ.L / bin_m))
    sb = (np.arange(nb) + 0.5) * bin_m
    vsim_b = np.interp(sb, circ.s, circ.v_sim)
    if not S:
        return {"sim": circ.v_sim}, 1.0, 0.0
    S = np.concatenate(S); V = np.concatenate(V)
    b = np.clip((S / bin_m).astype(int), 0, nb - 1)
    df = pd.DataFrame({"b": b, "v": V})
    med = df.groupby("b").v.median(); cnt = df.groupby("b").v.size()
    vl = np.full(nb, np.nan)
    good = cnt[cnt >= min_n].index.to_numpy()
    vl[good] = med.loc[good].to_numpy()
    cov = np.isfinite(vl)
    ratio = float(np.median(vl[cov] / vsim_b[cov])) if cov.sum() > 10 else 1.0
    fill = np.where(cov, vl, vsim_b * ratio)
    fill = circ_smooth(fill, 2.0)
    learned = np.interp(circ.s, np.append(sb, circ.L + sb[0]), np.append(fill, fill[0]))
    return {"sim": circ.v_sim, "scaled": circ.v_sim * ratio, "learned": learned}, ratio, float(cov.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "test"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--priors", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--yaw_dir", required=True)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--start_csv", required=True, help="heldout.py rows")
    ap.add_argument("--clusters_csv", required=True, help="heldout.py *_clusters.csv")
    ap.add_argument("--force_assign", default="", help="e.g. 3:2025_dutch,5:2025_dutch")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=3.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--speed_mode", default="sim", choices=["sim", "scaled", "learned"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pri = pickle.load(open(a.priors, "rb"))

    cl = pd.read_csv(a.clusters_csv, encoding="utf-8")
    cl["track"] = cl.track.map(nfc)
    for item in [x for x in a.force_assign.split(",") if x]:
        k, t = item.split(":")
        cl.loc[cl.cluster == int(k), "track"] = nfc(t)
        print(f"[ref] forced cluster {k} -> {nfc(t)}")
    tracks = sorted(cl.track.unique())
    circ = {t: Circuit(pri["tracks"][t]) for t in tracks}
    clips = {c: load_clip(a.yaw_dir, c, a.gain) for c in cl.clip_id}

    # ---- 1. naming check ----
    print("\n[ref] naming check: share of LEFT turning (learned yaw per cluster vs map)")
    lf_map = {t: circ[t].left_frac() for t in tracks}
    print("  maps: " + "  ".join(f"{t}={lf_map[t]:.2f}" for t in tracks))
    for k, g in cl.groupby("cluster"):
        y = np.concatenate([clips[c]["yaw"] for c in g.clip_id])
        lf = float(np.clip(y, 0, None).sum() / max(np.abs(y).sum(), 1e-9))
        t = g.track.iloc[0]
        closest = min(tracks, key=lambda u: abs(lf_map[u] - lf))
        flag = "" if closest == t or abs(lf_map[closest] - lf_map[t]) < 0.03 else f"   <-- closer to {closest}"
        print(f"  cluster {k}: n={len(g):5d}  assigned {t:16s} left share {lf:.2f} (map {lf_map[t]:.2f}){flag}")
    print("  clips per circuit:", cl.track.value_counts().to_dict())

    start = pd.read_csv(a.start_csv, encoding="utf-8").set_index("clip_id")
    E = load_emb(a.emb)
    pos = {c: i for i, c in enumerate(E["clips"])}

    truth = tel = lengths = None
    if a.mode == "eval":
        train = pd.read_csv(f"{a.data_dir}/train.csv", encoding="utf-8"); train["track"] = train.track.map(nfc)
        truth = train.set_index("clip_id").loc[cl.clip_id]
        lengths = {t: r["geom"].L for t, r in pri["tracks"].items()}
        tl = pd.read_csv(f"{a.data_dir}/train_telemetry.csv", usecols=["clip_id", "t_s", "x_m", "y_m"])
        tl = tl[tl.clip_id.isin(set(cl.clip_id))].sort_values(["clip_id", "t_s"]).groupby("clip_id")
        tel = {c: true_path_points(tl.get_group(c), truth.loc[c, "duration_s"]) for c in cl.clip_id}

    def score(rows, label):
        if a.mode != "eval":
            return None
        p = pd.DataFrame(rows)[SUB_COLS].set_index("clip_id")
        sc = score_predictions(p, truth.loc[p.index], lengths, tel)
        ok = sc[sc.track_ok]
        print(f"  [{label}] score {sc.score.mean():.4f}  start med {ok.e_start_m.median():.1f} m mean {ok.e_start_m.mean():.1f} m  "
              f"span med {ok.e_span_m.median():.1f} m  path med {100*ok.e_path.median():.2f}%  "
              f"s_start {ok.s_start.mean():.3f} s_span {ok.s_span.mean():.3f} s_path {ok.s_path.mean():.3f}", flush=True)
        return sc.score.mean()

    all_rows = {m: [] for m in ["sim", "scaled", "learned"]}
    for t in tracks:
        C = circ[t]; ids = [c for c in cl[cl.track == t].clip_id if c in pos and c in start.index]
        print(f"\n[ref] ===== {t}: {len(ids)} clips =====", flush=True)
        st = {}
        for c in ids:
            s0 = float(C.g.frac_to_s(start.loc[c, "fraction_start"]))
            st[c] = yaw_fit(C, clips[c], s0, half=3.0)
        score(rows_for(C, t, ids, clips, st), "initial")
        # frame graph among this circuit's clips
        loc = {c: j for j, c in enumerate(ids)}
        fm = np.isin(E["clip"], [pos[c] for c in ids])
        F = torch.from_numpy(E["emb"][fm].astype(np.float32))
        fcl = np.array([loc[E["clips"][i]] for i in E["clip"][fm]]); ft = E["t"][fm]
        k = min(a.k, max(1, len(F) - 1))
        NI, NS = [], []
        for i in range(0, len(F), 4096):
            s = F[i:i + 4096] @ F.T
            s[torch.from_numpy(fcl[i:i + 4096][:, None] == fcl[None, :])] = -1
            v, j = torch.topk(s, k, dim=1); NI.append(j.numpy()); NS.append(v.numpy())
        NI = np.concatenate(NI); NS = np.concatenate(NS)
        frames_of = {j: np.where(fcl == j)[0] for j in range(len(ids))}

        def weights():
            return {c: float(np.exp(-st[c][2] / (2 * a.sigma ** 2)) * np.clip(clips[c]["turn"] / 45.0, 0.1, 1.0)) for c in ids}

        for it in range(a.iters):
            w = weights()
            lab = np.empty(len(fcl))
            for c in ids:
                fr = frames_of[loc[c]]
                lab[fr] = C.s_at(st[c][0], st[c][1], ft[fr])
            wc = np.array([w[c] for c in ids])
            new, moved = {}, 0
            for c in ids:
                fr = frames_of[loc[c]]
                nb = NI[fr]; ns = NS[fr]
                Tn = np.interp(lab[nb], C.s, C.T) - st[c][1] * ft[fr][:, None]
                okm = Tn >= 0
                vals = np.interp(Tn[okm], C.T, C.s)
                wts = (np.exp((ns[okm] - 1.0) / 0.05) * wc[fcl[nb[okm]]])
                if wts.sum() <= 0 or len(vals) < 3:
                    new[c] = st[c]; continue
                mode, _ = _vote(vals, wts, C.L)
                supp = lambda x: (wts[np.abs(vals - x) < 20].sum() + 1e-3) / (wts.sum() + 1e-3)
                best = None
                for cand in {round(st[c][0], 1), round(float(mode), 1)}:
                    s_, a_, e_ = yaw_fit(C, clips[c], cand)
                    cost = e_ / (2 * a.sigma ** 2) - a.lam * np.log(supp(s_) + 0.02)
                    if best is None or cost < best[0]:
                        best = (cost, (s_, a_, e_))
                new[c] = best[1]
                moved += abs(best[1][0] - st[c][0]) > 30
            st = new
            print(f"  iter {it+1}: {moved} clips moved > 30 m", flush=True)
            score(rows_for(C, t, ids, clips, st), f"iter {it+1}")

        w = weights()
        profs, ratio, cov = speed_profiles(C, ids, clips, st, w)
        print(f"  speed: learned/lap-sim ratio {ratio:.3f}, lap coverage {100*cov:.0f}%")
        for m in ["sim", "scaled", "learned"]:
            C.set_speed(profs.get(m, C.v_sim))
            st_m = {c: yaw_fit(C, clips[c], st[c][0], half=5.0) for c in ids}
            score(rows_for(C, t, ids, clips, st_m), f"speed={m}")
            all_rows[m] += rows_for(C, t, ids, clips, st_m)
        C.set_speed(C.v_sim)

    meta = {}
    if a.mode == "eval":
        print("\n[ref] ===== all held-out clips =====")
        res = {m: score(all_rows[m], f"ALL speed={m}") for m in all_rows}
        meta["speed_mode"] = max(res, key=res.get)
        print(f"[ref] best speed mode: {meta['speed_mode']}")
        out = pd.DataFrame(all_rows[meta["speed_mode"]])[SUB_COLS]
    else:
        out = pd.DataFrame(all_rows[a.speed_mode])[SUB_COLS]
    out.to_csv(a.out, index=False, encoding="utf-8")
    json.dump(meta, open(a.out.replace(".csv", "_meta.json"), "w"))
    print(f"[ref] wrote {len(out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
