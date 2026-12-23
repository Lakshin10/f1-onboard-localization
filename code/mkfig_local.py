import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.size": 9, "savefig.dpi": 220, "savefig.bbox": "tight"})

# ---------------- pipeline diagram ----------------
fig, ax = plt.subplots(figsize=(13, 6.4)); ax.set_xlim(0, 130); ax.set_ylim(0, 66); ax.axis("off")
C = dict(inp="#e8e8e8", feat="#dbe9f6", seq="#fde9d0", seen="#d9f0d3", uns="#f3dcef", out="#fff2b3", tr="#e0e0f8")
def box(x, y, w, h, txt, c, fs=7.9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=C[c], ec="0.3", lw=0.9))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")
def arr(x0, y0, x1, y1, c="0.25", ls="-"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, ls=ls, shrinkA=1, shrinkB=1))
box(1, 48, 15, 9, "Onboard clip\n5-15 s, 1080p, 50 fps", "inp", bold=True)
box(1, 29, 15, 9, "Engine audio\n48 kHz", "inp", bold=True)
box(1, 5, 15, 15, "23 circuit maps\n+ 15,240 labelled\ntraining clips\n(train the CNN,\nfine-tune DINOv2,\nlabelled bank)", "inp", fs=7.4, bold=False)
box(20, 51, 25, 9, "Scenery descriptors: DINOv2\n(top crop, logos blanked), 1 fps", "feat")
box(20, 39, 25, 9, "Dense optical flow (DIS), masked;\n3-DOF rotation fit;\n159 features per 40 ms", "feat")
box(20, 27, 25, 9, "Harmonic-salience audio:\n320 pitch bins + 64 bands\nper 40 ms", "feat")
box(20, 7, 25, 9, "Scenery thumbnails 40x15\n(for exact-frame links)", "feat")
arr(16, 54, 20, 55.5); arr(16, 51, 20, 44); arr(16, 33.5, 20, 31.5); arr(16, 50, 20, 13)
box(50, 50, 21, 10, "Retrieval vote share\n(fine-tuned DINOv2-B):\nseen vs unseen routing", "tr")
box(50, 30, 21, 13, "Dilated 1-D CNN ensemble\n(flow + audio, mirror aug.):\nper-step yaw and speed\n-> heading h(t), distance D(t)", "seq")
box(50, 6, 21, 11, "Same-lap exact-frame links:\ntest->train labels,\ntest<->test consensus", "tr")
arr(45, 55.5, 50, 55); arr(45, 43.5, 50, 39); arr(45, 31.5, 50, 34); arr(45, 11.5, 50, 11.5)
box(77, 52, 24, 10, "SEEN: kNN retrieval + joint\nHough fit over (start, speed)\n-> initial start / span", "seen")
box(77, 38, 24, 10, "Labelled-bank sequence alignment\n(appearance + heading + speed),\nscale kappa up to 0.80-1.20", "seen")
box(77, 23, 24, 10, "UNSEEN: cluster clips by\nappearance; name clusters by\nheading-curve evidence", "uns")
box(77, 9, 24, 10, "Heading + speed map matcher\n(alpha 0.5-1.4), transductive\nbank alignment", "uns")
arr(71, 57, 77, 57); arr(89, 52, 89, 48.4); arr(89, 23, 89, 19.4)
arr(71, 52, 77, 29, c="0.35"); arr(71, 40, 77, 43, c="0.5"); arr(71, 33, 77, 14, c="0.5")
box(107, 26, 22, 16, "Per clip:\ncircuit, fraction_start,\nfraction_end,\n6 path points", "out", bold=True)
arr(101, 43, 107, 37); arr(101, 14, 107, 31)
ax.plot([71, 104], [7.5, 3.5], ls="--", color="0.45", lw=1.1); arr(104, 3.5, 112, 25.6, c="0.45", ls="--")
ax.text(86, 4.2, "overrides rows where a same-lap match exists", fontsize=7, color="0.35", style="italic", ha="center")
for xx, t in ((8.5, "inputs"), (32.5, "features"), (60.5, "learned signals / routing"), (89, "localisation"), (118, "output")):
    ax.text(xx, 63.5, t, ha="center", fontsize=9, style="italic")
fig.savefig("figs/fig_pipeline.png"); plt.close(fig)

# ---------------- leaderboard progression + kappa ----------------
P = [("v1 essential-matrix yaw", 0.02808), ("v2 DINOv2-S retrieval", 0.61729), ("v3 unknown-circuit rule", 0.75377),
     ("v4 unseen: clustering + learned yaw", 0.81871), ("v7 HGB yaw (ctx 12)", 0.82160), ("v11 joint fit + CNN yaw", 0.83646),
     ("v16b learned-speed span", 0.84406), ("w0.75 span blend", 0.84574), ("v22 fine-tuned DINOv2-B", 0.85516),
     ("v27b audio speed (fused)", 0.85902), ("v29 6-model yaw", 0.86017), ("v32 svoteP start", 0.86356),
     ("v33b re-routing", 0.87679), ("v36 unseen bank alignment", 0.87983), ("v39 wider alpha", 0.88015),
     ("v40 seen bank alignment", 0.88731), ("v42 hyb, w320", 0.89163), ("v43 span blend 0.5", 0.89449),
     ("v44/v51a unseen port", 0.89526), ("v53 self-trained yaw", 0.89584), ("v55 shared-end links", 0.89840),
     ("v56b exact frames", 0.89901), ("v58 test<->test consensus", 0.89949), ("v61e ensemble A+D", 0.90068),
     ("v62 D+E", 0.90123), ("v63 E", 0.90156), ("v63 F (final)", 0.90183)]
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw=dict(width_ratios=[2.3, 1]))
ys = [p[1] for p in P[2:]]; x = range(len(ys))
ax[0].plot(x, ys, "o-", color="tab:blue", ms=4)
KEY = {"v4 unseen: clustering + learned yaw", "v11 joint fit + CNN yaw", "v22 fine-tuned DINOv2-B", "v27b audio speed (fused)",
       "v33b re-routing", "v36 unseen bank alignment", "v40 seen bank alignment", "v43 span blend 0.5",
       "v55 shared-end links", "v58 test<->test consensus", "v63 F (final)", "v3 unknown-circuit rule", "v16b learned-speed span"}
k = 0
for i, (n, v) in enumerate(P[2:]):
    if n in KEY:
        dy = -18 if k % 2 else 10
        ax[0].annotate(n, (i, v), fontsize=7, xytext=(4, dy), textcoords="offset points", ha="left" if i < 20 else "right",
                       arrowprops=dict(arrowstyle="-", color="0.6", lw=0.6))
        k += 1
ax[0].set_ylim(0.74, 0.915); ax[0].set_xticks([]); ax[0].set_ylabel("public leaderboard score")
ax[0].set_title("(a) public score of our best file over time (v1 0.028 and v2 0.617 off scale)")
ax[0].grid(alpha=0.3)
K = [("A\n0.94-1.06", 0.06, 0.89949, 0.8623), ("D\n0.90-1.10", 0.10, 0.90082, 0.8627), ("E\n0.86-1.14", 0.14, 0.90156, 0.8620),
     ("F\n0.80-1.20", 0.20, 0.90183, None)]
xx = [k[1] for k in K]
ax[1].plot(xx, [k[2] for k in K], "o-", color="tab:blue", label="public (single member)")
ax[1].set_xticks(xx); ax[1].set_xticklabels([k[0] for k in K], fontsize=7.5)
ax[1].set_ylabel("public score"); ax[1].set_xlabel("seen-alignment distance-scale range (half-width)")
a2 = ax[1].twinx(); a2.plot(xx[:3], [k[3] for k in K[:3]], "s--", color="tab:orange", label="grouped validation")
a2.set_ylim(0.855, 0.870); a2.set_ylabel("grouped-validation score", color="tab:orange")
ax[1].legend(loc="upper left", fontsize=7.5); a2.legend(loc="lower right", fontsize=7.5)
ax[1].set_title("(b) wider scale search: flat on validation, +0.0023 public"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig("figs/fig_progress.png"); plt.close(fig)
