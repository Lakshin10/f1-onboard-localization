# F1 SLAM (CS-GY 6643 Project 5) — code

Team "We are checking": Achint Kiran and Lakshin Nagpal.
Final submission: `subs/final_v63_f.csv`, public 0.90183.

Every script is kept exactly as it ran, in one flat folder, so the imports resolve and every result can
be traced to a job. Section 4 sorts the files into the final pipeline and the experiments that were tried and
dropped.

## 1. Environment

- Python 3 with numpy, pandas, scipy, scikit-learn, opencv-python, torch, matplotlib; `ffmpeg` on the PATH.
- Pretrained weights: DINOv2 ViT-S/14 and ViT-B/14 (torch hub `facebookresearch/dinov2`). Depth Anything 3 is used only by
  the dropped experiment `da3_probe.py`.
- No external data.
- On NYU HPC every job runs inside a Singularity overlay through two small wrappers that are not part of this folder:
  `/scratch/ln2614/f1/ctr.sh` (CPU) and `ctr_gpu.sh` (A100). Each `run_*.sh` / `*.sbatch` passes its body to the wrapper
  as a heredoc. Outside that cluster, run the body directly.
- Partitions: CPU `n2c48m24` (24 cores, 22 GB), GPU `c12m85-a100-1` (A100), account `cs_gy_6643-2026fa`.

## 2. Folder layout expected by the scripts

```
f1/
  code/    this folder (run everything from here)
  data/    competition files: train.csv, train_telemetry.csv, sample_submission.csv, tracks/*.csv,
           train/*.mp4, validation/*.mp4 (= the test clips), plus val_grp_ids.txt (written by session_split.py)
  feats/   all intermediate features and row files
  subs/    submission files
  logs/    sbatch logs
```

## 3. How `final_v63_f.csv` was produced (in order)

| Step | Job script(s) | Main code | Output |
|---|---|---|---|
| 1 | `dl.sbatch` | `download.py` | competition data |
| 2 | `priors.sbatch` | `build_priors.py`, `f1common.py` | circuit geometry + speed profiles (`feats/priors_*.pkl`) |
| 3 | `run_day1.sh` | `session_split.py` | grouped (session-held-out) validation split `data/val_grp_ids.txt` |
| 4 | `feat_train.sbatch`, `feat_validation.sbatch` | `flowfeat.py` | DIS optical-flow features, 159 per 40 ms step |
| 5 | `run_afeat.sh` (SPLIT=train / validation) | `audio_feats.py` | harmonic-salience audio features |
| 6 | `emb_cpu.sbatch` | `embed.py` | frozen DINOv2-S descriptors (unseen clustering and bank) |
| 7 | `run_extract.sh`, `run_ft_all.sh` | `extract_frames.py`, `finetune_dino.py`, `placelib.py` | fine-tuned DINOv2-B place descriptor (seen retrieval and labelled bank) |
| 8 | `run_seq_grp.sh`, `run_seq_seed.sh`, `run_seq_audio.sh`, `run_seq_audio2.sh`, `run_ens.sh` | `learn_seq.py`, `ens_yaw.py`, `mix_yaw.py` | per-step yaw and speed from the dilated 1-D CNN ensemble (flow-only and flow+audio) |
| 9 | `run_v32.sh`, `run_v35.sh` | `retrieve.py`, `speed_span.py`, `reroute.py` | seen start/span from retrieval + joint Hough fit (svoteP); re-routing of misrouted seen clips |
| 10 | `run_v37.sh`, `run_v38.sh` | `heldout.py`, `match.py`, `heldout_bank.py` | unseen: clustering, naming, heading+speed matcher, bank flip |
| 11 | `run_v39.sh`, `run_v44.sh`, `run_v51.sh` | `bank_align.py`, `cfg_args.py` | unseen: transductive bank alignment |
| 12 | `run_v52s.sh`, `run_v52t.sh`, `run_v52c.sh`, `run_v53.sh` | `yaw_selftrain.py`, `rows_eval.py`, `chain_test.sh` | unseen: self-trained yaw, row fusion -> `final_v43_v53.csv` |
| 13 | `run_v45.sh` | `seen_align3.py` | seen: labelled-bank sequence alignment (v43 setting) |
| 14 | `run_links2.sh`, `run_v55.sh` | `clip_links2.py`, `links3.py` | shared-end links test->train -> `final_v55.csv` |
| 15 | `run_v56.sh`, `run_v56b.sh` | `thumbs_all.py`, `efm.py` | exact frame matching to same-lap training clips -> `final_v56b.csv` |
| 16 | `run_v58.sh` | `thumbs_all.py`, `tlink.py` | test<->test same-lap consensus for unseen clips -> `final_v58.csv` |
| 17 | `run_v60.sh`, `run_v61.sh`, `run_v62.sh` | `seen_align5.py`, `fuse_pick.py`, `v61_variants.py` | seen alignment geometry and ensemble members A-E |
| 18 | `run_v63.sh` | `seen_align5.py`, `v63_files.py` | member F (distance scale 0.80-1.20) on `final_v58` -> **`final_v63_f.csv`** |

Shared modules: `f1common.py` (maps, metric re-implementation, submission checks), `placelib.py`, `heldout_bank.py`,
`speed_span.py`, `retrieve.py`, `cfg_args.py`.

Submitting: `./submit.sh subs/<file>.csv "message"` (a thin wrapper around the Kaggle CLI, not included).

Figures: `run_figs.sh` runs `make_figs.py` and writes `../report_figs/*.png`; the pipeline diagram and the
leaderboard plots come from `mkfig_local.py` (no data needed).

## 4. Experiments that were tried and are NOT in the final pipeline

Kept for completeness; the main results are in the README.

- Early baselines: `extract_yaw.py` (essential-matrix yaw), `learn_yaw.py` (gradient-boosted yaw), `refine_seen.py`,
  `refine_heldout.py`, `run_heldout_v4.sh`, `run_heldout_v7.sh`, `run_v8.sh`, `run_mbr.sh`, `run_joint.sh`,
  `run_fullsim.sh` (simulation harness, used for selection), `diag_*.py`, `compare_runs.py`, `shift_check.py`
  (importance weights; used for selection).
- Descriptors: `head_train.py`, `emb_cpu2.sh` / `run_ret_tag.sh` (ViT-B 1 fps, ViT-S 2 fps), `run_ftL.sh` (ViT-L),
  `fuse_emb.py` (descriptor fusion), `run_v48.sh` (pseudo-label fine-tune).
- Pose / yaw: `da3_probe.py`, `run_da3.sh`, `run_v31.sh` (Depth Anything 3), `yaw_eval.py`, `run_v54*.sh` (second
  self-training round).
- Audio: `audio_probe.py`, `audio_eval.py`, `audio_speed.py` (gear-line snapping), `straights_check.py`.
- Unseen: `calib_profile.py`, `calib_v.py` (speed-profile self-calibration), `sync_align.py` (global synchronisation),
  `probe_clusters.py`, `make_probes.py`, `run_rev.sh`.
- Seen: `seen_align.py`, `seen_align2.py`, `seen_align4.py` (earlier rounds), `seen_fuse.py`, `racing_line.py`,
  `dtw_align.py` (`run_v57.sh`), `team_clusters.py` + `span_rescale.py` (`run_v59*.sh`).
- Data structure checks: `groups.py`, `clip_links.py`, `overlap_check.py`.
