# F1 SLAM: locating a Formula 1 car from onboard video

Given 5 to 15 seconds of onboard video and the track maps, predict which circuit it is, where on the lap the clip starts and ends, and the path driven. Built for a CS-GY 6643 (Computer Vision, NYU, Fall 2026) Kaggle competition.

**Private leaderboard: 0.89924 · public: 0.90183** (first baseline: 0.028) · Team We are checking: Achint Kiran and Lakshin Nagpal · [Project page with demo](https://lakshin10.github.io/projects/f1/)

![Pipeline](docs/figures/pipeline.png)

## The problem

There are 15,240 labelled clips on 20 circuits, but the test set covers 23. Three circuits have no labels at all. The car, halo and helmet fill about half of every frame and never move, which misleads standard motion estimation.

## Approach

1. **Recognise the place.** DINOv2 fine-tuned on the scenery above the car, so the same corner looks alike across sessions and teams.
2. **Measure motion.** A small 1-D CNN reads optical flow and engine sound, and predicts turning rate and speed.
3. **Circuits with labels.** Each clip is aligned as a sequence against a bank of labelled frames.
4. **Circuits without labels.** Clips are grouped by appearance, each group is named by matching its turns to the maps, and the clips are then aligned against each other.
5. **Shared frames.** Clips cut from the same lap share exact frames, which gives metre-level positions where it applies.

## The engine is a speedometer

Engine pitch rises with speed within a gear and drops at each upshift. Adding audio cut the distance error from 4.1% to 2.4% on circuits with labels, and from 7.6% to 3.7% on held-out circuits.

![Engine pitch follows speed](docs/figures/audio_speed_feature.png)

## Results

| Step | Public score |
|---|---|
| Essential-matrix baseline | 0.02808 |
| Frozen DINOv2 retrieval | 0.61729 |
| Separate handling of unknown circuits | 0.75377 |
| Clustering and learned turning rate for those circuits | 0.81871 |
| Fine-tuned descriptor and audio speed | 0.85902 |
| Better routing and alignment | 0.89526 |
| Shared-frame links and wider scale search | **0.90183** |

![Leaderboard progress](docs/figures/leaderboard.png)

### Circuits with labels

Held-out sessions, 2,887 clips. Errors are medians.

| Method | Score | Start error | Distance error |
|---|---|---|---|
| Retrieval and Hough fit | 0.8312 | 6.7 m | 12.4 m |
| + sequence alignment against labelled frames | **0.8623** | 6.0 m | 9.1 m |

![Start positions before and after alignment](docs/figures/alignment_examples.png)

*Grey line: circuit. Black: true clip. Grey cross: start from retrieval. Blue: start and path after alignment.*

### Circuits without labels

Simulated by removing Hungary, Canada and Austria from training. The first four rows are plain averages and the last three are weighted towards the test set, so the two groups are not directly comparable.

| Method | Score |
|---|---|
| Heading matcher with gradient-boosted turning rate | 0.7299 |
| + dilated CNN for turning rate | 0.8035 |
| + three-model ensemble | 0.8075 |
| + audio speed | 0.8320 |
| Alignment between test clips (weighted) | 0.8723 |
| + wider speed range and re-tuning | 0.8819 |
| + self-training and same-lap consensus | **0.8870** |

## Experiments that did not help

| Idea | Result |
|---|---|
| Depth Anything 3 camera poses | 30° median heading error, against 6.2° for our CNN |
| Essential-matrix turning rate | Correlation with the truth of only 0.15 |
| Larger DINOv2 (ViT-L) | Recall@1 of 0.883, against 0.895 for ViT-B |
| Fine-tuned descriptor for clustering unknown circuits | 0.90 circuit accuracy, against 0.997 frozen |
| Pseudo-label fine-tuning on unknown circuits | 0.8745, against 0.8801 |
| Snapping speed to gear lines in the audio | Distance error 4.33% to about 4.2% only |
| Dynamic time warping against other laps | No gain |
| Team-aware audio speed model | +0.0001 on validation, −0.0024 on the leaderboard |

## What I learned

- **Validation design mattered more than any model.** A random split put clips from the same session on both sides and over-predicted gains 2 to 3 times. Holding out whole sessions, and three whole circuits, made validation follow the leaderboard.
- **Sequences beat single frames.** Aligning a whole clip was one of the largest late gains.
- **Off-the-shelf pose models did not transfer.** Depth Anything 3 had a 30° median heading error against about 6° for our small CNN. We think the static car pulls its estimate towards no rotation.

## My part

I built the branch for circuits without labels: clustering and naming, the heading and speed matcher, alignment between test clips, self-training and the same-lap consensus. I also built the audio features and speed models, and ran the experiments on the NYU cluster. Achint built the branch for labelled circuits, the exact-frame matching, the validation splits and the leaderboard analysis.

## Repository

| Path | Contents |
|---|---|
| `code/` | Every script and job as it ran, in one folder so that imports resolve |
| `docs/PIPELINE_DETAILS.md` | The 18 steps behind the final submission, and which files belong to dropped experiments |

## Running it

The competition videos, features and weights are not included. The job scripts use NYU cluster paths under `/scratch/ln2614/f1`; change those first, then follow the [pipeline notes](docs/PIPELINE_DETAILS.md).

## Credits

DINOv2 (Oquab et al., 2024), OpenCV DIS optical flow, and the ideas behind SeqSLAM (Milford and Wyeth, 2012). Anthropic Claude wrote most of the code from our descriptions, helped plan experiments and drafted the write-up. We ran every job, chose what to submit and checked the numbers against the logs.
