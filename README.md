# Matchcut

Rank likely shots and goals, review the strongest moments on a match timeline and turn selected timestamps into a highlight reel.

**[▶ Review six match halves](https://amoshu121.github.io/matchcut/)**　 · 　[Train CLIP in Colab](https://colab.research.google.com/github/amoshu121/matchcut/blob/main/train.ipynb)　 · 　[CLIP results](#clip-keyframe-classification)　 · 　[Checks](https://github.com/amoshu121/matchcut/actions/workflows/checks.yml)

[![Matchcut timeline with five ranked cuts from the first half of Paris SG vs Dijon](docs/preview.png)](https://amoshu121.github.io/matchcut/)

*An actual prediction trace from the temporal ranker. Change the match, number of clips or window width, then download the edit list as CSV. You can preview a matching local video without uploading it.*

## Held-out results

How many clips does an editor have to check? The full-match experiment ranks shots on target and goals in **12 held-out games** with 168 labeled events. Each half contributes up to five candidates.

| Model | Per-second AP ↑ | Clips | Hits | False alarms | Precision | Event recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single frame | 0.0904 | 120 | 23 | 97 | 19.2% | 13.7% |
| Temporal windows | 0.1577 | 120 | 38 | 82 | 31.7% | 22.6% |
| **Windows + temporal CNN** | **0.1943** | 120 | **40** | 80 | 33.3% | **23.8%** |
| Same model, filter weak peaks | 0.1943 | 78 | 28 | **50** | **35.9%** | 16.7% |

The demo uses the combined model. Turn on **Filter weak peaks** to review fewer candidates. In this sample that saved 42 reviews, losing 12 hits and removing 30 false alarms. Some halves had no surviving peaks. The default model still missed 128 events. It needs future frames and is intended for reviewing recorded games.

<details>
<summary><b>Dataset, split and evaluation protocol</b></summary>

- Source data comes from [SoccerNet features](https://huggingface.co/datasets/SoccerNet/SN-Features/tree/resnet-tf2-pca512) and [v2 annotations](https://huggingface.co/datasets/SoccerNet/SN-Labels). The repository contains model parameters and sample predictions only. Respect the source terms for research use.
- The [downloader](research/download.py) pins both revisions, sorts complete matches, shuffles with seed 121 and selects 60 games. Both halves stay together. The first 36 games train the models, the next 12 choose regularization by validation AP and the final 12 measure performance. This is an independent split of public data, not an official challenge score.
- Both logistic regressions train on all positive seconds and a seeded 14% sample of negative seconds, with balanced class weights. Per-second average precision counts seconds within two seconds of a goal or shot on target as positive.
- Each test half contributes five peaks separated by at least 12 seconds. A hit consumes the nearest unmatched annotation within five seconds. The model score is a logit. The reported AP is calculated before peak selection.
- The first two runs use 128 PCA components. Temporal windows cover eight seconds before and fifteen seconds after a candidate. The convolutional network uses 256 components and an auxiliary task that includes shots off target. Validation AP selected epoch 5 of 18 and equal weights for the two temporal models. The filter retained at least 85% of validation hits. On the test set it retained 70%. These follow-up comparisons reuse the same test games.
- [Original metrics](research/results.json) · [Per-game comparisons](weights/sequence.json) · [Training](research/sequence.py) · [Scoring](research/select_cuts.py)

</details>

## Run the trained ranker

Use Python 3.12 and a SoccerNet `ResNET_TF2_PCA512.npy` file sampled at 2 Hz. The ensemble uses the [window model](research/ranker.npz) and [trained temporal network](weights/sequence.pt). It prints timestamps in seconds. Omit `--selective` for the default five peaks.

```sh
python -m pip install numpy torch scikit-learn
python -m research.select_cuts --features 1_ResNET_TF2_PCA512.npy --selective
python -m unittest test_spot test_timeline
```

To reproduce the comparison, run the following commands from the repository root. The download uses about 1.4 GB. The last step checks the per-game counts against the saved report and generates the six demo traces.

```sh
python research/download.py
python research/spot.py --train
python -m research.sequence
python -m research.select_cuts --demo
```

## Cut your video

Choose a half in the [browser](https://amoshu121.github.io/matchcut/), set the duration and select **Export CSV**. Use a video that starts at the same point as that half. The first command checks the list. The second renders each interval using its exact start and end times, including half-second boundaries.

```sh
python timeline.py --csv matchcut-0.csv
python timeline.py --csv matchcut-0.csv --source half.mp4 --output reel.mp4
```

Pass the predicted timestamps for the corresponding half to [the renderer](timeline.py). These examples use sample times. The default five-second windows merge when they overlap. FFmpeg needs H.264 support. An existing output file will be preserved.

```sh
python timeline.py 1 8 10
python timeline.py 1 8 10 --source match.mp4 --output highlights.mp4
```

## CLIP keyframe classification

For a short review list, the [frozen CLIP head](weights/frozen.pt) supports a validation threshold of 0.657873. On annotated action frames this reduced false alarms from 81 to 25 and hits from 52 to 28. The program samples once per second. The optional spacing and total clip limit below further restrict a local video. Ordinary play can generate many false positives, so review the candidates before using the reel.

```sh
python -m pip install -r requirements.txt
python -m model.inference match.mp4 highlights.mp4 --adapter weights/frozen.pt --threshold 0.657873 --spacing 12 --max-cuts 10
```

### What the model learned

We used 1,799 live action frames from [SoccerNet V3](https://huggingface.co/datasets/Voxel51/SoccerNet-V3) with [event labels](https://huggingface.co/datasets/SoccerNet/SN-Labels). Goals and shots on target count as positive. Shots off target, fouls and other annotated actions count as negative. All frames from one match stay in one split. Replays are excluded.

| Classifier | Accuracy | Precision | Recall | F1 | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Frozen CLIP + trained head](weights/frozen.pt) | 68.75% | 39.10% | 73.24% | 0.510 | 0.432 |
| [CLIP + rank-16 update](weights/keyframes.pt) | 68.13% | 38.69% | 74.65% | 0.510 | 0.422 |
| [CLIP + auxiliary action labels](weights/multitask.pt) | 61.88% | 35.59% | 88.73% | 0.508 | 0.383 |
| [Frozen image probe](weights/prompts.json) | 69.69% | 38.98% | 64.79% | 0.487 | 0.429 |
| [Frozen image + text probe](weights/prompts.json) | 70.63% | 41.61% | 80.28% | 0.548 | 0.438 |
| [Both encoders fine-tuned](weights/joint.json) | 69.06% | 39.23% | 71.83% | 0.507 | 0.442 |

**The trade-off.** On 320 test frames from ten games there are just 71 positives. An always-negative rule reaches 77.81% accuracy while missing every shot. The joint model improved test AP by 0.010 over the frozen head. At the displayed thresholds it lost one hit and removed two false alarms. One action frame per event cannot measure the number of false cuts in a full match.

### What did the text encoder add?

The [probe experiment](model/prompt_probe.py) pairs each image with twelve football descriptions, each phrased three ways. Adding their similarities to the frozen image features produced 57 hits and 80 false alarms, compared with 46 hits and 72 false alarms for the same image-only probe. Language helped recall but also increased false alarms in this comparison.

The [joint run](model/joint.py) trained **both** ViT-B/32 encoders for eight epochs on a T4. It aligned images to seven action descriptions and also trained a binary objective for goals or shots on target. Three prompt templates were averaged at evaluation. Validation AP selected epoch 4. The deployment copy stores the visual tower and seven learned text prototypes. The full optimizer checkpoint also contains the text tower.

| Validation rule | Model | Hits | False alarms | Misses | Test precision | Test recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Recall ≥ 70% | Frozen | 52 | 81 | 19 | 39.1% | 73.2% |
| Recall ≥ 70% | Joint | 51 | 79 | 20 | 39.2% | 71.8% |
| False positive rate ≤ 15% | Frozen | 32 | 46 | 39 | 41.0% | 45.1% |
| False positive rate ≤ 15% | Joint | 30 | 39 | 41 | 43.5% | 42.3% |
| False positive rate ≤ 10% | Frozen | 28 | 25 | 43 | 52.8% | 39.4% |
| False positive rate ≤ 10% | Joint | 27 | 30 | 44 | 47.4% | 38.0% |

The validation rules use 206 frames, including 167 negatives. Test rates can differ. For example, the joint model's 15% rule yielded 39 false alarms among 249 negatives (15.7%). Use the frozen head for the stricter setting. [Baseline metrics](weights/screening.json) · [Joint metrics](weights/screening-joint.json) · [Threshold code](model/screening.py)

To reproduce the joint model, run the [Colab notebook](train.ipynb), extract the downloaded archive, and use the following command. The threshold applies to the joint model trained in this run. Use your own validation threshold after retraining. The clip limit applies to the entire video.

```sh
python -m model.inference match.mp4 highlights.mp4 --joint football/joint.pt --threshold 0.3088221848 --spacing 12 --max-cuts 10
```

For a shorter review list, use `--threshold 0.716872` with `keyframes.pt`. This validation F0.5 threshold reduced false alarms from 84 to 22 while cutting true positives from 53 to 15. The default threshold favors F1. The follow-up experiments reused the same test set after the initial comparison, so their results are exploratory.

<details>
<summary><b>Reproduce the CLIP runs and inspect the metrics</b></summary>

Use the public action images and respect the source terms. The download uses about 2.8 GB. No training images or match videos are included.

```sh
python research/actions.py data/actions
python -m model.keyframes data/actions
python -m model.train_keyframes data/actions
python -m model.multitask data/actions
python -m model.review_thresholds data/actions
python -m model.prompt_probe data/actions
python -m model.screening data/actions --weights weights
python -m unittest test_keyframes
```

The split reserves six source validation matches (206 frames) and ten seeded test matches from the source training partition (320 frames). The other 39 matches supply 1,273 training frames. This is a custom research split.

The 20-epoch comparison caches frozen activations, then trains a normalized classifier and optionally a low-rank update to the last visual MLP output projection. The update merges into CLIP for inference. Each checkpoint maximizes validation AP and uses its own validation F1 threshold. The adapted model had higher validation AP (0.382 vs 0.362). The 24-epoch follow-up adds feature centering and seven-way auxiliary supervision during training.

[Initial runs](weights/keyframes.json) · [Multitask run](weights/multitask.json) · [Precision-weighted thresholds](weights/review.json)

</details>

## Train the separate CLIP video classifier

The raw-video training path uses CLIP ViT-B/32 and your own clips. It has no reported holdout score here. Training uses center-biased positive sampling, random flips, a lower backbone learning rate and gradient clipping. Validation uses fixed center frames. The F1 threshold and model weights are saved from the same best validation-loss epoch.

Install Git, FFmpeg and ffprobe. Prepare your authorized match data under `data/SoccerNet/{train,valid,test}` or supply clips under `data/clips/{train,valid,test}/{shot,non_shot}/`. Keep complete matches in a single split.

```sh
python -m pip install -r requirements.txt
python -m data_processing.label_parser --split train
python -m data_processing.label_parser --split valid
python -m data_processing.label_parser --split test
python -m model.train
python -m model.evaluate
python -m model.inference match.mp4 result.mp4 --model model/best_model.pth
```

The local upload app runs with `python -m app.backend`. In `app/frontend`, use Node 24 and run `npm install` then `npm start`. Open http://localhost:3000. The CLIP backbone downloads on first use. The app uses your full checkpoint when available, and otherwise loads the bundled frozen-backbone classifier. Use the command line above to select either fine-tuned adapter.
