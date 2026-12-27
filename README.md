# Matchcut

Rank likely shots and goals, review the strongest moments on a match timeline and turn selected timestamps into a highlight reel.

**[▶ Review six match halves](https://amoshu121.github.io/matchcut/)**　 · 　[CLIP weights](#clip-keyframe-classification)　 · 　[Quick start](#run-the-trained-ranker)　 · 　[Checks](https://github.com/amoshu121/matchcut/actions/workflows/checks.yml)

[![Matchcut timeline with five ranked cuts from the first half of Paris SG vs Dijon](docs/preview.png)](https://amoshu121.github.io/matchcut/)

*An actual prediction trace from the temporal ranker. Change the match, number of clips or window width, then download the edit list as CSV. You can preview a matching local video without uploading it.*

## Held-out results

How much context does a shot detector need? Both models use the first 128 components of the same [SoccerNet PCA features](https://huggingface.co/datasets/SoccerNet/SN-Features). The baseline scores one frame per second. The temporal model pools six windows spanning eight seconds before and fifteen seconds after the candidate, and measures changes between adjacent windows.

| Model | Per-second AP ↑ | Hits / 120 | Precision at 5 per half | Event recall |
| --- | ---: | ---: | ---: | ---: |
| Single frame | 0.0904 | 23 | 19.2% | 13.7% |
| **Temporal ranker** | **0.1577** | **38** | **31.7%** | **22.6%** |

With the same review budget, the temporal model found **15 more events**. It still missed 130 of the 168 labeled events, so human review remains useful. It needs future frames and is intended for recorded footage.

<details>
<summary><b>Dataset, split and evaluation protocol</b></summary>

- Source data comes from [SoccerNet features](https://huggingface.co/datasets/SoccerNet/SN-Features/tree/resnet-tf2-pca512) and [v2 annotations](https://huggingface.co/datasets/SoccerNet/SN-Labels). The repository contains model parameters and sample predictions only. Respect the source terms for research use.
- The [downloader](research/download.py) pins both revisions, sorts complete matches, shuffles with seed 121 and selects 60 games. Both halves stay together. The first 36 games train the models, the next 12 choose regularization by validation AP and the final 12 measure performance. This is an independent split of public data, not an official challenge score.
- Both logistic regressions train on all positive seconds and a seeded 14% sample of negative seconds, with balanced class weights. Per-second average precision counts seconds within two seconds of a goal or shot on target as positive.
- Each test half contributes five peaks separated by at least 12 seconds. A hit consumes the nearest unmatched annotation within five seconds. The model score is a logit. The reported AP is calculated before peak selection.
- [Metrics](research/results.json) · [Scoring code](research/spot.py) · [Tests](test_spot.py)

</details>

## Run the trained ranker

Use Python 3.12 and a SoccerNet `ResNET_TF2_PCA512.npy` file sampled at 2 Hz. The [fitted head](research/ranker.npz) contains only NumPy coefficients and an intercept. It prints five timestamps in seconds.

```sh
python -m pip install numpy
python research/spot.py --features 1_ResNET_TF2_PCA512.npy --limit 5
python -m unittest test_spot test_timeline
```

To reproduce the comparison, run the following commands from the repository root. The download uses about 1.4 GB. Training regenerates the ranker, results and the first six test-half score traces.

```sh
python -m pip install scikit-learn
python research/download.py
python research/spot.py --train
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

For a local video, try the [rank-16 adapter](weights/keyframes.pt) with OpenAI CLIP ViT-B/32. The program scores one frame per second, merges overlapping windows and calls FFmpeg. The model learned from annotated action frames. Ordinary play can generate many false positives, so review the candidates before using the reel.

```sh
python -m pip install -r requirements.txt
python -m model.inference match.mp4 highlights.mp4 --adapter weights/keyframes.pt
```

### What the model learned

We used 1,799 live action frames from [SoccerNet V3](https://huggingface.co/datasets/Voxel51/SoccerNet-V3) with [event labels](https://huggingface.co/datasets/SoccerNet/SN-Labels). Goals and shots on target count as positive. Shots off target, fouls and other annotated actions count as negative. All frames from one match stay in one split. Replays are excluded.

| Classifier | Accuracy | Precision | Recall | F1 | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Frozen CLIP + trained head](weights/frozen.pt) | 68.75% | 39.10% | 73.24% | 0.510 | 0.432 |
| [CLIP + rank-16 update](weights/keyframes.pt) | 68.13% | 38.69% | 74.65% | 0.510 | 0.422 |
| [CLIP + auxiliary action labels](weights/multitask.pt) | 61.88% | 35.59% | 88.73% | 0.508 | 0.383 |

**The trade-off.** On 320 test frames from ten games, the frozen classifier caught 52 of 71 positives with 81 false alarms. Fine-tuning caught 53 with 84 false alarms. The follow-up multitask run caught 63 with 114 false alarms. The frozen classifier had the highest test AP. An always-negative rule reaches 77.81% accuracy here while missing every shot. These scores cannot be compared directly with the full-half spotting results above.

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
python -m unittest test_keyframes
```

The split reserves six source validation matches (206 frames) and ten seeded test matches from the source training partition (320 frames). The other 39 matches supply 1,273 training frames. This is a custom research split.

The 20-epoch comparison caches frozen activations, then trains a normalized classifier and optionally a low-rank update to the last visual MLP output projection. The update merges into CLIP for inference. Each checkpoint maximizes validation AP and uses its own validation F1 threshold. The adapted model had higher validation AP (0.382 vs 0.362). The 24-epoch follow-up adds feature centering and seven-way auxiliary supervision during training.

[Initial runs](weights/keyframes.json) · [Multitask run](weights/multitask.json) · [Precision-weighted thresholds](weights/review.json)

</details>

## Train the separate CLIP video classifier

The raw-video path uses CLIP ViT-B/32 and your own fine-tuned weights. The measurements above apply only to the ResNet feature ranker. CLIP training now uses center-biased positive sampling, random flips, a lower backbone learning rate and gradient clipping. Validation uses fixed center frames. The F1 threshold and model weights are saved from the same best validation-loss epoch.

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
