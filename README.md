# Matchcut

[![Checks](https://github.com/amoshu121/matchcut/actions/workflows/checks.yml/badge.svg)](https://github.com/amoshu121/matchcut/actions/workflows/checks.yml)

Find likely shots on target in football footage and assemble a highlight reel. A CLIP image encoder scores one frame per second. A separate timeline module merges overlapping windows before FFmpeg cuts the video.

## Try the timeline

The first two commands only need Python. The last command also needs FFmpeg with H.264 support and your own video.

```sh
python timeline.py 1 8 10
python -m unittest test_timeline
python timeline.py 1 8 10 --source match.mp4 --output highlights.mp4
```

The example returns `[(0, 3.5), (5.5, 12.5)]`. The first window starts at zero. The last two detections share one clip. Both silent and audio tracks are supported. The renderer refuses to overwrite an existing output.

## Use a classifier

Install Git, FFmpeg and ffprobe, then use Python 3.12 in an isolated environment. The classifier needs your own fine-tuned state dictionary. The CLIP backbone downloads on first use.

```sh
python -m pip install -r requirements.txt
python -m model.inference match.mp4 result.mp4 --model model/best_model.pth
```

Supply a validation threshold in `best_threshold.json` beside the checkpoint or use the 0.5 fallback. For training, provide `data/clips/{train,valid,test}/{shot,non_shot}/` folders. Run `python -m model.train`, copy the selected weights to `model/best_model.pth` with the matching threshold, then run `python -m model.evaluate`. Use footage and labels you have permission to process. No match footage, access credentials or weights are included.

## Local web app

Start `python -m app.backend` from the repository root. In `app/frontend`, use Node 24 and run `npm install` followed by `npm start`. Open http://localhost:3000. The Flask API binds to loopback. Jobs and their status are local to one process.

## What the tests cover

[Timeline tests](test_timeline.py) exercise ordering, overlapping windows and invalid timestamps. [Video tests](test_video.py) render synthetic clips with and without audio. [Classifier tests](test_classifier.py) use a stand-in encoder to verify layer freezing and output shape. These checks do not measure accuracy on match footage.
