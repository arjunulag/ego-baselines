# ego-baselines

Floors, ceilings and a timing check for the hand-box and hand-action scores in the EgoHome egocentric video benchmark.

## Why I built this

I was reading about a new benchmark for first-person (egocentric) video, where a camera on someone's head films them doing chores and a model has to track their hands and say what each hand is doing. Systems scored anywhere from about 0.25 to 0.98 on hand tracking. I wanted to know what those numbers mean. What would a perfect model score if it only looks once a second? What would a model score if it never looks at the video at all? I could answer both questions from the annotations alone, without a GPU.

## What it does

It builds fake "predictions" straight from the human annotations and scores them with the benchmark's own scorer:

- **Ceilings.** The true hand boxes, but only at 0.25 to 30 frames per second. This is the best any model can do at that sampling rate.
- **Timing errors.** The true boxes at 4 fps, with every timestamp moved early or late.
- **Floors.** A "model" that never looks: each hand is a fixed dot for the whole clip, and both hands are "holding something" the whole time.

## How it works

1. Download the gold annotations (one 20 MB file, no video).
2. For each clip, build a prediction in the benchmark's format (ceilings, timing shifts or blind guesses).
3. Pick blind guesses using leave-one-video-out: a clip's guess comes only from the other 45 source videos.
4. Score every clip with the official `egohome.evaluate` and average.
5. Get 95% intervals by resampling whole source videos (2,000 bootstrap samples), because clips cut from one video aren't independent.
6. Write `results/summary.json`, `results/per_clip.csv` and a static report in `site/index.html`.

## Results

137 clips, 46 source videos, 1.99 hours, 417,912 annotated hand-box frames. Mean per-clip score, with 95% intervals.

**Hand boxes (centroid hit fraction):**

| Prediction | Score | 95% interval |
|---|---|---|
| Perfect boxes, 0.25 fps | 0.636 | 0.595 to 0.672 |
| Perfect boxes, 0.5 fps | 0.757 | 0.718 to 0.788 |
| Perfect boxes, 1 fps | 0.885 | 0.854 to 0.906 |
| Perfect boxes, 2 fps | 0.970 | 0.956 to 0.980 |
| Perfect boxes, 4 fps | 0.996 | 0.994 to 0.998 |
| Perfect boxes, 8 fps | 0.999 | 0.999 to 1.000 |
| Perfect boxes, 4 fps, 0.125 s late | 0.955 | 0.938 to 0.967 |
| Perfect boxes, 4 fps, 0.25 s late | 0.854 | 0.818 to 0.881 |
| Perfect boxes, 4 fps, 0.25 s early | 0.856 | 0.821 to 0.879 |
| Perfect boxes, 4 fps, 0.5 s late | 0.699 | 0.653 to 0.734 |
| Blind fixed dot (median box center of other videos) | 0.249 | 0.209 to 0.285 |
| Blind fixed dot (best single spot on other videos) | 0.225 | 0.181 to 0.263 |

**Hand actions (permissible subsegment Dice on Ego4D verb classes):**

| Prediction | Score | 95% interval |
|---|---|---|
| Blind: both hands "hold" for the whole clip | 0.173 | 0.139 to 0.217 |
| Knows when each hand is busy, always says "hold" | 0.192 | 0.156 to 0.242 |
| Knows when each hand is busy, labels shuffled within the clip | 0.226 | 0.199 to 0.265 |

What I took from it:

- **Sampling rate sets a hard ceiling.** Even perfect boxes score only 0.885 at 1 fps, because hands move between looks and the scorer draws straight lines between samples. At 4 fps the ceiling is 0.996.
- **Timing matters as much as position.** Perfect boxes stamped a quarter-second late score 0.854. That's worse than perfect boxes looked at only once a second (0.885).
- **The hand-box floor isn't zero.** A dot that never looks at the video scores 0.249, because in a head-mounted camera's view, hands usually sit just below the middle of the frame.
- **Hand actions are hard to game.** Guessing "hold" everywhere scores 0.173, and knowing exactly when each hand is busy only lifts that to 0.192.

The "best single spot" dot scores lower than the median-center dot. The best spot is tuned to the most frames overall, so it favors the most common camera setups. The score averages over clips, so each clip counts equally.

## Limitations

- No model was run. These are bounds on the metric, not a new tracker.
- Only hand boxes and hand actions. Subtasks and hand captions need an LLM judge and an API key, so I skipped them.
- A "perfect model at k fps" here samples on a fixed grid starting at frame 0. A real model could choose when to look, which might beat this ceiling.
- The timing test moves every box by the same amount. Real timing errors are probably uneven.
- One dataset of household chores. Hands might move differently in factories or warehouses.
- Everything ran on a laptop CPU. The full run takes about 1.5 minutes.

## How to run it

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # on macOS/Linux: .venv/bin/python
.venv/Scripts/python scripts/fetch_data.py
.venv/Scripts/python -m pytest                              # 12 tests
.venv/Scripts/python scripts/run_all.py                     # writes results/
.venv/Scripts/python scripts/motion_check.py                # writes results/motion.json
.venv/Scripts/python scripts/report.py                      # writes site/index.html
```

## Data and privacy

- Data: EgoHome-2h gold annotations from [Hugging Face](https://huggingface.co/datasets/PerceptronAI/EgoHome), licensed CC BY-NC 4.0. The data isn't redistributed here. `fetch_data.py` downloads it into `data/`, which git ignores.
- Only box coordinates, timestamps and labels are used. No video was downloaded or viewed.
- Scoring uses the benchmark's public scoring code (MIT license), pinned in `requirements.txt`.
- No API keys and no network calls besides the one download.
