"""Run every baseline and oracle, score them with the official EgoHome scorer, and save the numbers.

    python scripts/run_all.py            # reads data/metadata.jsonl, writes results/

Takes about a minute on a laptop CPU. No video, no model, no API key.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from egohome.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from egobase import baselines as B  # noqa: E402

DATA = ROOT / "data" / "metadata.jsonl"
OUT = ROOT / "results"
BOOT = 2000
SEED = 0



def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def per_clip(gold: list[dict], task: str, make) -> list[float]:
    """Score each clip on its own with the official scorer. make(row) -> prediction for that task."""
    return [evaluate([g], {g["clip_id"]: {task: make(g)}})[task]["score"] for g in gold]


def video_bootstrap(gold: list[dict], scores: list[float], rng: np.random.Generator) -> tuple[float, float]:
    """95% interval for the mean clip score, resampling whole source videos (clips from one video aren't independent)."""
    vids = sorted({g["source_video_id"] for g in gold})
    idx = {v: [i for i, g in enumerate(gold) if g["source_video_id"] == v] for v in vids}
    s = np.asarray(scores)
    means = []
    for _ in range(BOOT):
        pick = rng.choice(len(vids), size=len(vids), replace=True)
        rows = np.concatenate([idx[vids[k]] for k in pick])
        means.append(s[rows].mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    t0 = time.time()
    gold = load(DATA)
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)
    rows_out, table = {}, {}

    def record(task, name, scores, kind, note):
        assert len(scores) == len(gold)
        lo, hi = video_bootstrap(gold, scores, rng)
        table.setdefault(task, []).append(
            {"name": name, "kind": kind, "score": float(np.mean(scores)), "ci95": [lo, hi], "note": note})
        rows_out[(task, name)] = scores
        print(f"{task:12s} {name:55s} {np.mean(scores):.3f}  [{lo:.3f}, {hi:.3f}]", flush=True)

    # ---- hand boxes: perfect boxes, limited by how often the model looks --------------------------
    for fps in (0.25, 0.5, 1, 2, 4, 8, 30):
        record("hand_boxes", f"Perfect boxes, sampled at {fps:g} fps",
               per_clip(gold, "hand_boxes", lambda g, f=fps: B.oracle_subsample(g, f)),
               "oracle", "gold boxes at each sample time, scorer interpolates between them")

    # ---- hand boxes: perfect boxes, stamped late or early ----------------------------------------
    for fps, shift in ((4, 0.125), (4, 0.25), (4, 0.5), (4, -0.25), (1, 0.5)):
        record("hand_boxes", f"Perfect boxes at {fps} fps, stamped {shift:+g} s",
               per_clip(gold, "hand_boxes", lambda g, f=fps, s=shift: B.oracle_subsample(g, f, s)),
               "timing", "gold boxes with every timestamp moved by the shift")

    # ---- hand boxes: blind fixed point, fit on other videos --------------------------------------
    grids = {s: {} for s in B.SIDES}
    for vid, rs in B.by_video(gold).items():
        for s in B.SIDES:
            grids[s][vid] = B.hit_grid(rs, s)
    total = {s: sum(grids[s].values()) for s in B.SIDES}
    lovo_best = {vid: {s: B.argmax_point(total[s] - grids[s][vid]) for s in B.SIDES} for vid in grids["left"]}
    lovo_median = B.leave_one_video_out(gold, lambda rs: {s: B.median_point(rs, s) for s in B.SIDES})
    record("hand_boxes", "Blind: one fixed point per hand (best spot, other videos)",
           per_clip(gold, "hand_boxes", lambda g: B.fixed_point_boxes(g["duration_sec"], lovo_best[g["source_video_id"]])),
           "blind", "never looks at the video; point chosen on the other 45 videos")
    record("hand_boxes", "Blind: one fixed point per hand (median center, other videos)",
           per_clip(gold, "hand_boxes", lambda g: B.fixed_point_boxes(g["duration_sec"], lovo_median[g["source_video_id"]])),
           "blind", "never looks at the video; median box center on the other 45 videos")
    all_best = {s: B.argmax_point(total[s]) for s in B.SIDES}

    # ---- hand actions ----------------------------------------------------------------------------
    lovo_verb = B.leave_one_video_out(gold, B.majority_verb)
    record("hand_actions", "Blind: both hands 'hold' for the whole clip (verb from other videos)",
           per_clip(gold, "hand_actions", lambda g: B.constant_actions(g["duration_sec"], lovo_verb[g["source_video_id"]])),
           "blind", "never looks at the video; most common verb (by time) on the other 45 videos")
    record("hand_actions", "Knows when each hand acts, always guesses 'hold'",
           per_clip(gold, "hand_actions", lambda g: B.presence_oracle_actions(g, lovo_verb[g["source_video_id"]])),
           "oracle", "gold segment timing, one constant verb")
    shuffle_scores = []
    for k in range(5):
        r = np.random.default_rng(100 + k)
        shuffle_scores.append(per_clip(gold, "hand_actions", lambda g: B.gold_label_shuffle(g, r)))
    record("hand_actions", "Knows when each hand acts, labels shuffled within the clip (5 seeds)",
           list(np.mean(shuffle_scores, axis=0)), "oracle", "gold timing, the clip's own verbs in random order")

    # ---- facts about the data --------------------------------------------------------------------
    vt = B.verb_time(gold)
    tot = sum(vt.values())
    facts = {
        "clips": len(gold),
        "source_videos": len({g["source_video_id"] for g in gold}),
        "hours": sum(g["duration_sec"] for g in gold) / 3600,
        "hand_box_frames": sum(len(B.gold_track(g, s)) for g in gold for s in B.SIDES),
        "lovo_verbs": sorted(set(lovo_verb.values())),
        "top_verbs_share_of_time": [[v, t / tot] for v, t in vt.most_common(5)],
        "best_fixed_point_all_videos": all_best,
        "lovo_best_points_range": {s: [[min(p[s][i] for p in lovo_best.values()), max(p[s][i] for p in lovo_best.values())]
                                       for i in (0, 1)] for s in B.SIDES},
        "bootstrap": {"resamples": BOOT, "unit": "source video", "seed": SEED},
        "runtime_sec": None,
    }
    facts["runtime_sec"] = round(time.time() - t0, 1)

    summary = {"results": table, "facts": facts}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(OUT / "per_clip.csv", "w", newline="") as f:
        w = csv.writer(f)
        names = list(rows_out)
        w.writerow(["clip_id", "source_video_id"] + [f"{t}: {n}" for t, n in names])
        for i, g in enumerate(gold):
            w.writerow([g["clip_id"], g["source_video_id"]] + [f"{rows_out[k][i]:.5f}" for k in names])
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
