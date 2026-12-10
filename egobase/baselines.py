"""Baselines and oracles for the EgoHome hand-box and hand-action tasks.

Everything here builds predictions in the benchmark's own schema, so they can be scored with the
official scorer (egohome.evaluate). Nothing here looks at video pixels.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

SIDES = ("left", "right")
GRID = 1001  # boxes are on a 0-1000 grid


# ---------------------------------------------------------------------------
# Hand boxes
# ---------------------------------------------------------------------------
def gold_track(row: dict, side: str) -> list[tuple[int, list[float]]]:
    """Sorted (frame, box) pairs for one hand, using the scorer's frame rule (round(t * fps))."""
    fps = row["fps"]
    track = {}
    for b in row["hand_boxes"]:
        box = b.get(side)
        if box:
            track[round(float(b["t"]) * fps)] = box
    return sorted(track.items())


def oracle_subsample(row: dict, sample_fps: float, shift_sec: float = 0.0) -> list[dict]:
    """A perfect model that only looks every 1/sample_fps seconds.

    At each sample time it outputs the exact gold box for each hand that is visible at that frame,
    and nothing for a hand that isn't. ``shift_sec`` stamps every output that many seconds late
    (positive) or early (negative), to measure what a timing error costs.
    """
    fps = row["fps"]
    step = fps / sample_fps
    tracks = {s: dict(gold_track(row, s)) for s in SIDES}
    last = max((max(t) for t in tracks.values() if t), default=0)
    out = []
    k = 0
    while True:
        f = round(k * step)
        if f > last:
            break
        entry = {"t": f / fps + shift_sec, "left": None, "right": None}
        for s in SIDES:
            if f in tracks[s]:
                entry[s] = tracks[s][f]
        if entry["left"] or entry["right"]:
            out.append(entry)
        k += 1
    # A perfect model also reports the last visible frame of each hand, so its track isn't cut short.
    for s in SIDES:
        if tracks[s]:
            f = max(tracks[s])
            if not any(round((e["t"] - shift_sec) * fps) == f and e[s] for e in out):
                out.append({"t": f / fps + shift_sec, "left": None, "right": None, s: tracks[s][f]})
    out.sort(key=lambda e: e["t"])
    return out


def hit_grid(rows: list[dict], side: str) -> np.ndarray:
    """count[y, x] = number of gold frames whose box for ``side`` strictly contains the point (x, y).

    Uses a 2D difference array, so it is fast even for 400k boxes.
    """
    boxes = np.array([b for row in rows for _, b in gold_track(row, side)], dtype=float).reshape(-1, 4)
    diff = np.zeros((GRID + 1, GRID + 1), dtype=np.int64)
    if len(boxes):
        x1, y1, x2, y2 = (np.minimum(boxes[:, 0], boxes[:, 2]), np.minimum(boxes[:, 1], boxes[:, 3]),
                          np.maximum(boxes[:, 0], boxes[:, 2]), np.maximum(boxes[:, 1], boxes[:, 3]))
        # integer points strictly inside (x1, x2) x (y1, y2)
        xa = np.maximum(np.floor(x1).astype(int) + 1, 0)
        ya = np.maximum(np.floor(y1).astype(int) + 1, 0)
        xb = np.minimum(np.ceil(x2).astype(int) - 1, GRID - 1)
        yb = np.minimum(np.ceil(y2).astype(int) - 1, GRID - 1)
        ok = (xa <= xb) & (ya <= yb)
        xa, ya, xb, yb = xa[ok], ya[ok], xb[ok], yb[ok]
        np.add.at(diff, (ya, xa), 1)
        np.add.at(diff, (ya, xb + 1), -1)
        np.add.at(diff, (yb + 1, xa), -1)
        np.add.at(diff, (yb + 1, xb + 1), 1)
    return diff.cumsum(0).cumsum(1)[:GRID, :GRID]


def argmax_point(grid: np.ndarray) -> tuple[float, float]:
    y, x = np.unravel_index(int(np.argmax(grid)), grid.shape)
    return float(x), float(y)


def best_point(rows: list[dict], side: str) -> tuple[float, float]:
    """The single fixed point (x, y) that lands inside the most gold boxes for this hand in ``rows``."""
    return argmax_point(hit_grid(rows, side))


def median_point(rows: list[dict], side: str) -> tuple[float, float]:
    """Median gold box center for this hand in ``rows``."""
    cx, cy = [], []
    for row in rows:
        for _, (x1, y1, x2, y2) in gold_track(row, side):
            cx.append((x1 + x2) / 2)
            cy.append((y1 + y2) / 2)
    return float(np.median(cx)), float(np.median(cy))


def fixed_point_boxes(duration: float, points: dict[str, tuple[float, float]], sample_fps: float = 1.0) -> list[dict]:
    """A 'model' that never looks: both hands are always at the same fixed point, for the whole clip."""
    out = []
    n = int(np.floor(duration * sample_fps))
    times = [k / sample_fps for k in range(n + 1)]
    if duration - times[-1] > 1e-9:
        times.append(float(duration))  # also report the clip's last moment, like a model that saw the whole clip
    for t in times:
        entry = {"t": t}
        for s in SIDES:
            x, y = points[s]
            entry[s] = [x - 1, y - 1, x + 1, y + 1]
        out.append(entry)
    return out


# ---------------------------------------------------------------------------
# Hand actions
# ---------------------------------------------------------------------------
def verb_time(rows: list[dict]) -> Counter:
    """Total gold seconds per hand-action label, both hands pooled."""
    c: Counter = Counter()
    for row in rows:
        for s in SIDES:
            for seg in row["hand_actions"].get(s) or []:
                c[seg["label"]] += float(seg["end"]) - float(seg["start"])
    return c


def majority_verb(rows: list[dict]) -> str:
    return verb_time(rows).most_common(1)[0][0]


def constant_actions(duration: float, verb: str) -> dict:
    """Both hands do ``verb`` for the whole clip."""
    return {s: [{"start": 0.0, "end": float(duration), "label": verb}] for s in SIDES}


def presence_oracle_actions(row: dict, verb: str) -> dict:
    """Knows exactly when each hand is doing something (gold timing), but always guesses ``verb``."""
    return {s: [{"start": seg["start"], "end": seg["end"], "label": verb} for seg in row["hand_actions"].get(s) or []]
            for s in SIDES}


def gold_label_shuffle(row: dict, rng: np.random.Generator) -> dict:
    """Gold timing, with each segment's label drawn from the gold labels of the same clip (shuffled)."""
    out = {}
    labels = [seg["label"] for s in SIDES for seg in row["hand_actions"].get(s) or []]
    perm = list(rng.permutation(labels)) if labels else []
    i = 0
    for s in SIDES:
        segs = []
        for seg in row["hand_actions"].get(s) or []:
            segs.append({"start": seg["start"], "end": seg["end"], "label": perm[i]})
            i += 1
        out[s] = segs
    return out


# ---------------------------------------------------------------------------
# Leave-one-video-out
# ---------------------------------------------------------------------------
def by_video(rows: list[dict]) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["source_video_id"]].append(r)
    return dict(groups)


def leave_one_video_out(rows: list[dict], fit):
    """{source_video_id: fit(rows from every other video)}. Clips from one video never train their own guess."""
    groups = by_video(rows)
    return {vid: fit([r for r in rows if r["source_video_id"] != vid]) for vid in groups}
