"""How far do hands move in about a quarter-second? Writes results/motion.json.

    python scripts/motion_check.py

For every gold hand box, compare it with the same hand's box 8 frames (0.267 s) later.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from egobase import baselines as B  # noqa: E402

LAG = 8
rows = [json.loads(line) for line in (ROOT / "data" / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
moves, left_box = [], []
for r in rows:
    for s in B.SIDES:
        track = dict(B.gold_track(r, s))
        for f, (x1, y1, x2, y2) in track.items():
            later = track.get(f + LAG)
            if later is None or x2 <= x1:
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            lx1, ly1, lx2, ly2 = later
            moves.append(abs((lx1 + lx2) / 2 - cx) / (x2 - x1))
            left_box.append(not (lx1 < cx < lx2 and ly1 < cy < ly2))
moves = np.array(moves)
out = {
    "lag_frames": LAG, "lag_sec": LAG / 30, "pairs": int(len(moves)),
    "median_horizontal_move_in_box_widths": float(np.median(moves)),
    "share_moving_more_than_one_box_width": float(np.mean(moves > 1)),
    "share_where_old_center_is_outside_new_box": float(np.mean(left_box)),
}
(ROOT / "results" / "motion.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
