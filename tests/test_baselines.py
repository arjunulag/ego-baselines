import numpy as np
from egohome.evaluate import evaluate
from egohome.metrics import centroid_hit_fraction

from egobase import baselines as B

HOLD = "hold_(support,_grip,_grasp)"
WASH = "wash"


def make_row(vid="v1", n=90, box=(100, 500, 300, 900), actions=None, clip="000"):
    boxes = [{"t": round(i / 30, 3), "left": list(box), "right": [600, 500, 800, 900]} for i in range(n)]
    return {
        "clip_id": f"{vid}_{clip}", "source_video_id": vid, "fps": 30, "duration_sec": n / 30,
        "hand_boxes": boxes, "subtasks": [],
        "hand_actions": actions or {"left": [{"start": 0.0, "end": n / 30, "label": HOLD}], "right": []},
        "hand_captions": {},
    }


def moving_row(n=120):
    # left hand moves right 2 units per frame; right hand absent for the second half
    boxes = []
    for i in range(n):
        boxes.append({"t": round(i / 30, 3), "left": [100 + 2 * i, 400, 200 + 2 * i, 600],
                      "right": [700, 400, 800, 600] if i < n // 2 else None})
    r = make_row(n=n)
    r["hand_boxes"] = boxes
    return r


def test_oracle_at_full_rate_is_perfect():
    r = moving_row()
    pred = B.oracle_subsample(r, 30)
    assert centroid_hit_fraction(r["hand_boxes"], pred, 30) == 1.0


def test_oracle_linear_motion_is_perfect_at_low_rate():
    # linear motion is recovered exactly by the scorer's interpolation
    r = moving_row()
    assert centroid_hit_fraction(r["hand_boxes"], B.oracle_subsample(r, 1), 30) == 1.0


def test_oracle_shift_costs_on_moving_hand():
    r = moving_row()
    late = B.oracle_subsample(r, 30, shift_sec=1.0)
    assert centroid_hit_fraction(r["hand_boxes"], late, 30) < 1.0


def test_fixed_point_inside_and_outside():
    r = make_row()
    inside = B.fixed_point_boxes(89 / 30, {"left": (200, 700), "right": (700, 700)})
    outside = B.fixed_point_boxes(r["duration_sec"], {"left": (900, 100), "right": (900, 100)})
    assert centroid_hit_fraction(r["hand_boxes"], inside, 30) == 1.0
    assert centroid_hit_fraction(r["hand_boxes"], outside, 30) == 0.0


def test_hit_grid_matches_brute_force():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(3):
        r = make_row(vid=f"v{k}", n=5)
        for b in r["hand_boxes"]:
            x1, y1 = rng.uniform(0, 900, 2)
            w, h = rng.uniform(5, 100, 2)
            b["left"] = [x1, y1, x1 + w, y1 + h]
        rows.append(r)
    grid = B.hit_grid(rows, "left")
    boxes = [b["left"] for r in rows for b in r["hand_boxes"]]
    for x, y in [(int(v[0] + 3), int(v[1] + 3)) for v in boxes] + [(0, 0), (500, 500), (999, 999)]:
        brute = sum(1 for (x1, y1, x2, y2) in boxes if x1 < x < x2 and y1 < y < y2)
        assert grid[y, x] == brute


def test_best_point_is_inside_the_common_box():
    rows = [make_row(vid=f"v{k}") for k in range(2)]
    x, y = B.best_point(rows, "left")
    assert 100 < x < 300 and 500 < y < 900


def test_leave_one_video_out_excludes_own_video():
    rows = [make_row(vid="a"), make_row(vid="a", clip="001"), make_row(vid="b")]
    fitted = B.leave_one_video_out(rows, lambda rs: sorted({r["source_video_id"] for r in rs}))
    assert fitted == {"a": ["b"], "b": ["a"]}


def test_constant_actions_scores_one_when_gold_is_that_verb_on_both_hands():
    acts = {"left": [{"start": 0.0, "end": 3.0, "label": HOLD}], "right": [{"start": 0.0, "end": 3.0, "label": HOLD}]}
    r = make_row(actions=acts)
    pred = {r["clip_id"]: {"clip_id": r["clip_id"], "hand_actions": B.constant_actions(3.0, HOLD)}}
    assert evaluate([r], pred)["hand_actions"]["score"] == 1.0


def test_constant_actions_pays_for_time_with_no_gold():
    # gold: left holds for 1 s of a 3 s clip, right has nothing -> pred time 6 s, agreeing time 1+1
    acts = {"left": [{"start": 0.0, "end": 1.0, "label": HOLD}], "right": []}
    r = make_row(actions=acts)
    pred = {r["clip_id"]: {"clip_id": r["clip_id"], "hand_actions": B.constant_actions(3.0, HOLD)}}
    score = evaluate([r], pred)["hand_actions"]["score"]
    assert abs(score - 2.0 / 7.0) < 1e-9


def test_presence_oracle_wrong_verb_scores_zero():
    acts = {"left": [{"start": 0.0, "end": 1.0, "label": WASH}], "right": []}
    r = make_row(actions=acts)
    pred = {r["clip_id"]: {"clip_id": r["clip_id"], "hand_actions": B.presence_oracle_actions(r, HOLD)}}
    assert evaluate([r], pred)["hand_actions"]["score"] == 0.0


def test_majority_verb_uses_time_not_count():
    acts = {"left": [{"start": 0, "end": 0.1, "label": WASH}, {"start": 0.1, "end": 0.2, "label": WASH},
                     {"start": 0.2, "end": 3.0, "label": HOLD}], "right": []}
    assert B.majority_verb([make_row(actions=acts)]) == HOLD


def test_fixed_point_past_last_gold_frame_counts_as_extra():
    # predicting at t=3.0 (frame 90) when gold ends at frame 89 adds one "extra" box per hand
    r = make_row()
    pred = B.fixed_point_boxes(3.0, {"left": (200, 700), "right": (700, 700)})
    assert abs(centroid_hit_fraction(r["hand_boxes"], pred, 30) - 180 / 182) < 1e-9
