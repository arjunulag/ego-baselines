"""Build the static report (site/index.html) from results/summary.json.

    python scripts/report.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results" / "summary.json").read_text())
R = {t: {r["name"]: r for r in rows} for t, rows in S["results"].items()}
F = S["facts"]


def score(task, name):
    return R[task][name]["score"]


def fmt(x):
    return f"{x:.3f}"


def ci(r):
    return f"{r['ci95'][0]:.3f} to {r['ci95'][1]:.3f}"


def results_table(task, kinds):
    rows = [r for r in S["results"][task] if r["kind"] in kinds]
    body = "".join(
        f"<tr><td>{html.escape(r['name'])}</td><td class=num>{fmt(r['score'])}</td>"
        f"<td class=num>{ci(r)}</td><td class=note>{html.escape(r['note'])}</td></tr>" for r in rows)
    return ("<table><thead><tr><th>Prediction</th><th class=num>Score</th><th class=num>95% interval</th>"
            f"<th>How it was made</th></tr></thead><tbody>{body}</tbody></table>")


def ceiling_chart():
    pts = [(fps, score("hand_boxes", f"Perfect boxes, sampled at {fps} fps")) for fps in
           ("0.25", "0.5", "1", "2", "4", "8", "30")]
    W, H, L, Rm, T, B = 640, 300, 56, 24, 20, 44
    pw, ph = W - L - Rm, H - T - B
    lo = 0.5

    def x(i):
        return L + pw * i / (len(pts) - 1)

    def y(v):
        return T + ph * (1 - (v - lo) / (1 - lo))

    grid = "".join(
        f"<line class=grid x1={L} x2={W - Rm} y1={y(v):.1f} y2={y(v):.1f} />"
        f"<text class=axis x={L - 8} y={y(v) + 4:.1f} text-anchor=end>{v:.1f}</text>" for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
    xt = "".join(f"<text class=axis x={x(i):.1f} y={H - B + 20} text-anchor=middle>{f}</text>" for i, (f, _) in enumerate(pts))
    path = " ".join(f"{'M' if i == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for i, (_, v) in enumerate(pts))
    dots = "".join(
        f"<g class=pt data-tip='Looks {f} times a second: {v:.3f}'>"
        f"<circle class=hit cx={x(i):.1f} cy={y(v):.1f} r=14 /><circle class=dot cx={x(i):.1f} cy={y(v):.1f} r=5 /></g>"
        for i, (f, v) in enumerate(pts))
    labels = "".join(
        f"<text class=lbl x={x(i):.1f} y={y(v) - 12:.1f} text-anchor=middle>{v:.3f}</text>"
        for i, (f, v) in enumerate(pts) if f in ("0.25", "1", "4"))
    return (f"<svg viewBox='0 0 {W} {H}' role=img aria-label='Best possible hand-box score by sampling rate'>"
            f"{grid}<line class=base x1={L} x2={W - Rm} y1={T + ph} y2={T + ph} />{xt}"
            f"<text class=axis x={L + pw / 2} y={H - 6} text-anchor=middle>frames looked at per second (fps)</text>"
            f"<path class=line d='{path}' />{dots}{labels}</svg>")


hb, ha = "hand_boxes", "hand_actions"
c1 = score(hb, "Perfect boxes, sampled at 1 fps")
c4 = score(hb, "Perfect boxes, sampled at 4 fps")
late = score(hb, "Perfect boxes at 4 fps, stamped +0.25 s")
blind = score(hb, "Blind: one fixed point per hand (median center, other videos)")
blind_act = score(ha, "Blind: both hands 'hold' for the whole clip (verb from other videos)")

page = f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>How much of a hand-tracking score is the model?</title>
<style>
:root {{ --bg:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e6e6e6; --s1:#257de0; --card:#f6f6f6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#383838; --s1:#338ced; --card:#232323; }} }}
body {{ background:var(--bg); color:var(--ink); font:16px/1.55 system-ui, -apple-system, Segoe UI, sans-serif; margin:0; }}
main {{ max-width:860px; margin:0 auto; padding:32px 20px 64px; }}
h1 {{ font-size:28px; line-height:1.2; margin:0 0 8px; }} h2 {{ font-size:20px; margin:40px 0 8px; }}
.sub {{ color:var(--ink2); margin:0 0 24px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:24px 0; }}
.tile {{ background:var(--card); border-radius:8px; padding:14px 16px; }}
.tile b {{ display:block; font-size:30px; font-variant-numeric:tabular-nums; }} .tile span {{ color:var(--ink2); font-size:14px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; margin:12px 0; }} table.narrow {{ width:auto; min-width:360px; }}
th, td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--grid); vertical-align:top; }}
th {{ color:var(--ink2); font-weight:600; }} .num {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
.note {{ color:var(--ink2); }}
svg {{ width:100%; height:auto; overflow:visible; }} .grid {{ stroke:var(--grid); stroke-width:1; }} .base {{ stroke:var(--ink2); stroke-width:1; }}
.axis {{ fill:var(--ink2); font-size:12px; }} .lbl {{ fill:var(--ink); font-size:12px; font-weight:600; }}
.line {{ fill:none; stroke:var(--s1); stroke-width:2; }} .dot {{ fill:var(--s1); stroke:var(--bg); stroke-width:2; }}
.hit {{ fill:transparent; cursor:pointer; }}
#tip {{ position:fixed; pointer-events:none; background:var(--ink); color:var(--bg); font-size:13px; padding:4px 8px; border-radius:4px; display:none; }}
code {{ font-size:14px; }} footer {{ color:var(--ink2); font-size:13px; margin-top:48px; }}
</style></head><body><main>
<h1>How much of a hand-tracking score is the model?</h1>
<p class=sub>Floors, ceilings and a timing check for the EgoHome benchmark's hand-box and hand-action tasks.
Every prediction below is built from the annotations alone (no video, no model) and scored with the benchmark's own scorer.</p>

<div class=tiles>
<div class=tile><b>{fmt(c1)}</b><span>best possible hand-box score for a model that looks once per second</span></div>
<div class=tile><b>{fmt(late)}</b><span>perfect boxes at 4 fps, but stamped 0.25 s late</span></div>
<div class=tile><b>{fmt(blind)}</b><span>a fixed dot that never looks at the video</span></div>
</div>

<h2>1. The ceiling depends on how often you look</h2>
<p>The hand-box score asks: for each annotated frame (30 per second), does the center of the predicted box land inside the true hand box?
A model that samples fewer frames gets its boxes joined by straight lines in between. So even perfect boxes lose points when hands move between samples.
I gave the scorer the <i>true</i> boxes, sampled at different rates.</p>
{ceiling_chart()}
<p>At 1 fps the best possible score is {fmt(c1)}. At 4 fps it is {fmt(c4)}. Hands in household chores move fast enough that one look per second misses
about one frame in nine, even with perfect boxes.</p>
{results_table(hb, ("oracle",))}

<h2>2. Being a quarter-second late costs more than looking 4x less often</h2>
<p>Next I kept the boxes perfect and sampled at 4 fps, but moved every timestamp. A 0.25 s timing error scores {fmt(late)},
which is <b>lower than perfect boxes at 1 fps ({fmt(c1)})</b>. On this metric, when a model says something happened matters as much as where.</p>
{results_table(hb, ("timing",))}

<h2>3. The floor: guessing without looking</h2>
<p>The simplest possible "model" puts each hand at one fixed spot for the whole clip. I chose the spot from the other 45 source videos
(leave-one-video-out), so no clip helps pick its own guess. Box size doesn't matter, because the metric only checks the center.</p>
{results_table(hb, ("blind",))}
<p>For hand actions, the blind guess is "both hands are holding something, the whole time", because "hold" is the most common verb
({F['top_verbs_share_of_time'][0][1] * 100:.0f}% of annotated time). It scores {fmt(blind_act)}. Even knowing exactly when each hand is busy only lifts a constant guess a little,
so this task can't be gamed with timing alone.</p>
{results_table(ha, ("blind", "oracle"))}

<h2>4. Using these numbers</h2>
<p>The dataset card lists published scores for several systems at 1, 4 and 8 fps. The fair comparison for each one is the ceiling at its own sampling rate
(section 1), not 1.0, and the floor (section 3), not 0. A 1 fps system can't score above about {fmt(c1)} on hand boxes, however good its boxes are.</p>

<h2>Method</h2>
<ul>
<li>Data: {F['clips']} clips from {F['source_videos']} source videos ({F['hours']:.2f} hours), {F['hand_box_frames']:,} hand-box frames. Annotations only; no video was downloaded.</li>
<li>Scoring: the benchmark's own <code>egohome.evaluate</code>, mean of per-clip scores. Hand actions are scored on Ego4D verb classes, so no LLM judge is needed.</li>
<li>95% intervals: bootstrap over source videos ({F['bootstrap']['resamples']} resamples), because clips from the same video aren't independent.</li>
<li>Not covered: subtasks and hand captions. Those need an LLM judge and an API key.</li>
</ul>
<footer>Data: EgoHome-2h, CC BY-NC 4.0. All numbers were computed by the code in this repository.</footer>
</main><div id=tip></div>
<script>
const tip=document.getElementById('tip');
document.querySelectorAll('.pt').forEach(g=>{{
  g.addEventListener('mousemove',e=>{{tip.textContent=g.dataset.tip;tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY-28)+'px';}});
  g.addEventListener('mouseleave',()=>tip.style.display='none');
}});
</script></body></html>
"""
out = ROOT / "site"
out.mkdir(exist_ok=True)
(out / "index.html").write_text(page, encoding="utf-8")
print("wrote", out / "index.html")
