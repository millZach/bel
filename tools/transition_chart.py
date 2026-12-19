"""Build a self-contained view of the continuous transition test or the hard-stop test.

Usage, from the repository root after tests/medley_test.py has written the groups:
    python3 -B tools/transition_chart.py            writes evaluation/transition-48.html
    python3 -B tools/transition_chart.py stop       writes evaluation/stop-48.html
It reads recorded poses and scores and runs no physics. The stick figures use recorded joint positions. Hands, heels and toes
are placed with fixed offsets along the recorded forearm and boot orientations.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MASS = np.array([12, 32] + [9, 5.1, 3.8, 3.6, 3.1]*2)
FOOT = ("48 fresh starts per row, seed 927431, simulated at 120 Hz with 30 decisions per second. A pass needs walking before and after, "
        "a sprint above 3.85 m/s with real flight, a stop with under 15 cm of drift and both boots down, at least two new steps, no fall, "
        "no contact by any part other than the boots, and less than 61 cm of sideways drift. Averages in the table include trials that fell. "
        "Speed is the center of mass, averaged over one sixth of a second. This is a simulation and makes no claim about hardware.")
SETS = {
    "transition": dict(
        out="transition-48.html", first="transition-48-brake", second="transition-48-parent",
        groups=[("transition-48-brake", "New braking runner", "passed every start"),
                ("transition-48-parent", "Earlier runner (control)", "every trial fell at the end of the slowdown"),
                ("transition-48-brake-112", "New runner, harder braking", "1 fell just after slowing down")],
        text=dict(title="Walk, sprint, stop, walk again",
                  lead="Bel does the whole sequence in one unbroken trial with no reset. A walking network and a running network share "
                       "the work. Run 27 retrained the running network to follow a falling speed request.",
                  names=["New braking runner", "Earlier runner (control)"], short=["New braking runner", "Earlier runner"],
                  nets=["walking", "running"], bars=["Running network in control"],
                  fall="Earlier runner falls at", foot=FOOT)),
    "stop": dict(
        out="stop-48.html", first="stop-48-braker", second="stop-48-alone",
        groups=[("stop-48-braker", "With the braking network", None),
                ("stop-48-alone", "This morning's runner, same request", None),
                ("stop-48-alone-body", "This morning's runner, hand-off by body speed", None),
                ("stop-48-braker-hard", "Braking network, harder request", None),
                ("stop-48-gentle", "This morning's gentle slowdown", None)],
        text=dict(title="Stopping hard from a sprint",
                  lead="The speed request now drops almost at once. The sprint network runs until the request falls, a new braking "
                       "network takes the body from there, and the walking network takes over once the body itself has slowed.",
                  names=["With the braking network", "This morning's runner (control)"], short=["Braking network", "This morning's runner"],
                  nets=["walking", "sprint", "braking"], bars=["Sprint network in control", "Braking network in control"],
                  fall="Control falls at",
                  foot=FOOT + " Time and distance to slow are measured from the start of the falling request until the body's "
                       "quarter-second average speed is at 1 m/s, in trials that stayed up.")),
}
PHASES = ["Walk", "Speed up", "Sprint", "Brake", "Walk", "Stop", "Walk"]
STILLS = [1.2, 4.0, 7.0, 10.0, 12.3, 14.2, 17.0, 20.6]


def rotate(q, v):
    w, u = q[..., :1], q[..., 1:4]
    t = 2*np.cross(u, v)
    return v + w*t + np.cross(u, t)


def skeleton(z):
    """Stick-figure points: pelvis, spine joint, shoulders, head, then hip, knee, ankle, heel, toe, shoulder, elbow and hand per side."""
    pos, quat = z[:, :, :3], z[:, :, 3:7]
    mid = pos[:, [5, 10]].mean(1)
    spine = mid - pos[:, 1]
    points = [pos[:, 0], pos[:, 1], mid, mid + .20*spine/np.linalg.norm(spine, axis=1, keepdims=True)]
    for thigh in (2, 7):                                     # right, then left
        shin, boot, upper, fore = thigh+1, thigh+2, thigh+3, thigh+4
        points += [pos[:, thigh], pos[:, shin], pos[:, boot],
                   pos[:, boot] + rotate(quat[:, boot], np.array([0, .07, -.19])),
                   pos[:, boot] + rotate(quat[:, boot], np.array([0, -.20, -.19])),
                   pos[:, upper], pos[:, fore],
                   pos[:, fore] + rotate(quat[:, fore], np.array([0, 0, -.27]))]
    return np.stack(points, 1)


def trial(folder):
    f = np.load(ROOT/"evaluation"/folder/"first.npz")
    z = f["state"].astype("f8")
    com = np.einsum("k,tkj->tj", MASS, z[:, :, 19:22])/MASS.sum()
    speed = -np.gradient(com[:, 1])*30.
    speed = np.convolve(np.pad(speed, 2, mode="edge"), np.ones(5)/5., "valid")   # 1/6 s average
    pos, p = z[:, :, :3], skeleton(z)
    figure = np.stack([-(p[:, :, 1] - pos[:, :1, 1]), p[:, :, 2]], 2)            # metres ahead of the pelvis, metres up
    fallen = z[:, [0, 1, 2, 3, 5, 6, 7, 8, 10, 11], 13].max(1) > 0
    runner = (f["blend"] > .5).astype(int)
    if "gear" in f.files:
        runner = runner*(1 + f["gear"].astype(int))                             # 2 while the braking network has the running side
    return dict(request=np.round(f["pace"], 3).tolist(), speed=np.round(speed, 3).tolist(),
                runner=runner.tolist(), travel=np.round(-pos[:, 0, 1], 3).tolist(),
                figure=np.round(figure*1000).astype(int).reshape(len(z), -1).tolist(),
                fall=float(np.flatnonzero(fallen)[0]/30.) if fallen.any() else None,
                onsets=[float(x) for x in f["demands"]])


def summary(folder, label, note):
    r = json.loads((ROOT/"evaluation"/folder/"results.json").read_text())
    with (ROOT/"evaluation"/folder/"scores.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    a = r["averages_and_counts"]
    assert r["n"] == len(rows) == 48 and r["seed"] == 927431 and r["geometry"] == "landing"
    return dict(label=label, note=note, brake=r["brake"], n=r["n"], passed=a["passed"], upright=a["upright"], run=a["run_mps"],
                flight=a["flight"], pause=a["pause_m"], boots=a["boots"], steps=a["restarted_steps"],
                side=max(float(x["peak_side_m"]) for x in rows), slow_s=a.get("slow_s"), slow_m=a.get("slow_m"))


def main(name="transition"):
    chosen = SETS[name]
    trials = dict(brake=trial(chosen["first"]), parent=trial(chosen["second"]))       # the page's first and second series
    ix = trials["brake"]["onsets"]
    assert ix == trials["parent"]["onsets"] and trials["brake"]["request"] == trials["parent"]["request"]
    last = ix[9] - 1/30.
    data = dict(trials=trials, groups=[summary(*g) for g in chosen["groups"]], phases=PHASES, text=chosen["text"],
                bounds=[ix[0], ix[1], ix[2], ix[3], ix[4], ix[5], ix[8], ix[9]],
                stills=STILLS if name == "transition" else [1.2, 4.0, 7.0, ix[3]+.4, ix[3]+.9, ix[3]+1.5, ix[6]+1.2, min(last, ix[8]+1.6)])
    out = ROOT/"evaluation"/chosen["out"]
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf8", newline="\n")
    print(out, out.stat().st_size, "bytes")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bel</title>
<style>
.viz-root{color-scheme:light;--surface:#ffffff;--surface-2:#f5f5f5;--text:#191919;--text-2:#666666;--grid:#e4e4e4;--s1:#257de0;--s2:#f47230;--good:#0aac23;--critical:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface:#191919;--surface-2:#222222;--text:#efefef;--text-2:#9c9c9c;--grid:#333333;--s1:#338ced;--s2:#e76624}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface:#191919;--surface-2:#222222;--text:#efefef;--text-2:#9c9c9c;--grid:#333333;--s1:#338ced;--s2:#e76624}
*{box-sizing:border-box}
body.viz-root{margin:0;background:var(--surface);color:var(--text);font:14px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:920px;margin:auto;padding:24px 28px 32px}
h1{font-size:24px;line-height:1.25;font-weight:600;margin:0 0 6px}
h2{font-size:15px;font-weight:600;margin:28px 0 2px}
p{margin:0;color:var(--text-2);max-width:74ch}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0 4px}
.tile{background:var(--surface-2);border-radius:8px;padding:12px 14px}
.tile .label{color:var(--text-2);font-size:13px}
.tile .value{font-size:28px;font-weight:600;line-height:1.2;font-variant-numeric:tabular-nums}
.tile .note{font-size:13px;color:var(--text-2)}
.icon{display:inline-block;width:16px;font-weight:700}
.icon.good{color:var(--good)}.icon.critical{color:var(--critical)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:10px 0 4px;font-size:13px;color:var(--text-2)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.key{display:inline-block;width:18px;height:0;border-top:2px solid var(--c)}
.key.dash{border-top:2px dashed var(--text-2)}
.key.bar{height:4px;border:0;background:var(--c,var(--text-2));border-radius:2px}
.plot{position:relative}
.plot svg{display:block;width:100%;height:auto;font:12px "Segoe UI",system-ui,sans-serif;outline-offset:2px;touch-action:pan-y}
.tip{position:absolute;top:44px;pointer-events:none;background:var(--surface);border:1px solid var(--grid);border-radius:6px;padding:8px 10px;font-size:12px;min-width:176px;display:none;box-shadow:0 2px 10px rgba(0,0,0,.18)}
.tip .when{color:var(--text-2);margin-bottom:4px}
.tip .row{display:flex;align-items:center;gap:6px;white-space:nowrap}
.tip .row b{font-weight:600;font-variant-numeric:tabular-nums;min-width:58px}
.tip .row i{font-style:normal;color:var(--text-2)}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px;margin:10px 0 8px}
button{font:inherit;color:var(--text);background:var(--surface-2);border:1px solid var(--grid);border-radius:6px;padding:5px 12px;cursor:pointer}
button[aria-pressed="true"]{border-color:var(--text);font-weight:600}
#play{min-width:74px}
input[type=range]{flex:1;min-width:180px;accent-color:var(--text-2)}
.readout{font-size:13px;color:var(--text-2);font-variant-numeric:tabular-nums;min-height:20px}
.readout b{color:var(--text);font-weight:600}
canvas{display:block;width:100%}
#stage{height:250px;background:var(--surface-2);border-radius:8px}
.strip{display:grid;grid-template-columns:repeat(8,1fr);gap:6px;margin-top:10px}
.strip canvas{height:140px}
.strip div{font-size:12px;color:var(--text-2);text-align:center;line-height:1.3}
.strip b{display:block;color:var(--text);font-weight:600}
details{margin-top:22px}
.scroll{overflow-x:auto}
summary{cursor:pointer;color:var(--text-2)}
table{border-collapse:collapse;margin-top:10px;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 10px;border-bottom:1px solid var(--grid)}
th{font-weight:600;color:var(--text-2)}
th:first-child,td:first-child{text-align:left}
.foot{margin-top:18px;font-size:12px}
@media (max-width:640px){main{padding:18px 16px 28px}.tiles{grid-template-columns:1fr}.strip{grid-template-columns:repeat(4,1fr)}}
</style></head>
<body class="viz-root"><main>
<h1 id="title"></h1>
<p id="lead"></p>
<div class="tiles" id="tiles"></div>

<h2>Speed through the first of the 48 trials</h2>
<p>Both begin from the same starting state and receive the same requests.</p>
<div class="legend" id="legend">
 <span><i class="key" style="--c:var(--s1)"></i><b id="name-a" style="font-weight:400"></b></span>
 <span><i class="key" style="--c:var(--s2)"></i><b id="name-b" style="font-weight:400"></b></span>
 <span><i class="key dash"></i>Requested speed</span>
</div>
<div class="plot" id="plot"><div class="tip" id="tip"></div></div>

<h2>Watch the trial</h2>
<p>A side view drawn from the recorded joint positions. Move over the chart or drag the slider to scrub.</p>
<div class="controls">
 <button id="play" type="button">Play</button>
 <input id="scrub" type="range" min="0" value="0" step="1" aria-label="Time in the trial">
 <button id="pick-brake" type="button" aria-pressed="true"></button>
 <button id="pick-parent" type="button" aria-pressed="false"></button>
</div>
<div class="readout" id="readout"></div>
<canvas id="stage"></canvas>
<div class="strip" id="strip"></div>

<details><summary>Show the numbers</summary>
<div class="scroll"><table id="results"></table></div>
<div class="scroll"><table id="series"></table></div>
</details>
<p class="foot" id="foot"></p>
</main>
<script>
const D = __DATA__;
const FPS = 30, T = D.trials.brake.speed.length, NS = 'http://www.w3.org/2000/svg';
const css = n => getComputedStyle(document.body).getPropertyValue(n).trim();
const $ = id => document.getElementById(id);
const add = (parent, tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; parent.appendChild(e); return e; };
const phaseAt = t => { for (let i = D.bounds.length-2; i >= 0; i--) if (t >= D.bounds[i]) return D.phases[i]; return D.phases[0]; };
const num = (v, d) => { const s = v.toFixed(d); return /^-0(\.0+)?$/.test(s) ? s.slice(1) : s; };   // never print -0.0
let which = 'brake', frame = 0, playing = false, clock = 0, carry = 0, tipOn = false;
const X = D.text;
document.title = 'Bel \u00b7 ' + X.title; $('title').textContent = X.title; $('lead').textContent = X.lead; $('foot').textContent = X.foot;
const INK = ['', 'var(--text-2)', 'var(--text)'];            // the control bar: grey for the running network, full ink for the braking network
X.bars.forEach((name, i) => { const s = add($('legend'), 'span'), k = add(s, 'i', null, 'key bar'); k.style.setProperty('--c', INK[i+1]); s.appendChild(document.createTextNode(name)); });
$('name-a').textContent = X.names[0]; $('name-b').textContent = X.names[1]; $('pick-brake').textContent = X.short[0]; $('pick-parent').textContent = X.short[1];

// Result tiles
const slowed = g => g.slow_s == null ? '' : 'slows to 1 m/s in ' + g.slow_s.toFixed(1) + ' s over ' + g.slow_m.toFixed(1) + ' m';
const notes = g => { const kind = g.passed === g.n ? ['good', '\u2713'] : g.passed === 0 ? ['critical', '\u2715'] : ['', ''];
  return [...kind, g.note || [g.passed === g.n ? 'passed every start' : g.passed === 0 ? 'no start passed' : (g.n-g.passed) + ' of ' + g.n + ' missed', slowed(g)].filter(Boolean).join(' \u00b7 ')]; };
for (const g of D.groups) {
  const t = add($('tiles'), 'div', null, 'tile'), [kind, icon, note] = notes(g);
  add(t, 'div', g.label + ' \u00b7 ' + g.brake.toFixed(2) + ' m/s\u00b2', 'label');
  add(t, 'div', g.passed + ' / ' + g.n, 'value');
  const n = add(t, 'div', null, 'note');
  if (icon) add(n, 'span', icon, 'icon ' + kind);
  n.appendChild(document.createTextNode(note));
}

// Speed chart. Drawn at the plot's real pixel size, so the text stays legible on a phone.
const X1 = (T-1)/FPS, Y0 = -.3, Y1 = 5.6, TOP = 46, B = 34, tr0 = D.trials.brake;
let W = 860, H = 340, L = 40, R = 14, cursor, dots;
const sx = t => L + t/X1*(W-L-R), sy = v => TOP + (Y1-v)/(Y1-Y0)*(H-TOP-B);
const el = (tag, attrs, parent, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; (parent || svg).appendChild(e); return e; };
const svg = document.createElementNS(NS, 'svg');
svg.setAttribute('tabindex', '0'); svg.setAttribute('role', 'img');
svg.setAttribute('aria-label', 'Requested and measured speed over the trial for two systems: ' + X.names[0] + ', and ' + X.names[1] + '. Arrow keys move the cursor.');
$('plot').insertBefore(svg, $('tip'));
function chart() {
  W = Math.max(280, Math.round($('plot').clientWidth)); const narrow = W < 560;
  H = Math.round(Math.max(230, Math.min(340, W*.48))); L = narrow ? 30 : 40; R = narrow ? 10 : 14;
  svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.fontSize = narrow ? '11px' : '12px';
  for (let i = 0, edge = -1e9; i < D.phases.length; i++) {
    const a = sx(D.bounds[i]), b = sx(D.bounds[i+1]);
    if (i % 2) el('rect', {x: a, y: TOP, width: b-a, height: H-TOP-B, fill: 'var(--surface-2)'});
    const label = el('text', {x: (a+b)/2, y: 16, 'text-anchor': 'middle', fill: 'var(--text-2)'}, null, D.phases[i]), half = label.getComputedTextLength()/2;
    if ((a+b)/2-half < edge+3) label.remove(); else edge = (a+b)/2+half;      // a name that would touch its neighbour is left out
  }
  for (let i = 0, start = 0, kind = 0; i <= T; i++) {              // which network is in control, with a 2 px gap where it changes
    const on = i < T ? tr0.runner[i] : 0;
    if (on === kind) continue;
    if (kind) el('rect', {x: sx(start/FPS)+1, y: 26, width: Math.max(2, sx(i/FPS)-sx(start/FPS)-2), height: 4, rx: 2, fill: INK[kind]});
    start = i; kind = on;
  }
  for (let v = 0; v <= 5; v++) {
    el('line', {x1: L, x2: W-R, y1: sy(v), y2: sy(v), stroke: 'var(--grid)', 'stroke-width': 1});
    el('text', {x: L-8, y: sy(v)+4, 'text-anchor': 'end', fill: 'var(--text-2)'}, null, String(v));
  }
  el('text', narrow ? {x: 0, y: TOP-8, fill: 'var(--text-2)'} : {x: L-8, y: TOP-8, 'text-anchor': 'end', fill: 'var(--text-2)'}, null, 'm/s');
  for (let t = 0, every = sx(2)-sx(0) < 30 ? 4 : 2; t <= X1; t += every) el('text', {x: sx(t), y: H-B+18, 'text-anchor': 'middle', fill: 'var(--text-2)'}, null, String(t));
  el('text', {x: W-R, y: H-2, 'text-anchor': 'end', fill: 'var(--text-2)'}, null, 'seconds');
  const path = a => a.map((v, i) => (i ? 'L' : 'M') + sx(i/FPS).toFixed(1) + ' ' + sy(v).toFixed(1)).join('');
  el('path', {d: path(tr0.request), fill: 'none', stroke: 'var(--text-2)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4'});
  el('path', {d: path(D.trials.parent.speed), fill: 'none', stroke: 'var(--s2)', 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round'});
  el('path', {d: path(tr0.speed), fill: 'none', stroke: 'var(--s1)', 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round'});
  el('text', {x: (sx(D.bounds[2])+sx(D.bounds[3]))/2, y: sy(tr0.request[Math.round(D.bounds[2]*FPS)+5])-8, 'text-anchor': 'middle', fill: 'var(--text-2)'}, null,
     'requested ' + tr0.request[Math.round(D.bounds[2]*FPS)+5].toFixed(2) + ' m/s');
  const fall = D.trials.parent.fall;
  if (fall != null) {
    const i = Math.round(fall*FPS), x = sx(fall), y = sy(D.trials.parent.speed[i]);
    el('circle', {cx: x, cy: y, r: 5, fill: 'var(--s2)', stroke: 'var(--surface)', 'stroke-width': 2});
    const note = el('text', {x: x+10, y: y-8, fill: 'var(--text)'}, null, X.fall + ' ' + fall.toFixed(1) + ' s');
    if (x+10+note.getComputedTextLength() > W-R) note.textContent = 'Falls at ' + fall.toFixed(1) + ' s';      // the short form on a narrow plot
    note.setAttribute('x', Math.min(x+10, W-R-note.getComputedTextLength()));
  }
  cursor = el('line', {y1: TOP, y2: H-B, stroke: 'var(--text-2)', 'stroke-width': 1});
  dots = ['parent', 'brake'].map(k => el('circle', {r: 4.5, fill: k === 'brake' ? 'var(--s1)' : 'var(--s2)', stroke: 'var(--surface)', 'stroke-width': 2}));
}

function tip(show) {
  const box = $('tip');
  if (!show) { box.style.display = 'none'; return; }
  const t = frame/FPS;
  box.replaceChildren();
  add(box, 'div', t.toFixed(1) + ' s \u00b7 ' + phaseAt(t), 'when');
  for (const [name, value, color, dash] of [['Requested', tr0.request[frame], 'var(--text-2)', true], [X.short[0], tr0.speed[frame], 'var(--s1)'], [X.short[1], D.trials.parent.speed[frame], 'var(--s2)']]) {
    const row = add(box, 'div', null, 'row'), key = add(row, 'span', null, dash ? 'key dash' : 'key');
    key.style.setProperty('--c', color);
    add(row, 'b', num(value, 2) + ' m/s'); add(row, 'i', name);
  }
  box.style.display = 'block';
  const width = svg.getBoundingClientRect().width, x = sx(t)*width/W, w = box.offsetWidth;
  box.style.left = Math.max(0, Math.min(width-w, x + 14 + w > width ? x - 14 - w : x + 14)) + 'px';      // beside the cursor, kept inside the plot
}

// Stick figure. Point order: pelvis, spine joint, shoulders, head, then hip, knee, ankle, heel, toe, shoulder, elbow, hand for the right and left side.
function figure(ctx, f, ox, gy, s, width) {
  const P = i => [ox + f[2*i]/1000*s, gy - f[2*i+1]/1000*s];
  const line = (ids, color) => { ctx.strokeStyle = color; ctx.beginPath(); ids.forEach((i, k) => { const [x, y] = P(i); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); };
  const side = (o, color) => { line([o+5, o+6, o+7], color); line([o, o+1, o+2], color); line([o+2, o+3, o+4, o+2], color); };
  ctx.lineWidth = width; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  const ink = css('--text'), far = css('--text-2');
  side(12, far);
  line([0, 1, 2], ink);
  const [hx, hy] = P(3); ctx.fillStyle = ink; ctx.beginPath(); ctx.arc(hx, hy, .105*s, 0, 7); ctx.fill();
  side(4, ink);
}
function fit(c) {
  const r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  if (c.width !== Math.round(r.width*d) || c.height !== Math.round(r.height*d)) { c.width = Math.round(r.width*d); c.height = Math.round(r.height*d); }
  const ctx = c.getContext('2d'); ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
  return [ctx, r.width, r.height];
}
function stage() {
  const [ctx, w, h] = fit($('stage')), tr = D.trials[which], s = 92, gy = h-34, ox = w*.42, travel = tr.travel[frame];
  ctx.strokeStyle = css('--text-2'); ctx.fillStyle = css('--text-2'); ctx.lineWidth = 1;
  ctx.font = '12px "Segoe UI",system-ui,sans-serif'; ctx.textAlign = 'center';
  ctx.beginPath(); ctx.moveTo(0, gy+.5); ctx.lineTo(w, gy+.5); ctx.stroke();
  for (let m = Math.floor(travel-ox/s); m <= Math.ceil(travel+(w-ox)/s); m++) {
    const x = Math.round(ox+(m-travel)*s)+.5;
    ctx.beginPath(); ctx.moveTo(x, gy); ctx.lineTo(x, gy+(m % 5 ? 4 : 9)); ctx.stroke();
    if (m % 5 === 0 && x > 18 && x < w-18) ctx.fillText(m + ' m', x, gy+24);
  }
  figure(ctx, tr.figure[frame], ox, gy, s, 5);
}
function stills() {
  const strip = $('strip'); strip.replaceChildren();
  for (const t of D.stills) {
    const cell = add(strip, 'div'), c = add(cell, 'canvas'), i = Math.round(t*FPS);
    add(cell, 'b', t.toFixed(1) + ' s');
    cell.appendChild(document.createTextNode(phaseAt(t) + ' \u00b7 ' + num(tr0.speed[i], 1) + ' m/s'));
    const [ctx, w, h] = fit(c);
    ctx.strokeStyle = css('--text-2'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(4, h-8.5); ctx.lineTo(w-4, h-8.5); ctx.stroke();
    figure(ctx, tr0.figure[i], w*.46, h-9, 62, 3.5);
  }
}

function show(f, hover) {
  if (hover !== undefined) tipOn = hover;
  frame = Math.max(0, Math.min(T-1, Math.round(f)));
  const t = frame/FPS, tr = D.trials[which], x = sx(t);
  $('scrub').value = frame;
  cursor.setAttribute('x1', x); cursor.setAttribute('x2', x);
  dots[0].setAttribute('cx', x); dots[0].setAttribute('cy', sy(D.trials.parent.speed[frame]));
  dots[1].setAttribute('cx', x); dots[1].setAttribute('cy', sy(tr0.speed[frame]));
  const r = $('readout'); r.replaceChildren();
  add(r, 'b', t.toFixed(1) + ' s');
  r.appendChild(document.createTextNode(' \u00b7 ' + phaseAt(t) + ' \u00b7 requested ' + tr.request[frame].toFixed(2) + ' m/s \u00b7 moving '));
  add(r, 'b', num(tr.speed[frame], 2) + ' m/s');
  r.appendChild(document.createTextNode(' \u00b7 ' + tr.travel[frame].toFixed(1) + ' m covered \u00b7 ' + X.nets[tr.runner[frame]] + ' network' + (tr.fall != null && t >= tr.fall ? ' \u00b7 fallen' : '')));
  stage(); tip(tipOn);
}
function tick(now) {
  if (!playing) return;
  carry += (now-clock)/1000*FPS; clock = now;
  const step = Math.floor(carry); carry -= step;
  if (frame+step >= T-1) { show(T-1); play(false); return; }
  if (step) show(frame+step);
  requestAnimationFrame(tick);
}
function play(on) {
  playing = on; $('play').textContent = on ? 'Pause' : 'Play';
  if (on) { if (frame >= T-1) show(0); clock = performance.now(); carry = 0; requestAnimationFrame(tick); }
}
function pick(k) {
  which = k;
  $('pick-brake').setAttribute('aria-pressed', k === 'brake'); $('pick-parent').setAttribute('aria-pressed', k === 'parent');
  show(frame);
}
$('scrub').max = T-1;
$('play').onclick = () => play(!playing);
$('scrub').oninput = e => { play(false); show(+e.target.value, false); };
$('pick-brake').onclick = () => pick('brake'); $('pick-parent').onclick = () => pick('parent');
const seek = e => { const b = svg.getBoundingClientRect(); play(false); show(((e.clientX-b.left)/b.width*W-L)/(W-L-R)*X1*FPS, true); };
svg.addEventListener('pointerdown', seek); svg.addEventListener('pointermove', seek);
svg.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') show(frame, false); });      // after a touch the reading stays until the next tap elsewhere
svg.addEventListener('keydown', e => { const d = {ArrowLeft: -3, ArrowRight: 3}[e.key]; if (d) { e.preventDefault(); play(false); show(frame + d*(e.shiftKey ? 10 : 1), true); } });
svg.addEventListener('focus', () => show(frame, true)); svg.addEventListener('blur', () => show(frame, false));

// Table view
const cells = (row, values, tag) => values.forEach(v => add(row, tag, v));
const timed = D.groups.some(g => g.slow_s != null);
cells(add($('results'), 'tr'), ['System', 'Braking request', 'Passed', 'Stayed up', 'Sprint speed', 'Time in the air', 'Drift while stopped', 'Both boots down', 'Steps after', 'Most sideways drift'].concat(timed ? ['Time to slow', 'Distance to slow'] : []), 'th');
for (const g of D.groups) cells(add($('results'), 'tr'), [g.label, g.brake.toFixed(2) + ' m/s\u00b2', g.passed + ' / ' + g.n, g.upright + ' / ' + g.n, g.run.toFixed(2) + ' m/s',
  Math.round(g.flight*100) + '%', (g.pause*100).toFixed(1) + ' cm', Math.round(g.boots*100) + '%', g.steps.toFixed(1), g.side.toFixed(2) + ' m'].concat(timed ? [g.slow_s == null ? '' : g.slow_s.toFixed(2) + ' s', g.slow_m == null ? '' : g.slow_m.toFixed(2) + ' m'] : []), 'td');
cells(add($('series'), 'tr'), ['Second', 'Phase', 'Requested m/s', X.short[0] + ' m/s', X.short[1] + ' m/s'], 'th');
for (let t = 0; t <= X1; t++) { const i = t*FPS; cells(add($('series'), 'tr'), [String(t), phaseAt(t), tr0.request[i].toFixed(2), num(tr0.speed[i], 2), num(D.trials.parent.speed[i], 2)], 'td'); }

const redraw = () => { chart(); stills(); show(frame); };
window.addEventListener('resize', redraw);
if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);
const query = new URLSearchParams(location.search);            // ?t=12.3&who=parent&tip=1&theme=light&open=1 opens one state, for screenshots
if (query.get('theme')) document.documentElement.dataset.theme = query.get('theme');
if (query.get('open') === '1') document.querySelector('details').open = true;
redraw(); if (query.get('who') === 'parent') pick('parent');
if (query.get('t') != null) show(parseFloat(query.get('t'))*FPS, query.get('tip') === '1');
</script></body></html>
"""

if __name__ == "__main__":
    main(*sys.argv[1:2])
