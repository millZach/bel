"""Build a self-contained view of the standing backflip test.

Usage, from the repository root after tests/gym.py and tests/air_review.py have written the groups:
    FL_LAND=1 python3 -B tools/flip_chart.py frames [set]   replays the shown trials at 120 Hz with the native solver
    python3 -B tools/flip_chart.py page [set]               writes evaluation/backflip.html (backflip-dev.html for the dev set)
The frames step fails unless each replay reproduces its 30 Hz record exactly. The page step reads recorded poses and
scores and runs no physics. Hands, heels and toes are placed with fixed offsets along the recorded link orientations.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from transition_chart import MASS, PAGE as BASE, ROOT, skeleton

OTHER = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11]
SECONDS = 3.2                                             # shown part of each trial
STYLE = BASE[BASE.index("<style>")+7:BASE.index("</style>")]
LEAD = ("Bel jumps from a standing start, turns over backwards and lands on his boots. Each attempt is one unbroken trial "
        "with normal gravity, no push and no reset. A small network adds the flip to the walking network. It times the "
        "push-off by the clock, opens out by how far the trunk has turned, and starts a separate landing response when "
        "the boots touch down.")
FOOT = ("{n} randomized starts per row plus one undisturbed start, seed {seed}, simulated at 120 Hz with 30 decisions per second. "
        "Certified: at least 0.3 s in the air, boots first, no other body part on the floor, more than 267\u00b0 turned in the air, "
        "a final turn of 341\u00b0 to 379\u00b0 and half a second of quiet standing at the end. A single flight adds: both boots leave "
        "and land within 75 ms of each other, no hop before the jump and no second flight of 50 ms or more. A planted landing adds: "
        "soles within 45\u00b0 of level at first contact, both boots flat for 60% of the next 0.3 s and no later loss of support of "
        "50 ms or more. The turn is 40% pelvis and 60% chest. The side view uses every 120 Hz physics sample. "
        "This is a simulation and makes no claim about hardware.")
SETS = {
    "final": dict(out="backflip.html", tiles=[(6, "Now, run 40"), (0, "Before, run 19")],
                  groups=[("flip-48-base", "Run 19 \u00b7 the flip before"),
                          ("flip-48-reward", "Run 35 \u00b7 reward for level soles and a soft landing"),
                          ("flip-48-units", "Run 36 \u00b7 a landing response that starts at touchdown"),
                          ("flip-48-hold", "Run 37 \u00b7 reward for staying on the boots"),
                          ("flip-48-robust", "Run 38 \u00b7 each candidate tried on several starts"),
                          ("flip-48-turn", "Run 39 \u00b7 opening out by how far he has turned"),
                          ("flip-48-catch", "Run 40 \u00b7 balance after touchdown, practised on harder starts")],
                  show=[("flip-48-catch", "nominal", "Undisturbed start"), ("flip-48-catch", "lowest", "Lowest score of the 48"),
                        ("flip-48-base", "nominal", "Before, run 19")]),
    "dev": dict(out="backflip-dev.html", tiles=[(0, "New landing control"), (1, "Before, run 19")], groups=[("flip-s01-dev-0240", "New landing control"), ("flip-land-base", "Before, run 19")],
                show=[("flip-s01-dev-0240", "nominal", "Undisturbed start"), ("flip-s01-dev-0240", "lowest", "Lowest score of the 32"),
                      ("flip-land-base", "nominal", "Before, run 19")]),
}


def frames(chosen):
    sys.path[:0] = [str(ROOT/"src"), str(ROOT/"tests")]
    from replay import repeat
    for folder, clip, _ in chosen["show"]:
        d = ROOT/"evaluation"/folder
        with np.load(d/(clip+".npz")) as q:
            f = dict(q)
        z = repeat(f, True)                               # raises unless the 30 Hz record is reproduced exactly
        np.savez_compressed(d/(clip+"-120.npz"), state=z, slot=f["slot"], settings=f["settings"])
        print(d/(clip+"-120.npz"), len(z), "samples, replay equal")


def shown(folder, clip, label):
    d = ROOT/"evaluation"/folder
    with np.load(d/(clip+"-120.npz")) as f:
        z, slot, hz = f["state"].astype("f8"), int(f["slot"]), int(f["settings"][1])
    assert hz == 120
    with (d/"substeps.csv").open(newline="") as stream:
        q = list(csv.DictReader(stream))[slot]
    with (d/"landings.csv").open(newline="") as stream:
        land = list(csv.DictReader(stream))[slot]
    assert int(q["id"]) == slot == int(land["id"])
    z = z[:int(SECONDS*hz)+1]
    p = skeleton(z)
    figure = np.stack([-(p[:, :, 1] - z[0, 0, 1]), p[:, :, 2]], 2)             # metres ahead of the starting spot, metres up

    def backward(part):
        w, x, y, v = z[:, part, 3:7].T
        return np.unwrap(np.arctan2(-2*(w*x + y*v), 1 - 2*(x*x + y*y)))
    turn = np.degrees(.4*backward(0) + .6*backward(1))
    other = z[:, OTHER, 13].max(1) > .5
    return dict(label=label, group=folder, figure=np.round(figure*1000).astype(int).reshape(len(z), -1).tolist(),
                turn=np.round(turn - turn[0], 1).tolist(),
                height=np.round((z[:, :, 21]*MASS).sum(1)/MASS.sum(), 3).tolist(),
                boots=(z[:, [4, 9], 13] > .5).sum(1).tolist(),
                fall=float(np.flatnonzero(other)[0]/hz) if other.any() else None,
                off=float(q["takeoff_s"]), on=float(q["landing_s"]), air=float(q["flight_seconds"]), spin=float(q["rotation_air_deg"]),
                total=float(q["final_rotation_deg"]), peak=float(q["peak_landing_bw"]), settled=float(q["settled_seconds"]),
                certified=q["certified"] == "True", planted=land["planted_landing"] == "True")


def summary(folder, label):
    d = ROOT/"evaluation"/folder
    m = json.loads((d/"reproduction.json").read_text())
    r = json.loads((d/"report.json").read_text())
    assert r["geometry"] == "landing" and m["solver"] == [30, 120, 224, 22] and m["trial_count"] == r["count"]
    s = m["all_stats"]
    return dict(label=label, n=m["trial_count"], seed=r["seed"], certified=m["strict"], single=m["one_flight"],
                planted=m["planted_landing"], hit=r["strict_nonboot"], nominal=bool(m["nominal"]["planted_landing"]),
                air=s["flight_seconds"]["mean"], spin=s["rotation_air_deg"]["mean"], peak=s["peak_landing_bw"]["mean"],
                rise=s["com_gain_m"]["mean"])


def page(chosen):
    groups = [summary(*g) for g in chosen["groups"]]
    assert len({(g["n"], g["seed"]) for g in groups}) == 1
    data = dict(trials=[shown(*s) for s in chosen["show"]], groups=groups, tiles=chosen["tiles"],
                text=dict(title="Standing backflip", lead=LEAD, foot=FOOT.format(n=groups[0]["n"], seed=groups[0]["seed"])))
    out = ROOT/"evaluation"/chosen["out"]
    out.write_text(PAGE.replace("__STYLE__", STYLE).replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf8", newline="\n")
    print(out, out.stat().st_size, "bytes")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bel</title>
<style>__STYLE__
#stage{height:330px}
.strip canvas{height:150px}
.tile .note{line-height:1.35;margin-top:2px}
.stage{margin-top:10px;max-width:640px}
.stage .head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;font-size:13px;color:var(--text-2)}
.stage .head b{color:var(--text);font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap}
.track{height:10px;background:var(--surface-2);border-radius:4px;margin-top:3px;overflow:hidden}
.track i{display:block;height:100%;background:var(--s1);border-radius:0 4px 4px 0}
#results th:first-child,#results td:first-child{min-width:190px}
</style></head>
<body class="viz-root"><main>
<h1 id="title"></h1>
<p id="lead"></p>
<div class="tiles" id="tiles"></div>

<h2>Watch the flip</h2>
<p>A side view drawn from the recorded joint positions. Slow motion plays at a quarter of real speed.</p>
<div class="controls">
 <button id="play" type="button">Play</button>
 <button id="slow" type="button" aria-pressed="true">Slow motion</button>
 <input id="scrub" type="range" min="0" value="0" step="1" aria-label="Time in the trial">
</div>
<div class="controls" id="picks"></div>
<div class="readout" id="readout"></div>
<canvas id="stage"></canvas>
<div class="strip" id="strip"></div>

<div id="stages" hidden>
<h2>What each change added</h2>
<p>Planted landings out of the same 48 starts, for the frozen network of each training run. Each run started from an earlier one.</p>
<div id="bars"></div>
</div>

<h2>How far he has turned</h2>
<p>Backward turn of the trunk since the start. Move over the chart to scrub.</p>
<div class="legend" id="legend">
 <span><i class="key" style="--c:var(--s1)"></i><b id="name-a" style="font-weight:400"></b></span>
 <span><i class="key" style="--c:var(--s2)"></i><b id="name-b" style="font-weight:400"></b></span>
 <span><i class="key bar"></i>In the air</span>
</div>
<div class="plot" id="plot"><div class="tip" id="tip"></div></div>

<details><summary>Show the numbers</summary>
<div class="scroll"><table id="results"></table></div>
<div class="scroll"><table id="shown"></table></div>
</details>
<p class="foot" id="foot"></p>
</main>
<script>
const D = __DATA__;
const HZ = 120, T = Math.min(...D.trials.map(t => t.turn.length)), NS = 'http://www.w3.org/2000/svg';
const css = n => getComputedStyle(document.body).getPropertyValue(n).trim();
const $ = id => document.getElementById(id);
const add = (parent, tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; parent.appendChild(e); return e; };
const num = (v, d) => { const s = v.toFixed(d); return /^-0(\.0+)?$/.test(s) ? s.slice(1) : s; };   // never print -0.0
const X = D.text, LAST = D.trials.length-1;                     // the last trial shown is the earlier network
let which = 0, frame = 0, playing = false, clock = 0, carry = 0, tipOn = false, slow = true;
document.title = 'Bel \u00b7 ' + X.title; $('title').textContent = X.title; $('lead').textContent = X.lead; $('foot').textContent = X.foot;
const stateAt = (tr, t) => t < tr.off ? 'Push-off' : t < tr.on ? 'In the air' : tr.fall != null && t >= tr.fall ? 'On the floor' : t < tr.on + .4 ? 'Landing' : 'Standing';
const verdict = tr => tr.planted ? 'planted landing' : tr.certified ? 'certified, not planted' : tr.fall != null ? 'fell' : 'not certified';

// Result tiles
for (const [index, name] of D.tiles) {
  const g = D.groups[index], t = add($('tiles'), 'div', null, 'tile'), all = g.planted === g.n, none = g.planted === 0;
  add(t, 'div', name + ' \u00b7 planted landings', 'label');
  add(t, 'div', g.planted + ' / ' + g.n, 'value');
  const n = add(t, 'div', null, 'note');
  if (all || none) add(n, 'span', all ? '\u2713' : '\u2715', 'icon ' + (all ? 'good' : 'critical'));
  n.appendChild(document.createTextNode(g.certified + ' certified \u00b7 ' + g.single + ' in a single flight \u00b7 ' + g.hit + ' hit the floor with another body part'));
}
// One bar per training stage, as a count out of the starts tested
if (D.groups.length > 2) {
  $('stages').hidden = false;
  for (const g of D.groups) {
    const r = add($('bars'), 'div', null, 'stage'), head = add(r, 'div', null, 'head');
    r.title = g.certified + ' certified, ' + g.single + ' in a single flight, ' + g.hit + ' hit the floor with another body part';
    add(head, 'span', g.label); add(head, 'b', g.planted + ' / ' + g.n);
    add(add(r, 'div', null, 'track'), 'i').style.width = 100*g.planted/g.n + '%';
  }
}
D.trials.forEach((tr, i) => { const b = add($('picks'), 'button', tr.label); b.type = 'button'; b.onclick = () => pick(i); });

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
  const [ctx, w, h] = fit($('stage')), tr = D.trials[which], gy = h-34, s = Math.min(125, (h-52)/2.2, w/3.4), ox = w*.5;
  ctx.strokeStyle = css('--text-2'); ctx.fillStyle = css('--text-2'); ctx.lineWidth = 1;
  ctx.font = '12px "Segoe UI",system-ui,sans-serif'; ctx.textAlign = 'center';
  ctx.beginPath(); ctx.moveTo(0, gy+.5); ctx.lineTo(w, gy+.5); ctx.stroke();
  for (let m = -3; m <= 3; m++) {                          // half-metre marks from the starting spot
    const x = Math.round(ox + m*.5*s)+.5;
    ctx.beginPath(); ctx.moveTo(x, gy); ctx.lineTo(x, gy+(m % 2 ? 4 : 9)); ctx.stroke();
    if (m % 2 === 0 && x > 18 && x < w-18) ctx.fillText(m === 0 ? 'start' : num(m*.5, 0) + ' m', x, gy+24);
  }
  figure(ctx, tr.figure[frame], ox, gy, s, 5);
}
function stills() {
  const strip = $('strip'), tr = D.trials[0]; strip.replaceChildren();
  for (const t of [0, tr.off-.12, tr.off, tr.off+.25*tr.air, tr.off+.5*tr.air, tr.off+.75*tr.air, tr.on, tr.on+.6]) {
    const cell = add(strip, 'div'), c = add(cell, 'canvas'), i = Math.max(0, Math.min(T-1, Math.round(t*HZ)));
    add(cell, 'b', (i/HZ).toFixed(2) + ' s');
    cell.appendChild(document.createTextNode(stateAt(tr, i/HZ) + ' \u00b7 ' + num(tr.turn[i], 0) + '\u00b0'));
    const [ctx, w, h] = fit(c);
    ctx.strokeStyle = css('--text-2'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(4, h-8.5); ctx.lineTo(w-4, h-8.5); ctx.stroke();
    figure(ctx, tr.figure[i], w*.5 - tr.figure[i][0]/1000*60, h-9, 60, 3.2);
  }
}

// Turn chart, drawn at the plot's real pixel size.
const X1 = (T-1)/HZ, TOP = 30, B = 34, before = D.trials[LAST];
const lead = () => D.trials[which === LAST ? 0 : which];        // the blue line: the chosen trial of the new network
let W = 860, H = 320, L = 44, R = 14, Y0 = -30, Y1 = 400, cursor, dots;
const sx = t => L + t/X1*(W-L-R), sy = v => TOP + (Y1-v)/(Y1-Y0)*(H-TOP-B);
const el = (tag, attrs, parent, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; (parent || svg).appendChild(e); return e; };
const svg = document.createElementNS(NS, 'svg');
svg.setAttribute('tabindex', '0'); svg.setAttribute('role', 'img');
$('plot').insertBefore(svg, $('tip'));
function chart() {
  const a = lead();
  W = Math.max(280, Math.round($('plot').clientWidth)); const narrow = W < 560;
  H = Math.round(Math.max(230, Math.min(320, W*.46))); L = narrow ? 34 : 44; R = narrow ? 10 : 14;
  const all = a.turn.slice(0, T).concat(before.turn.slice(0, T));
  Y0 = Math.min(-30, Math.floor(Math.min(...all)/30)*30); Y1 = Math.max(400, Math.ceil(Math.max(...all)/30)*30 + 20);
  svg.replaceChildren(); svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.style.fontSize = narrow ? '11px' : '12px';
  svg.setAttribute('aria-label', 'Backward turn in degrees over time for two trials: ' + a.label + ', and ' + before.label + '. Arrow keys move the cursor.');
  $('name-a').textContent = a.label; $('name-b').textContent = before.label;
  el('rect', {x: sx(a.off), y: TOP, width: sx(a.on)-sx(a.off), height: H-TOP-B, fill: 'var(--surface-2)'});
  el('rect', {x: sx(a.off)+1, y: 14, width: Math.max(2, sx(a.on)-sx(a.off)-2), height: 4, rx: 2, fill: 'var(--text-2)'});
  for (let v = Math.ceil(Y0/90)*90; v <= Y1; v += 90) {
    el('line', {x1: L, x2: W-R, y1: sy(v), y2: sy(v), stroke: 'var(--grid)', 'stroke-width': 1});
    el('text', {x: L-8, y: sy(v)+4, 'text-anchor': 'end', fill: 'var(--text-2)'}, null, v + '\u00b0');
  }
  for (let t = 0; t <= X1; t += .5) el('text', {x: sx(t), y: H-B+18, 'text-anchor': 'middle', fill: 'var(--text-2)'}, null, t.toFixed(1));
  el('text', {x: W-R, y: H-2, 'text-anchor': 'end', fill: 'var(--text-2)'}, null, 'seconds');
  const path = v => v.slice(0, T).map((y, i) => (i ? 'L' : 'M') + sx(i/HZ).toFixed(1) + ' ' + sy(y).toFixed(1)).join('');
  el('path', {d: path(before.turn), fill: 'none', stroke: 'var(--s2)', 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round'});
  el('path', {d: path(a.turn), fill: 'none', stroke: 'var(--s1)', 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round'});
  const upper = a.turn[T-1] >= before.turn[T-1] ? a : before;
  for (const [tr, color] of [[before, 'var(--s2)'], [a, 'var(--s1)']]) {       // direct labels at the line ends: above the upper line, below the lower one
    const y = sy(tr.turn[T-1]) + (tr === upper ? -8 : 16);
    el('text', {x: W-R, y: Math.max(TOP+10, Math.min(H-B-4, y)), 'text-anchor': 'end', fill: 'var(--text)'}, null, (tr.fall != null ? 'on the floor at ' : 'standing at ') + num(tr.turn[T-1], 0) + '\u00b0');
    el('circle', {cx: W-R, cy: sy(tr.turn[T-1]), r: 3.5, fill: color, stroke: 'var(--surface)', 'stroke-width': 2});
  }
  cursor = el('line', {y1: TOP, y2: H-B, stroke: 'var(--text-2)', 'stroke-width': 1});
  dots = [before, a].map((tr, k) => el('circle', {r: 4.5, fill: k ? 'var(--s1)' : 'var(--s2)', stroke: 'var(--surface)', 'stroke-width': 2}));
}
function tip(show) {
  const box = $('tip');
  if (!show) { box.style.display = 'none'; return; }
  const t = frame/HZ, a = lead();
  box.replaceChildren();
  add(box, 'div', t.toFixed(2) + ' s', 'when');
  for (const [tr, color] of [[a, 'var(--s1)'], [before, 'var(--s2)']]) {
    const row = add(box, 'div', null, 'row'), key = add(row, 'span', null, 'key');
    key.style.setProperty('--c', color);
    add(row, 'b', num(tr.turn[frame], 0) + '\u00b0'); add(row, 'i', tr.label);
  }
  box.style.display = 'block';
  const width = svg.getBoundingClientRect().width, x = sx(t)*width/W, w = box.offsetWidth;
  box.style.left = Math.max(0, Math.min(width-w, x + 14 + w > width ? x - 14 - w : x + 14)) + 'px';      // beside the cursor, kept inside the plot
}

function show(f, hover) {
  if (hover !== undefined) tipOn = hover;
  frame = Math.max(0, Math.min(T-1, Math.round(f)));
  const t = frame/HZ, tr = D.trials[which], a = lead(), x = sx(t);
  $('scrub').value = frame;
  cursor.setAttribute('x1', x); cursor.setAttribute('x2', x);
  dots[0].setAttribute('cx', x); dots[0].setAttribute('cy', sy(before.turn[frame]));
  dots[1].setAttribute('cx', x); dots[1].setAttribute('cy', sy(a.turn[frame]));
  const r = $('readout'); r.replaceChildren();
  add(r, 'b', t.toFixed(2) + ' s');
  r.appendChild(document.createTextNode(' \u00b7 ' + stateAt(tr, t) + ' \u00b7 turned '));
  add(r, 'b', num(tr.turn[frame], 0) + '\u00b0');
  r.appendChild(document.createTextNode(' \u00b7 centre of mass at ' + tr.height[frame].toFixed(2) + ' m \u00b7 ' + ['no boot', 'one boot', 'both boots'][tr.boots[frame]] + ' on the floor \u00b7 this trial: ' + verdict(tr)));
  stage(); tip(tipOn);
}
function tick(now) {
  if (!playing) return;
  carry += (now-clock)/1000*HZ*(slow ? .25 : 1); clock = now;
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
  [...$('picks').children].forEach((b, i) => b.setAttribute('aria-pressed', i === k));
  chart(); show(frame);
}
$('scrub').max = T-1;
$('play').onclick = () => play(!playing);
$('slow').onclick = () => { slow = !slow; $('slow').setAttribute('aria-pressed', slow); };
$('scrub').oninput = e => { play(false); show(+e.target.value, false); };
const seek = e => { const b = svg.getBoundingClientRect(); play(false); show(((e.clientX-b.left)/b.width*W-L)/(W-L-R)*X1*HZ, true); };
svg.addEventListener('pointerdown', seek); svg.addEventListener('pointermove', seek);
svg.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') show(frame, false); });      // after a touch the reading stays until the next tap elsewhere
svg.addEventListener('keydown', e => { const d = {ArrowLeft: -2, ArrowRight: 2}[e.key]; if (d) { e.preventDefault(); play(false); show(frame + d*(e.shiftKey ? 10 : 1), true); } });
svg.addEventListener('focus', () => show(frame, true)); svg.addEventListener('blur', () => show(frame, false));

// Table view
const cells = (row, values, tag) => values.forEach(v => add(row, tag, v));
cells(add($('results'), 'tr'), ['Network', 'Planted landings', 'Certified', 'Single flight', 'Hit the floor elsewhere', 'Undisturbed start', 'Time in the air', 'Turn in the air', 'Rise of the centre of mass', 'Landing peak, body weights'], 'th');
for (const g of D.groups) cells(add($('results'), 'tr'), [g.label, g.planted + ' / ' + g.n, g.certified + ' / ' + g.n, g.single + ' / ' + g.n, g.hit + ' / ' + g.n, g.nominal ? 'planted' : 'not planted',
  g.air.toFixed(2) + ' s', num(g.spin, 0) + '\u00b0', g.rise.toFixed(2) + ' m', g.peak.toFixed(1)], 'td');
cells(add($('shown'), 'tr'), ['Trial shown', 'Result', 'Leaves the floor', 'Lands', 'Turn in the air', 'Turn at the end', 'Landing peak, body weights', 'Quiet standing at the end'], 'th');
for (const tr of D.trials) cells(add($('shown'), 'tr'), [tr.label, verdict(tr), tr.off.toFixed(2) + ' s', tr.on.toFixed(2) + ' s', num(tr.spin, 0) + '\u00b0', num(tr.total, 0) + '\u00b0',
  tr.peak.toFixed(1), tr.settled.toFixed(2) + ' s'], 'td');

const redraw = () => { chart(); stills(); show(frame); };
window.addEventListener('resize', redraw);
if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);
const query = new URLSearchParams(location.search);            // ?t=0.62&who=2&tip=1&theme=light&open=1&play=1 opens one state, for screenshots
if (query.get('theme')) document.documentElement.dataset.theme = query.get('theme');
if (query.get('open') === '1') document.querySelector('details').open = true;
chart(); pick(+(query.get('who') || 0)); stills();
if (query.get('t') != null) show(parseFloat(query.get('t'))*HZ, query.get('tip') === '1');
if (query.get('play') === '1') play(true);
</script></body></html>
"""

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "page"
    name = sys.argv[2] if len(sys.argv) > 2 else "final"
    {"frames": frames, "page": page}[step](SETS[name])
