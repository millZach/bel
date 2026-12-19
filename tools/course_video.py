"""Encode a silent film of one obstacle course run from its recorded 30 Hz physics samples.

Usage, from the repository root after tests/circuit_test.py has written the test folders:
    python3 -B tools/course_video.py media/bel-course.mp4 evaluation/course-48/pass.npz [evaluation/course-48-before/first.npz]
A side view follows the body and a map of the lane runs underneath. Recorded link poses only, drawn as a stick
figure, no animation track. Station marks come from that trial's row in trials.csv and the count from report.json.
A second trial, if given, is shown after the first as the control. Needs Pillow and ffmpeg.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from flip_video import BG, FAR, INK, LINE, font, stroke
from transition_chart import MASS, ROOT, skeleton

W, H, FPS, SS = 1920, 1080, 30, 2
BLUE = (51, 140, 237)
BOX, FINISH = (15., 20.), 48.
WORDS = ["sprinting", "braking", "stopping", "walking", "running", "slowing down", "turning round", "stopping", "standing"]


def load(path):
    with np.load(path) as q:
        f = dict(q)
    hold, k = int(f["hold"]), int(f["index"])
    with (Path(path).parent/"trials.csv").open(newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if int(r["index"]) == k)
    z = f["state"].astype("f8")
    com = np.einsum("k,tkj->tj", MASS, z[:, :, 19:22])/MASS.sum()
    origin = com[hold, 1]
    p = skeleton(z)
    p[:, :, 1] = origin - p[:, :, 1]                                   # metres down the lane from the centre of mass at the release
    far = origin - com[:, 1]
    speed = np.linalg.norm(np.gradient(com[:, :2], axis=0), axis=1)*30.
    speed = np.convolve(np.pad(speed, 2, mode="edge"), np.ones(5)/5., "valid")
    report = json.loads((Path(path).parent/"report.json").read_text())
    t = dict(points=p, far=far, side=com[:, 0], speed=speed, stage=f["stage"], hold=hold, row=row, report=report)
    num = lambda k: float(row[k]) if row[k] not in ("", None) else None
    brake = np.flatnonzero(f["stage"] >= 1)
    stop, total = num("stop_s"), num("total_s")
    t["marks"] = [("Four-point start", 1.5 if row["start"] == "1" else None),
                  ("Sprint, %.1f m/s" % float(row["peak_mps"]), (brake[0]-hold)/30. if row["sprint"] == "1" and len(brake) else None),
                  ("Still in the stop box", stop+1. if row["box"] == "1" and stop is not None else None),
                  ("Finish, turn and stop", total+1. if row["finish"] == "1" and total is not None else None)]
    return t


def check(d, x, y, r, color):
    stroke(d, [(x-r, y), (x-.3*r, y+.7*r), (x+r, y-.8*r)], color, max(2, round(r/2.2)))


def figure(d, p, cx, gy, s, width):
    """p: 20 points of one sample as (lateral, distance, height). The camera stands beside the lane on the right-hand side."""
    P = lambda i: (cx + p[i, 1]*s, gy - p[i, 2]*s)
    right, left = 4, 12
    near, back = (right, left) if p[right, 0] <= p[left, 0] else (left, right)

    def side(o, color):
        stroke(d, [P(o+5), P(o+6), P(o+7)], color, width)
        stroke(d, [P(o), P(o+1), P(o+2)], color, width)
        stroke(d, [P(o+2), P(o+3), P(o+4), P(o+2)], color, width)
    side(back, FAR)
    stroke(d, [P(0), P(1), P(2)], INK, width)
    hx, hy = P(3)
    r = .105*s
    d.ellipse((hx-r, hy-r, hx+r, hy+r), fill=INK)
    side(near, INK)


def frame(t, j, fonts, heading, note):
    big, text, small = fonts
    im = Image.new("RGB", (W*SS, H*SS), BG)
    d = ImageDraw.Draw(im)
    s, gy = 215*SS, 700*SS
    centre = t["far"][j] + .6                                           # the body sits a little left of the middle
    cx = W*SS/2 - centre*s
    X = lambda m: cx + m*s
    d.line([(0, gy), (W*SS, gy)], fill=FAR, width=2*SS)
    a, b = max(0, X(BOX[0])), min(W*SS, X(BOX[1]))
    if b > a:
        d.rectangle((a, gy, b, gy+14*SS), fill=BLUE)
        d.text(((a+b)/2, gy+64*SS), "stop box", font=small, fill=FAR, anchor="ma")
    for m in range(int(centre)-6, int(centre)+7):
        x = X(m)
        d.line([(x, gy), (x, gy+(18 if m % 5 == 0 else 9)*SS)], fill=FAR, width=2*SS)
        if m % 5 == 0 or m == FINISH:
            d.text((x, gy+26*SS), {0: "start", FINISH: "finish"}.get(m, "%d m" % m), font=small, fill=FAR, anchor="ma")
    x = X(FINISH)
    if 0 < x < W*SS:
        d.line([(x, gy-430*SS), (x, gy)], fill=LINE, width=3*SS)
    p = t["points"][j].copy()
    figure(d, p, cx, gy, s, 9*SS)
    # the map: the whole lane from above
    x0, x1, my, k = 70*SS, (W-70)*SS, 905*SS, (W-140)*SS/56.
    M = lambda m, side=0.: (x0 + (m+2.)*k, my + side*k)
    d.rectangle((*M(-2., -.61), *M(54., .61)), outline=LINE, width=2*SS)
    d.rectangle((*M(BOX[0], -.61), *M(BOX[1], .61)), fill=BLUE)
    for m, label in ((0., "start"), (BOX[0], "stop box"), (FINISH, "finish 48 m")):
        d.line([M(m, -.61), M(m, .61)], fill=FAR, width=2*SS)
        d.text((M(m)[0], my-50*SS), label, font=small, fill=FAR, anchor="la" if m == BOX[0] else "ma")
    first = t["hold"]
    path = [M(t["far"][i], t["side"][i]) for i in range(first, max(first+1, j)+1)]
    if len(path) > 1:
        d.line(path, fill=INK, width=2*SS, joint="curve")
    px, py = M(t["far"][j], t["side"][j])
    d.ellipse((px-7*SS, py-7*SS, px+7*SS, py+7*SS), fill=INK)
    # words
    go = (j - first)/30.
    stage = int(t["stage"][j])
    d.text((70*SS, 54*SS), heading, font=big, fill=INK)
    d.text((70*SS, 250*SS), note, font=text, fill=FAR)
    line = "set" if stage < 0 else "%.1f s  \u00b7  %.1f m  \u00b7  %.1f m/s  \u00b7  %s" % (go, t["far"][j], t["speed"][j], WORDS[stage])
    d.text((70*SS, 128*SS), line, font=text, fill=FAR)
    x = 70*SS
    for name, at in t["marks"]:
        done = at is not None and go >= at
        if done:
            check(d, x+14*SS, 206*SS, 11*SS, INK)
        else:
            d.ellipse((x+4*SS, 196*SS, x+24*SS, 216*SS), outline=LINE, width=2*SS)
        d.text((x+40*SS, 186*SS), name, font=text, fill=INK if done else FAR)
        x += (58+d.textlength(name, font=text)/SS+44)*SS
    d.text((70*SS, (H-50)*SS), "Simulation. One unbroken trial. Every pose is a recorded 30 Hz physics sample, drawn as a stick figure.",
           font=small, fill=FAR)
    return im.resize((W, H), Image.LANCZOS)


def main(out, source, control=None):
    fonts = font(46, "Bold"), font(30), font(22)
    count = lambda t: "%d of %d fresh starts ran the course clean" % (t["report"]["counts"]["clean"], t["report"]["n"])
    parts = [(load(source), "Bel \u00b7 obstacle course, flat run", "Final test: %s", 20)]
    if control:
        parts.append((load(control), "The earlier braking network in the same test", "Control: %s", 30))
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
                            "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    frames = 0
    for t, heading, note, lead in parts:
        last = len(t["far"])-1
        for j in [0]*lead + list(range(last+1)) + [last]*45:
            enc.stdin.write(frame(t, j, fonts, heading, note % count(t)).tobytes())
            frames += 1
    enc.stdin.close()
    assert enc.wait() == 0
    print(out, frames, "frames", "%.2f s" % (frames/FPS), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:4])
