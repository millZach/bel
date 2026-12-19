"""Encode a silent film of one obstacle course run with the trench, the box and the backflip.

Usage, from the repository root after tests/vault_test.py has written the test folder:
    python3 -B tools/vault_video.py media/bel-course-3.mp4 evaluation/vault-48/pass.npz
A side view follows the body and a map of the lane runs underneath. Recorded link poses only, drawn as a stick
figure, no animation track. The ground is the collision profile saved with the trial. Station marks come from
that trial's row in trials.csv and the count from report.json. Needs Pillow and ffmpeg.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from course_video import BLUE, FPS, H, SS, W, check, figure
from flip_video import BG, FAR, INK, LINE, font
from transition_chart import MASS, skeleton

WORDS = ["sprinting", "braking", "stopping", "walking", "running", "slowing down", "walking to the trench", "jumping the trench",
         "walking to the box", "jumping onto the box", "walking to the edge", "backflip off the box", "standing"]
SPAN = 58.                                                              # metres of lane on the map


def load(path):
    with np.load(path) as q:
        f = dict(q)
    assert bool(f["flat"]), "a development trial from a stand is not a course run"
    hold, k = int(f["hold"]), int(f["index"])
    with (Path(path).parent/"trials.csv").open(newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if int(r["index"]) == k)
    report = json.loads((Path(path).parent/"report.json").read_text())
    z = f["state"].astype("f8")
    com = np.einsum("k,tkj->tj", MASS, z[:, :, 19:22])/MASS.sum()
    origin = com[hold, 1]
    p = skeleton(z)
    p[:, :, 1] = origin - p[:, :, 1]                                   # metres down the lane from the centre of mass at the release
    speed = np.linalg.norm(np.gradient(com[:, :2], axis=0), axis=1)*30.
    speed = np.convolve(np.pad(speed, 2, mode="edge"), np.ones(5)/5., "valid")
    # The ground slabs, moved to the same origin. The pelvis starts where the lane's own distances begin.
    ground = [(a + origin, b + origin, y) for a, b, y, _ in f["terrain"] if b > a]
    t = dict(points=p, far=origin - com[:, 1], side=com[:, 0], speed=speed, stage=f["stage"], hold=hold, row=row, report=report,
             ground=ground, stop=report["stop_box_m"], line=report["line_m"])
    num = lambda k: float(row[k]) if row[k] not in ("", None) else None
    brake = np.flatnonzero(f["stage"] >= 1)
    after = lambda k, ok: num(k) + 1. if row[ok] == "1" and num(k) is not None else None
    t["marks"] = [("Start", 1.5 if row["start"] == "1" else None),
                  ("Sprint %.1f m/s" % float(row["peak_mps"]), (brake[0]-hold)/30. if row["sprint"] == "1" and len(brake) else None),
                  ("Stop box", after("stop_s", "box")),
                  ("48 m line", num("line_s") if row["line"] == "1" else None),
                  ("Trench", after("gap_rest_s", "gap")),
                  ("Box", after("mount_rest_s", "mount")),
                  ("Backflip", after("flip_rest_s", "flip"))]
    return t


def frame(t, j, fonts, heading, note):
    big, text, small = fonts
    im = Image.new("RGB", (W*SS, H*SS), BG)
    d = ImageDraw.Draw(im)
    s, gy = 190*SS, 740*SS                                              # room above for the flip off the box
    centre = t["far"][j] + .6                                           # the body sits a little left of the middle
    cx = W*SS/2 - centre*s
    X = lambda m: cx + m*s
    Y = lambda h: gy - h*s
    # the ground as the solver has it: level lane, trench and box
    profile = []
    for a, b, y in t["ground"]:
        profile += [(X(a), Y(y)), (X(b), Y(y))]
    d.line(profile, fill=FAR, width=2*SS, joint="curve")
    for a, b, y in t["ground"]:
        if y and X(b) > 0 and X(a) < W*SS:
            d.text(((X(a)+X(b))/2, Y(y)+(10 if y < 0 else 14)*SS), "trench" if y < 0 else "box", font=small, fill=FAR, anchor="ma")
    level = lambda m: not any(a - .02 <= m <= b + .02 and y for a, b, y in t["ground"])
    a, b = max(0, X(t["stop"][0])), min(W*SS, X(t["stop"][1]))
    if b > a:
        d.rectangle((a, gy, b, gy+14*SS), fill=BLUE)
        d.text(((a+b)/2, gy+64*SS), "stop box", font=small, fill=FAR, anchor="ma")
    for m in range(int(centre)-6, int(centre)+7):
        x = X(m)
        if not level(m):
            continue
        d.line([(x, gy), (x, gy+(18 if m % 5 == 0 else 9)*SS)], fill=FAR, width=2*SS)
        if m % 5 == 0 or m == t["line"]:
            d.text((x, gy+26*SS), {0: "start", t["line"]: "48 m"}.get(m, "%d m" % m), font=small, fill=FAR, anchor="ma")
    x = X(t["line"])
    if 0 < x < W*SS:
        d.line([(x, gy-380*SS), (x, gy)], fill=LINE, width=3*SS)
    figure(d, t["points"][j].copy(), cx, gy, s, 9*SS)
    # the map: the whole lane from above
    x0, my, k = 70*SS, 905*SS, (W-140)*SS/SPAN
    M = lambda m, side=0.: (x0 + (m+2.)*k, my + side*k)
    d.rectangle((*M(-2., -.61), *M(SPAN-2., .61)), outline=LINE, width=2*SS)
    d.rectangle((*M(t["stop"][0], -.61), *M(t["stop"][1], .61)), fill=BLUE)
    for a, b, y in t["ground"]:
        if y:
            d.rectangle((*M(a, -.61), *M(b, .61)), fill=FAR if y < 0 else INK)
    labels = [(0., "start", "ma"), (t["stop"][0], "stop box", "la"), (t["line"]+.3, "48 m line", "ra")]
    labels += [((a+b)/2 if y < 0 else a - .1, "trench" if y < 0 else "box", "ma" if y < 0 else "la") for a, b, y in t["ground"] if y]
    for m, label, anchor in labels:
        d.text((M(m)[0], my-50*SS), label, font=small, fill=FAR, anchor=anchor)
    for m in (0., t["stop"][0], t["line"]):
        d.line([M(m, -.61), M(m, .61)], fill=FAR, width=2*SS)
    first = t["hold"]
    path = [M(t["far"][i], t["side"][i]) for i in range(first, max(first+1, j)+1)]
    if len(path) > 1:
        d.line(path, fill=INK, width=2*SS, joint="curve")
    px, py = M(t["far"][j], t["side"][j])
    d.ellipse((px-7*SS, py-7*SS, px+7*SS, py+7*SS), fill=INK, outline=BG, width=2*SS)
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
        x += (40+d.textlength(name, font=text)/SS+34)*SS
    d.text((70*SS, (H-50)*SS), "Simulation. One unbroken trial. Every pose is a recorded 30 Hz physics sample, drawn as a stick figure.",
           font=small, fill=FAR)
    return im.resize((W, H), Image.LANCZOS)


def main(out, source, still=None):
    fonts = font(46, "Bold"), font(30), font(22)
    t = load(source)
    kind = "Development run" if "dev" in t["report"]["name"] else "Final test"
    note = "%s: %d of %d fresh starts ran the course clean" % (kind, t["report"]["counts"]["clean"], t["report"]["n"])
    heading = "Bel \u00b7 obstacle course with trench, box and backflip"
    last = len(t["far"])-1
    if still is not None:
        # One frame as a PNG, for checking the layout: the sample index, or the seconds since the release with an "s" after it.
        j = t["hold"] + round(30*float(still[:-1])) if still.endswith("s") else int(still)
        frame(t, min(last, j), fonts, heading, note).save(out)
        return print(out, "sample", min(last, j))
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
                            "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    frames = 0
    for j in [0]*20 + list(range(last+1)) + [last]*45:
        enc.stdin.write(frame(t, j, fonts, heading, note).tobytes())
        frames += 1
    enc.stdin.close()
    assert enc.wait() == 0
    print(out, frames, "frames", "%.2f s" % (frames/FPS), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:4])
