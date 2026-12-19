"""Encode a short silent film of the standing backflip from the replayed 120 Hz physics samples.

Usage, from the repository root after `tools/flip_chart.py frames`:
    python3 -B tools/flip_video.py [media/bel-backflip.mp4]
The picture is the side-view stick figure of evaluation/backflip.html: recorded link poses only, no animation track.
Three shots: the undisturbed start in real time, the same flip at quarter speed, then run 19 beside the final network.
Needs Pillow and ffmpeg.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flip_chart import ROOT, SETS, shown, summary

W, H, FPS, HZ, SS = 1920, 1080, 30, 120, 2          # SS: every frame is drawn at twice the size and scaled down
BG, INK, FAR, LINE = (25, 25, 25), (239, 239, 239), (156, 156, 156), (90, 90, 90)
SANS = "/usr/share/fonts/liberation/LiberationSans-%s.ttf"
if not Path(SANS % "Regular").is_file():
    SANS = "C:/Windows/Fonts/%s.ttf"
    NAMES = dict(Regular="segoeui", Bold="segoeuib")
else:
    NAMES = dict(Regular="Regular", Bold="Bold")


def font(size, weight="Regular"):
    return ImageFont.truetype(SANS % NAMES[weight], size*SS)


def stroke(d, points, color, width):
    d.line(points, fill=color, width=width, joint="curve")
    r = width/2
    for x, y in (points[0], points[-1]):
        d.ellipse((x-r, y-r, x+r, y+r), fill=color)


def figure(d, f, ox, gy, s, width, ink, far):
    """Point order: pelvis, spine joint, shoulders, head, then hip, knee, ankle, heel, toe, shoulder, elbow, hand per side."""
    P = lambda i: (ox + f[2*i]/1000*s, gy - f[2*i+1]/1000*s)

    def side(o, color):
        stroke(d, [P(o+5), P(o+6), P(o+7)], color, width)
        stroke(d, [P(o), P(o+1), P(o+2)], color, width)
        stroke(d, [P(o+2), P(o+3), P(o+4), P(o+2)], color, width)
    side(12, far)
    stroke(d, [P(0), P(1), P(2)], ink, width)
    hx, hy = P(3)
    r = .105*s
    d.ellipse((hx-r, hy-r, hx+r, hy+r), fill=ink)
    side(4, ink)


def ground(d, x0, x1, ox, gy, s, small):
    d.line([(x0, gy), (x1, gy)], fill=FAR, width=2*SS)
    for m in range(-8, 9):
        x = ox + m*.5*s
        if x0+30*SS < x < x1-30*SS:
            d.line([(x, gy), (x, gy+(8 if m % 2 else 16)*SS)], fill=FAR, width=2*SS)
            if m % 2 == 0:
                d.text((x, gy+26*SS), "start" if m == 0 else "%d m" % (m//2), font=small, fill=FAR, anchor="ma")


def state(tr, t):
    if t < tr["off"]:
        return "push-off"
    if t < tr["on"]:
        return "in the air"
    if tr["fall"] is not None and t >= tr["fall"]:
        return "on the floor"
    return "landing" if t < tr["on"]+.4 else "standing"


def frame(shots, title, small, text, big):
    """One picture. shots is a list of (trial, sample, left edge, right edge, heading, note, first sample of the traced path or None)."""
    im = Image.new("RGB", (W*SS, H*SS), BG)
    d = ImageDraw.Draw(im)
    s, gy = (360 if len(shots) == 1 else 330)*SS, 930*SS
    for tr, k, x0, x1, heading, note, since in shots:
        ox = (x0+x1)/2 - .15*s
        ground(d, x0, x1, ox, gy, s, small)
        if x0:
            d.line([(x0, 140*SS), (x0, gy+56*SS)], fill=LINE, width=2*SS)
        if since is not None and k > since:
            for point in (3, 6):                                                   # the paths of the head and of the near ankle
                path = [(ox + f[2*point]/1000*s, gy - f[2*point+1]/1000*s) for f in tr["figure"][since:k+1]]
                d.line(path, fill=LINE, width=3*SS, joint="curve")
        figure(d, tr["figure"][k], ox, gy, s, 11*SS, INK, FAR)
        t = k/HZ
        d.text((x0+70*SS, 150*SS), heading, font=text, fill=INK)
        d.text((x0+70*SS, 200*SS), "%.2f s  \u00b7  %s  \u00b7  turned %d\u00b0" % (t, state(tr, t), round(tr["turn"][k])), font=text, fill=FAR)
        if note:
            d.text((x0+70*SS, 250*SS), note, font=text, fill=FAR)
    d.text((70*SS, 60*SS), title, font=big, fill=INK)
    d.text((70*SS, (H-52)*SS), "Simulation. Every pose is a recorded 120 Hz physics sample from the final test, drawn as a stick figure.",
           font=small, fill=FAR)
    return im.resize((W, H), Image.LANCZOS)


def main(out):
    chosen = SETS["final"]
    new, _, old = [shown(*s) for s in chosen["show"]]
    groups = [summary(*g) for g in chosen["groups"]]
    count = lambda g: "%d of %d fresh starts landed on the boots" % (g["planted"], g["n"])
    big, text, small = font(46, "Bold"), font(30), font(22)
    title = "Bel \u00b7 standing backflip"
    last = len(new["figure"])-1
    plan = []
    for k in [0]*15 + list(range(0, last+1, 4)):                                    # real time
        plan.append([(new, k, 0, W*SS, "Real time", "", None)])
    a, b = round(.15*HZ), round(1.40*HZ)
    for k in range(a, b+1):                                                         # quarter speed with the path traced
        plan.append([(new, k, 0, W*SS, "Quarter speed", "", a)])
    both = list(range(0, last+1, 4))
    for k in both + [both[-1]]*30:                                                  # before and after, real time
        plan.append([(old, k, 0, W*SS//2, "Before \u00b7 run 19", count(groups[0]), None),
                     (new, k, W*SS//2, W*SS, "Now \u00b7 run 40", count(groups[-1]), None)])
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
                            "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for shots in plan:
        enc.stdin.write(frame(shots, title, small, text, big).tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    print(out, len(plan), "frames", "%.2f s" % (len(plan)/FPS), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/"media/bel-backflip.mp4")
