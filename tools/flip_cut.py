"""Cut the rendered backflip frames into a silent film: the flip in real time, then the same flip at quarter speed.

Usage, from the repository root after render/film.py has written every frame of plans/backflip.json:
    python3 -B tools/flip_cut.py media/work/backflip-frames media/bel-backflip-armoured.mp4
Each picture is one recorded 120 Hz physics sample shown on the fitted body. Needs Pillow and ffmpeg.
"""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from flip_video import FAR, FPS, INK, SS, font
from transition_chart import ROOT


def main(source, out):
    plan = json.loads((ROOT/"plans/backflip.json").read_text())
    shots, cut = plan["shots"], plan["cuts"][0]
    files = [source/("frame_%05d.png" % k) for k in range(len(shots))]
    assert all(f.is_file() for f in files), "frames are missing"
    w, h = Image.open(files[0]).size
    big, text, small = [font(s, weight).font_variant(size=s) for s, weight in ((46, "Bold"), (30, "Regular"), (22, "Regular"))]
    order = [0]*15 + list(range(cut)) + [cut-1]*20 + list(range(cut, len(shots))) + [len(shots)-1]*30
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h), "-r", str(FPS),
                            "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    cache = {}
    for k in order:
        if k not in cache:
            cache.clear()
            im = Image.open(files[k]).convert("RGB")
            d = ImageDraw.Draw(im)
            d.text((70, 54), "Bel \u00b7 standing backflip", font=big, fill=INK)
            d.text((70, 128), "Real time" if k < cut else "Quarter speed", font=text, fill=FAR)
            d.text((70, h-52), "Simulation. One unbroken trial from the final test. Each picture is a recorded physics sample on the fitted body.",
                   font=small, fill=FAR)
            cache[k] = im.tobytes()
        enc.stdin.write(cache[k])
    enc.stdin.close()
    assert enc.wait() == 0
    print(out, len(order), "frames", "%.2f s" % (len(order)/FPS), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
