"""Write a copy of a flip with its flight readings switched off, for a control test.

The three readings come after the catch gains and before the body reading, if the flip has one. Their weights are set to zero and every other weight is kept.
Usage: PYTHONPATH=src python3 -B tools/blind.py SOURCE DEST
"""
import hashlib
import sys
from pathlib import Path
import numpy as np
from air import Skill


def main(source, dest):
    net, w = Skill.read(source)
    assert net.sight, 'this flip has no flight readings'
    assert not Path(dest).exists(), dest
    w = np.asarray(w, 'd').reshape(net.nc, 7).copy()
    print('weights of the flight readings, one row each for spin, time to the ground and turn by then:')
    rows = slice(net.nc - net.heft - net.sight, net.nc - net.heft)
    print(np.round(w[rows], 3))
    w[rows] = 0.
    net.save(dest, w.ravel(), task='flip', parent=source, parent_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest())
    print('wrote', dest)


if __name__ == '__main__':
    main(*sys.argv[1:3])
