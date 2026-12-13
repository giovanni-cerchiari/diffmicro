#!/usr/bin/env python3
"""Reference values for test_format (diffmicro_format readers), computed once with numpy.

usage: make_reference.py <output folder of a diffmicro run> <base name> > ref/<name>.txt

Lines:
  file <name> <mat|vet> <elem_size> <rows> [<cols>]
  sum <value>                 sum of all the values (compared with a relative tolerance)
  v <row> <col> <value>       sampled values, written with repr (exact)
"""
import sys
import numpy as np

def read(path, kind):
    b = open(path, "rb").read()
    if kind == "mat":
        size, dimy, dimx = (int(v) for v in np.frombuffer(b[:6], np.uint16))
        data = np.frombuffer(b[6:], np.float64 if size == 8 else np.float32).astype(np.float64).reshape(dimy, dimx)
    else:
        size, dim = (int(v) for v in np.frombuffer(b[:4], np.uint16))
        data = np.frombuffer(b[4:], np.float64 if size == 8 else np.float32).astype(np.float64).reshape(1, dim)
    return size, data

folder, base = sys.argv[1], sys.argv[2]
for name, kind in [(base + "_dinamics.mat", "mat"), (base + "_average.vet", "vet"), (base + "_spectrum_1.mat", "mat"),
                   (base + "_spectrum_0.mat", "mat")]:
    try:
        size, d = read(folder + "/" + name, kind)
    except FileNotFoundError:
        continue
    rows, cols = d.shape
    print("file", name, kind, size, *((rows, cols) if kind == "mat" else (cols,)))
    print("sum", repr(float(d.sum())))
    rng = np.random.default_rng(12345)
    picks = [(0, 0), (rows - 1, cols - 1)] + [(int(rng.integers(rows)), int(rng.integers(cols))) for _ in range(10)]
    for r, c in picks:
        print("v", r, c, repr(float(d[r, c])))
