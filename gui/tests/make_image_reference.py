#!/usr/bin/env python3
# Reference pixel values for the image reader test of diffmicro-gui (test_gui.cpp, tiff_pixels_reference).
#   python make_image_reference.py <testdata folder> ref/image_reference.txt ref/binary_7x5.bin
# Each TIFF is read twice: with OpenCV (cv2.imread(IMREAD_ANYDEPTH), the call diffmicro's load_image makes) and
# with the pure numpy reader below (baseline TIFF strips, no compression or LZW, horizontal predictor), which must
# agree. Written per image: relative path, width, height, bits, FNV-1a 64 of the pixels as little-endian uint16
# (8-bit images widened, as diffmicro does), sum, sum of squares, min, max, and 8 sample pixels "i,j,value".
# The binary file is a 7 x 5 image in the format of diffmicro's load_binary_image: uint16 rows, uint16 columns,
# rows * columns uint16 values, little endian; its values are value(i, j) = 1000 * j + 3 * i + 7.
import struct
import sys

import numpy as np


def lzw_decode(data):
    out = bytearray()
    table = [bytes([k]) for k in range(256)] + [b"", b""]
    width, pos, prev = 9, 0, None
    nbits = len(data) * 8
    while pos + width <= nbits:
        code = 0
        for b in range(width):
            byte = data[(pos + b) >> 3]
            code = (code << 1) | ((byte >> (7 - ((pos + b) & 7))) & 1)
        pos += width
        if code == 256:
            table = table[:258]
            width, prev = 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        else:
            if code < len(table):
                entry = table[code]
                table.append(prev + entry[:1])
            else:
                entry = prev + prev[:1]
                table.append(entry)
        out += entry
        prev = entry
        # "early change" of the code width (TIFF LZW)
        if len(table) + 1 >= (1 << width) and width < 12:
            width += 1
    return bytes(out)


def read_tiff(path):
    b = open(path, "rb").read()
    order = "<" if b[:2] == b"II" else ">"
    off = struct.unpack(order + "I", b[4:8])[0]
    n = struct.unpack(order + "H", b[off:off + 2])[0]
    tags = {}
    sizes = {1: 1, 3: 2, 4: 4}
    fmt = {1: "B", 3: "H", 4: "I"}
    for k in range(n):
        tag, typ, cnt, val = struct.unpack(order + "HHII", b[off + 2 + 12 * k: off + 14 + 12 * k])
        raw = b[off + 2 + 12 * k + 8: off + 14 + 12 * k]
        if sizes.get(typ, 0) * cnt <= 4:
            vals = struct.unpack(order + fmt[typ] * cnt, raw[:sizes[typ] * cnt]) if typ in fmt else (val,)
        else:
            vals = struct.unpack(order + fmt[typ] * cnt, b[val: val + sizes[typ] * cnt]) if typ in fmt else (val,)
        tags[tag] = vals
    w, h, bits = tags[256][0], tags[257][0], tags[258][0]
    comp = tags.get(259, (1,))[0]
    pred = tags.get(317, (1,))[0]
    rows_per_strip = tags.get(278, (h,))[0]
    offsets, counts = tags[273], tags[279]
    dtype = np.dtype(order + ("u2" if bits == 16 else "u1"))
    rows = []
    for o, c in zip(offsets, counts):
        chunk = b[o:o + c]
        if comp == 5:
            chunk = lzw_decode(chunk)
        elif comp != 1:
            raise RuntimeError("compression %d not supported" % comp)
        nrow = min(rows_per_strip, h - sum(len(r) for r in rows))
        a = np.frombuffer(chunk[: nrow * w * dtype.itemsize], dtype=dtype).reshape(nrow, w).astype(np.uint64)
        if pred == 2:
            a = np.cumsum(a, axis=1) % (1 << bits)
        rows.append(a)
    return np.vstack(rows).astype(np.uint16), bits


def fnv1a64(a):
    h = 0xCBF29CE484222325
    for byte in a.astype("<u2").tobytes():
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    import cv2

    testdata, out, binfile = sys.argv[1], sys.argv[2], sys.argv[3]
    images = ["brownian_128/img_0000.tif", "brownian_128/img_0001.tif", "brownian_128/img_0100.tif",
              "brownian_128/img_0199.tif", "brownian_512/img_0000.tif", "brownian_512/img_1999.tif"]
    rng = np.random.default_rng(12345)
    lines = ["# path width height bits fnv1a64 sum sum_sq min max samples(i,j,value)"]
    for rel in images:
        a, bits = read_tiff(testdata + "/" + rel)
        c = cv2.imread(testdata + "/" + rel, cv2.IMREAD_ANYDEPTH)
        assert c is not None and c.shape == a.shape and np.array_equal(c.astype(np.uint16), a), rel
        h, w = a.shape
        v = a.astype(np.float64)
        samples = [(0, 0), (w - 1, h - 1), (w - 1, 0), (0, h - 1)] + [(int(rng.integers(w)), int(rng.integers(h))) for _ in range(4)]
        lines.append("%s %d %d %d %d %d %d %d %d %s" % (rel, w, h, bits, fnv1a64(a), int(v.sum()), int((v * v).sum()),
                     int(a.min()), int(a.max()), " ".join("%d,%d,%d" % (i, j, a[j, i]) for i, j in samples)))
    open(out, "w").write("\n".join(lines) + "\n")
    rows, cols = 5, 7
    img = np.array([[1000 * j + 3 * i + 7 for i in range(cols)] for j in range(rows)], dtype="<u2")
    open(binfile, "wb").write(struct.pack("<HH", rows, cols) + img.tobytes())


if __name__ == "__main__":
    main()
