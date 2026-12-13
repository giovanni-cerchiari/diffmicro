#!/usr/bin/env python3
# Reference pixel values for the image reader test of diffmicro-gui (test_gui.cpp, tiff_pixels_reference).
#   python make_image_reference.py <testdata folder> ref/image_reference.txt ref/formats
# Each TIFF is read twice: with OpenCV (cv2.imread(IMREAD_ANYDEPTH), the call diffmicro's load_image makes) and
# with the pure numpy reader below (baseline TIFF strips, no compression or LZW, horizontal predictor), which must
# agree. Written per image: relative path, width, height, bits, FNV-1a 64 of the pixels as little-endian uint16
# (8-bit images widened, as diffmicro does), sum, sum of squares, min, max, and 8 sample pixels "i,j,value".
# ref/formats: small images of every kind (test png_tiff_formats). Accepted: 8 and 16-bit unsigned grayscale TIFF / PNG
# (values from the formulas v8 / v16 below, so the test computes them) and a 1-bit PNG (OpenCV gives 0 / 255);
# refused: colour, palette, grey + alpha, signed, float and 32-bit images, JPEG (by name). For each one the script
# checks what diffmicro's load_image sees (cv2.imread with IMREAD_UNCHANGED: one channel, uint8 / uint16, values) and
# writes ref/formats/expected.txt: name accepted(1/0) bits.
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


W, H = 13, 7


def v16(i, j):
    return (i * 4099 + j * 9001 + 65535) % 65536


def v8(i, j):
    return (i * 37 + j * 101 + 255) % 256


def png_raw(path, w, h, bitdepth, colortype, rows, plte=None):
    """PNG written by hand (palette, grey + alpha, 1 bit: not written by OpenCV)"""
    import zlib

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    raw = b"".join(b"\0" + r for r in rows)
    body = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bitdepth, colortype, 0, 0, 0))
    if plte is not None:
        body += chunk(b"PLTE", plte)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + body + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def write_formats(d):
    import os
    import cv2
    os.makedirs(d, exist_ok=True)
    g16 = np.array([[v16(i, j) for i in range(W)] for j in range(H)], dtype=np.uint16)
    g8 = np.array([[v8(i, j) for i in range(W)] for j in range(H)], dtype=np.uint8)
    assert g16.max() == 65535 and (g16 > 32767).sum() > 20
    ok = {"g16.png": (g16, 16), "g8.png": (g8, 8), "g16.tif": (g16, 16), "g8.tif": (g8, 8),
          "G16_UPPER.TIFF": (g16, 16)}
    for n in ("g16.png", "g8.png", "g16.tif", "g8.tif"):
        assert cv2.imwrite(d + "/" + n, ok[n][0]), n
    # OpenCV chooses the writer from the extension: write the upper-case one through a lower-case name
    cv2.imwrite(d + "/tmp_upper.tiff", g16)
    os.replace(d + "/tmp_upper.tiff", d + "/G16_UPPER.TIFF")
    bit1 = [bytes([0b10101010 if j % 2 == 0 else 0b01010101]) for j in range(5)]
    png_raw(d + "/g1.png", 8, 5, 1, 0, bit1)
    ok["g1.png"] = (np.array([[255 * ((i + j + 1) % 2) for i in range(8)] for j in range(5)], dtype=np.uint8), 8)
    refused = {}
    rgb = np.dstack([g8, g8 // 2, g8 // 3])
    cv2.imwrite(d + "/rgb8.png", rgb)
    cv2.imwrite(d + "/rgb8.tif", rgb)
    cv2.imwrite(d + "/rgb16.png", np.dstack([g16, g16 // 2, g16 // 3]))
    cv2.imwrite(d + "/rgba8.png", np.dstack([g8, g8, g8, g8]))
    cv2.imwrite(d + "/grey_as_rgb.png", np.dstack([g8, g8, g8]))
    cv2.imwrite(d + "/f32.tif", g16.astype(np.float32))
    cv2.imwrite(d + "/s16.tif", (g16 // 2).astype(np.int16))
    cv2.imwrite(d + "/g8.jpg", g8)
    png_raw(d + "/ga8.png", W, H, 8, 4, [bytes(np.dstack([g8[j], g8[j]]).ravel()) for j in range(H)])
    png_raw(d + "/pal_grey.png", W, H, 8, 3, [bytes(g8[j]) for j in range(H)], b"".join(bytes([k, k, k]) for k in range(256)))
    lines = ["# name accepted bits (accepted: values v8 / v16 of make_image_reference.py, g1.png: 255 * ((i + j + 1) % 2))"]
    for n in sorted(os.listdir(d)):
        if n == "expected.txt":
            continue
        c = cv2.imread(d + "/" + n, cv2.IMREAD_UNCHANGED)
        accepted = (n.lower().endswith((".tif", ".tiff", ".png")) and c is not None and c.ndim == 2
                    and c.dtype in (np.uint8, np.uint16))
        assert accepted == (n in ok), n
        if accepted:
            a, bits = ok[n]
            assert c.dtype == a.dtype and np.array_equal(c, a), n
        lines.append("%s %d %d" % (n, 1 if accepted else 0, ok[n][1] if accepted else 0))
    open(d + "/expected.txt", "w").write("\n".join(lines) + "\n")


def main():
    import cv2

    testdata, out = sys.argv[1], sys.argv[2]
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
    write_formats(sys.argv[3])


if __name__ == "__main__":
    main()
