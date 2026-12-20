"""Frontier Task 2 (Meta-Dev): byte_codec — lossless multi-stage compression programs.

Evolves invertible byte-transform pipelines (delta, xor_delta, mtf, bwt, rle,
transpose, nibble_split) fed into stdlib zlib. Asserts exact byte-for-byte
roundtrip decompression on every corpus! Bounded strictly below 1.0 by entropy.
"""

from __future__ import annotations

import math
import random
import struct
import zlib
from typing import Any

from flybench.tasks.base import BaseTask

_STAGE_TYPES = ("delta", "xor_delta", "mtf", "bwt", "rle", "transpose", "nibble_split")


def _make_dev_corpora() -> list[bytes]:
    py_lines = [
        f"def handler_{i:02d}(ctx, payload):\n    val = ctx.get('k_{i%7}', {i*3}) + len(payload)\n    if val > 40:\n        return {{'ok': True, 'score': {i%13}/10.0}}\n    return {{'ok': False, 'err': 'low'}}\n"
        for i in range(12)
    ]
    json_lines = [
        f'{{"ts":170000{i:04d},"svc":"api-{i%4}","lat_ms":{38+(i*7)%19},"status":{200 if i%9 else 503},"bytes":{1200+i*13}}}'
        for i in range(22)
    ]
    sensor = bytearray()
    for i in range(900):
        v = int(2000 + 1200 * math.sin(i * 0.09) + 300 * math.cos(i * 0.31) + ((i * 17) % 19) - 9)
        sensor.extend(struct.pack("<H", max(0, min(65535, v))))
    return ["".join(py_lines).encode("utf-8"), ("\n".join(json_lines) + "\n").encode("utf-8"), bytes(sensor)]


def _make_test_corpora() -> list[bytes]:
    rng = random.Random(3401)
    sql_lines = [
        f"INSERT INTO events_v2 (id, region, latency, code) VALUES ({10000+i}, '{['us-e','us-w','eu-c'][i%3]}', {20+(i*11)%45}, {200 if i%7 else 429});"
        for i in range(20)
    ]
    rec4 = bytearray()
    for i in range(550):
        rec4.extend(struct.pack("<HH", (i * 5 + rng.randint(0, 4)) & 0xFFFF, (3000 + (i % 16) * 7 + rng.randint(0, 2)) & 0xFFFF))
    mixed = [
        f"[2026-12-20T14:{i%60:02d}:00Z] INFO worker-{i%6} job={900+i} dur={12+(i*5)%25}ms note='processed batch {i%12} cleanly' hash={(i*2654435761)&0xFFFF:04x}\n"
        for i in range(18)
    ]
    return [("\n".join(sql_lines) + "\n").encode("utf-8"), bytes(rec4), "".join(mixed).encode("utf-8")]


_DEV_CORPORA = _make_dev_corpora()
_TEST_CORPORA = _make_test_corpora()


def _enc_delta(data: bytes, stride: int) -> bytes:
    if not data:
        return b""
    out = bytearray(len(data))
    for i, b in enumerate(data):
        out[i] = (b - data[i - stride]) & 0xFF if i >= stride else b
    return bytes(out)


def _dec_delta(data: bytes, stride: int) -> bytes:
    if not data:
        return b""
    out = bytearray(len(data))
    for i, b in enumerate(data):
        out[i] = (b + out[i - stride]) & 0xFF if i >= stride else b
    return bytes(out)


def _enc_xor(data: bytes, stride: int) -> bytes:
    out = bytearray(len(data))
    for i, b in enumerate(data):
        out[i] = (b ^ data[i - stride]) if i >= stride else b
    return bytes(out)


def _dec_xor(data: bytes, stride: int) -> bytes:
    out = bytearray(len(data))
    for i, b in enumerate(data):
        out[i] = (b ^ out[i - stride]) if i >= stride else b
    return bytes(out)


def _enc_mtf(data: bytes) -> bytes:
    table = list(range(256))
    out = bytearray(len(data))
    for i, b in enumerate(data):
        idx = table.index(b)
        out[i] = idx
        if idx:
            table.pop(idx)
            table.insert(0, b)
    return bytes(out)


def _dec_mtf(data: bytes) -> bytes:
    table = list(range(256))
    out = bytearray(len(data))
    for i, idx in enumerate(data):
        b = table[idx]
        out[i] = b
        if idx:
            table.pop(idx)
            table.insert(0, b)
    return bytes(out)


def _enc_bwt(data: bytes, block_size: int) -> bytes:
    out = bytearray()
    for off in range(0, len(data), block_size):
        blk = data[off : off + block_size]
        n = len(blk)
        doubled = blk + blk
        order = sorted(range(n), key=lambda i: doubled[i : i + n])
        primary = order.index(0)
        out.extend(struct.pack("<H", primary))
        out.extend(bytes(blk[(i - 1) % n] for i in order))
    return bytes(out)


def _dec_bwt(data: bytes, block_size: int) -> bytes:
    out = bytearray()
    stride = block_size + 2
    for off in range(0, len(data), stride):
        primary = struct.unpack_from("<H", data, off)[0]
        last = data[off + 2 : off + stride]
        n = len(last)
        # LF-mapping reconstruction
        counts = [0] * 256
        for b in last:
            counts[b] += 1
        starts = [0] * 256
        acc = 0
        for b in range(256):
            starts[b] = acc
            acc += counts[b]
        occ = [0] * 256
        lf = [0] * n
        for i, b in enumerate(last):
            lf[i] = starts[b] + occ[b]
            occ[b] += 1
        res = bytearray(n)
        idx = primary
        for i in range(n - 1, -1, -1):
            res[i] = last[idx]
            idx = lf[idx]
        out.extend(res)
    return bytes(out)


def _enc_rle(data: bytes) -> bytes:
    if not data:
        return b""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        run = 1
        while i + run < n and data[i + run] == b and run < 255:
            run += 1
        out.append(run)
        out.append(b)
        i += run
    return bytes(out)


def _dec_rle(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 2):
        out.extend([data[i + 1]] * data[i])
    return bytes(out)


def _enc_transpose(data: bytes, width: int) -> bytes:
    if width <= 1 or len(data) < width:
        return data
    n_full = (len(data) // width) * width
    out = bytearray()
    for c in range(width):
        out.extend(data[c:n_full:width])
    out.extend(data[n_full:])
    return bytes(out)


def _dec_transpose(data: bytes, width: int) -> bytes:
    if width <= 1 or len(data) < width:
        return data
    n_full = (len(data) // width) * width
    rows = n_full // width
    out = bytearray(len(data))
    pos = 0
    for c in range(width):
        for r in range(rows):
            out[r * width + c] = data[pos]
            pos += 1
    out[n_full:] = data[n_full:]
    return bytes(out)


def _enc_nibble(data: bytes) -> bytes:
    hi = bytes((b >> 4) for b in data)
    lo = bytes((b & 0x0F) for b in data)
    return hi + lo


def _dec_nibble(data: bytes) -> bytes:
    half = len(data) // 2
    hi = data[:half]
    lo = data[half:]
    return bytes(((hi[i] << 4) | lo[i]) for i in range(half))


def _encode(raw: bytes, cand: dict[str, Any]) -> bytes:
    buf = raw
    for st in cand["stages"]:
        t = st["type"]
        if t == "delta":
            buf = _enc_delta(buf, int(st.get("stride", 1)))
        elif t == "xor_delta":
            buf = _enc_xor(buf, int(st.get("stride", 1)))
        elif t == "mtf":
            buf = _enc_mtf(buf)
        elif t == "bwt":
            buf = _enc_bwt(buf, int(st.get("block_size", 128)))
        elif t == "rle":
            buf = _enc_rle(buf)
        elif t == "transpose":
            buf = _enc_transpose(buf, int(st.get("width", 2)))
        elif t == "nibble_split":
            buf = _enc_nibble(buf)
    # Include small header cost proportional to pipeline length (real container framing!)
    payload = zlib.compress(buf, level=int(cand["zlib_level"]))
    header = bytes([len(cand["stages"])]) + bytes(st["type"][0].encode("ascii")[0] for st in cand["stages"])
    return header + payload


def _decode(blob: bytes, cand: dict[str, Any]) -> bytes:
    hdr_len = 1 + len(cand["stages"])
    buf = zlib.decompress(blob[hdr_len:])
    for st in reversed(cand["stages"]):
        t = st["type"]
        if t == "delta":
            buf = _dec_delta(buf, int(st.get("stride", 1)))
        elif t == "xor_delta":
            buf = _dec_xor(buf, int(st.get("stride", 1)))
        elif t == "mtf":
            buf = _dec_mtf(buf)
        elif t == "bwt":
            buf = _dec_bwt(buf, int(st.get("block_size", 128)))
        elif t == "rle":
            buf = _dec_rle(buf)
        elif t == "transpose":
            buf = _dec_transpose(buf, int(st.get("width", 2)))
        elif t == "nibble_split":
            buf = _dec_nibble(buf)
    return buf


def _rand_stage(rng: random.Random) -> dict[str, Any]:
    t = rng.choice(_STAGE_TYPES)
    if t in ("delta", "xor_delta"):
        return {"type": t, "stride": rng.choice([1, 2, 4])}
    if t == "bwt":
        return {"type": t, "block_size": rng.choice([128, 256])}
    if t == "transpose":
        return {"type": t, "width": rng.choice([2, 4, 8])}
    return {"type": t}


def _score_corpora(corpora: list[bytes], cand: dict[str, Any]) -> float:
    savings = []
    for raw in corpora:
        blob = _encode(raw, cand)
        roundtrip = _decode(blob, cand)
        assert roundtrip == raw, "Lossless codec roundtrip invariant violated!"
        savings.append(max(0.0, min(0.9999, 1.0 - len(blob) / max(1, len(raw)))))
    return sum(savings) / len(savings)


def describe_candidate(cand: dict[str, Any]) -> str:
    parts = []
    for st in cand["stages"]:
        t = st["type"]
        if "stride" in st:
            parts.append(f"{t}({st['stride']})")
        elif "block_size" in st:
            parts.append(f"{t}({st['block_size']})")
        elif "width" in st:
            parts.append(f"{t}({st['width']})")
        else:
            parts.append(t)
    return (" -> ".join(parts) if parts else "raw") + f" -> zlib({cand['zlib_level']})"


class ByteCodecTask(BaseTask):
    name = "byte_codec"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        # Intentionally suboptimal starter pipeline (rle inflates mixed/code data)
        return {"stages": [{"type": "rle"}], "zlib_level": 1}

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        k = rng.randint(1, 4)
        return {"stages": [_rand_stage(rng) for _ in range(k)], "zlib_level": rng.choice([1, 3, 6, 9])}

    def operators(self) -> list[str]:
        return ["add_stage", "drop_stage", "swap_stage", "tune_param", "structural_jump"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        stages = [dict(s) for s in candidate["stages"]]
        lvl = int(candidate["zlib_level"])
        if operator == "add_stage" and len(stages) < 5:
            pos = rng.randint(0, len(stages))
            stages.insert(pos, _rand_stage(rng))
        elif operator == "drop_stage" and len(stages) > 1:
            stages.pop(rng.randrange(len(stages)))
        elif operator == "swap_stage" and stages:
            idx = rng.randrange(len(stages))
            stages[idx] = _rand_stage(rng)
        elif operator == "tune_param":
            if stages and rng.random() < 0.6:
                st = stages[rng.randrange(len(stages))]
                if st["type"] in ("delta", "xor_delta"):
                    st["stride"] = rng.choice([1, 2, 4])
                elif st["type"] == "bwt":
                    st["block_size"] = rng.choice([128, 256])
                elif st["type"] == "transpose":
                    st["width"] = rng.choice([2, 4, 8])
            else:
                lvl = rng.choice([1, 3, 6, 9])
        elif operator == "structural_jump":
            return self.random_candidate(rng)
        if not stages:
            stages = [_rand_stage(rng)]
        return {"stages": stages[:5], "zlib_level": lvl}

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        sa = [dict(s) for s in a["stages"]]
        sb = [dict(s) for s in b["stages"]]
        ca = rng.randint(1, len(sa))
        cb = rng.randint(0, len(sb) - 1)
        merged = (sa[:ca] + sb[cb:])[:5] or [dict(sa[0])]
        return {"stages": merged, "zlib_level": a["zlib_level"] if rng.random() < 0.5 else b["zlib_level"]}

    def complexity(self, candidate: dict[str, Any]) -> float:
        bwt_pen = sum(1.0 for s in candidate["stages"] if s["type"] == "bwt")
        return len(candidate["stages"]) * 1.0 + bwt_pen * 0.6 + candidate["zlib_level"] * 0.08

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        has_bwt = 1 if any(s["type"] == "bwt" for s in candidate["stages"]) else 0
        has_arith = 2 if any(s["type"] in ("delta", "xor_delta", "transpose") for s in candidate["stages"]) else 0
        return (min(3, len(candidate["stages"]) - 1), has_bwt + has_arith)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        corps = _DEV_CORPORA if fold_idx is None else [_DEV_CORPORA[fold_idx % len(_DEV_CORPORA)]]
        return _score_corpora(corps, candidate)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return _score_corpora(_TEST_CORPORA, candidate)
