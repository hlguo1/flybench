"""Meta-Dev Task 2: micro_compress — real lossless compression pipeline with strict roundtrip verification."""

from __future__ import annotations

import random
import zlib
from typing import Any

from flybench.tasks.base import BaseTask


def _build_corpora() -> tuple[list[bytes], list[bytes]]:
    rng = random.Random(7202)
    levels = ["INFO", "WARN", "ERROR", "DEBUG"]
    services = ["auth-api", "billing-worker", "search-idx", "edge-proxy"]
    dev_docs = []
    for i in range(6):
        lines = []
        for t in range(36):
            lines.append(
                f"2026-12-20T10:{t:02d}:{(i * 7 + t) % 60:02d}Z "
                f"level={levels[(i + t) % 4]} service={services[(i + t) % 4]} "
                f"latency_ms={12 + (t * 3 + i) % 90} status={200 if t % 5 else 503} "
                f'msg="request completed successfully for tenant_{t % 6}"\n'
            )
        dev_docs.append("".join(lines).encode("utf-8"))

    # Add a structured numeric telemetry blob (benefits from delta/byte-shuffle)
    nums = [10000 + (k * 3) + rng.randint(-1, 1) for k in range(320)]
    dev_docs.append(bytes((v & 0xFF) for v in nums))

    test_docs = []
    other_svcs = ["gateway-core", "mail-relay", "cache-node", "audit-sink"]
    for i in range(6):
        lines = []
        for t in range(36):
            lines.append(
                f"2026-12-21T14:{t:02d}:{(i * 11 + t) % 60:02d}Z "
                f"level={levels[(i * 2 + t) % 4]} service={other_svcs[(i + t) % 4]} "
                f"latency_ms={18 + (t * 5 + i) % 110} status={200 if t % 4 else 429} "
                f'msg="handled background task cleanly for org_{t % 7}"\n'
            )
        test_docs.append("".join(lines).encode("utf-8"))
    tnums = [20000 + (k * 3) + rng.randint(-1, 1) for k in range(320)]
    test_docs.append(bytes((v & 0xFF) for v in tnums))
    return dev_docs, test_docs


_DEV_DOCS, _TEST_DOCS = _build_corpora()

# Generic structural tokens (safe across domains; task-specific dict can overfit dev!)
_COMMON_DICT = (
    b"level=INFO level=WARN level=ERROR level=DEBUG latency_ms= status=200 "
    b"2026-12- service= request completed successfully tenant_ msg=\"\n"
)


def _delta_encode(data: bytes) -> bytes:
    if not data:
        return b""
    out = bytearray(len(data))
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = (data[i] - data[i - 1]) & 0xFF
    return bytes(out)


def _delta_decode(data: bytes) -> bytes:
    if not data:
        return b""
    out = bytearray(len(data))
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = (out[i - 1] + data[i]) & 0xFF
    return bytes(out)


def _rle_encode(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        val = data[i]
        if val == 0xFF:
            out.append(0xFF)
            out.append(1)
            out.append(0xFF)
            i += 1
            continue
        run = 1
        while i + run < n and data[i + run] == val and run < 255:
            run += 1
        if run >= 4:
            out.extend((0xFF, run, val))
        else:
            out.extend([val] * run)
        i += run
    return bytes(out)


def _rle_decode(data: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        if data[i] == 0xFF:
            run = data[i + 1]
            val = data[i + 2]
            out.extend([val] * run)
            i += 3
        else:
            out.append(data[i])
            i += 1
    return bytes(out)


def _encode_decode_doc(raw: bytes, cand: dict[str, Any]) -> int:
    """Compress raw, assert bit-exact roundtrip decompression, return compressed byte length."""
    payload = raw
    use_delta = bool(cand["use_delta"])
    use_rle = bool(cand["use_rle"])
    use_dict = bool(cand["use_dict"])
    level = int(cand["zlib_level"])
    strategy = int(cand["zlib_strategy"])
    wbits = int(cand["wbits"])
    chunk_sz = int(cand["chunk_size"])

    if use_delta:
        payload = _delta_encode(payload)
    if use_rle:
        payload = _rle_encode(payload)

    zdict = _COMMON_DICT if use_dict else b""
    chunks: list[bytes] = []
    if chunk_sz <= 0 or chunk_sz >= len(payload):
        co = zlib.compressobj(level=level, wbits=wbits, strategy=strategy, zdict=zdict)
        chunks.append(co.compress(payload) + co.flush())
    else:
        for i in range(0, len(payload), chunk_sz):
            co = zlib.compressobj(level=level, wbits=wbits, strategy=strategy, zdict=zdict)
            part = payload[i : i + chunk_sz]
            chunks.append(co.compress(part) + co.flush())

    # Strict lossless roundtrip assertion
    rebuilt = bytearray()
    for ch in chunks:
        do = zlib.decompressobj(wbits=wbits, zdict=zdict)
        rebuilt.extend(do.decompress(ch) + do.flush())
    dec = bytes(rebuilt)
    if use_rle:
        dec = _rle_decode(dec)
    if use_delta:
        dec = _delta_decode(dec)
    assert dec == raw, "Lossless compression roundtrip failed!"

    # Overhead: 2 bytes framing per chunk + 1 header byte
    return sum(len(ch) for ch in chunks) + 2 * len(chunks) + 1


class MicroCompressTask(BaseTask):
    name = "micro_compress"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "use_delta": True,
            "use_rle": True,
            "use_dict": False,
            "zlib_level": 1,
            "zlib_strategy": 0,  # Z_DEFAULT_STRATEGY
            "wbits": 11,
            "chunk_size": 256,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "use_delta": rng.choice([True, False]),
            "use_rle": rng.choice([True, False]),
            "use_dict": rng.choice([True, False]),
            "zlib_level": rng.randint(1, 9),
            "zlib_strategy": rng.choice([0, 1, 2, 3]),
            "wbits": rng.choice([9, 11, 13, 15]),
            "chunk_size": rng.choice([128, 256, 512, 1024, 0]),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "transform_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            k = rng.choice(["zlib_level", "wbits", "chunk_size"])
            if k == "zlib_level":
                c[k] = max(1, min(9, c[k] + rng.choice([-2, -1, 1, 2])))
            elif k == "wbits":
                opts = [9, 11, 13, 15]
                idx = max(0, min(len(opts) - 1, opts.index(c[k]) + rng.choice([-1, 1])))
                c[k] = opts[idx]
            else:
                opts = [128, 256, 512, 1024, 0]
                idx = max(0, min(len(opts) - 1, opts.index(c[k]) + rng.choice([-1, 1])))
                c[k] = opts[idx]
        elif operator == "transform_toggle":
            tk = rng.choice(["use_delta", "use_rle", "use_dict"])
            c[tk] = not c[tk]
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["use_delta"] = False
            c["use_rle"] = False
            c["chunk_size"] = 0
            c["zlib_strategy"] = 0
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            (1.0 if candidate["use_delta"] else 0.0)
            + (1.0 if candidate["use_rle"] else 0.0)
            + (1.0 if candidate["use_dict"] else 0.0)
            + (0.5 if candidate["chunk_size"] > 0 else 0.0)
            + float(candidate["zlib_level"]) * 0.1
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        tx = (1 if candidate["use_delta"] else 0) + (2 if candidate["use_rle"] else 0) + (4 if candidate["use_dict"] else 0)
        lvl = 0 if candidate["zlib_level"] <= 3 else (1 if candidate["zlib_level"] <= 6 else 2)
        return (min(3, tx // 2), lvl)

    def _score_docs(self, candidate: dict[str, Any], docs: list[bytes]) -> float:
        raw_total = sum(len(d) for d in docs)
        comp_total = sum(_encode_decode_doc(d, candidate) for d in docs)
        # Savings ratio mapped nicely to [0, 1] (higher is better compression)
        return max(0.0, 1.0 - (comp_total / max(1, raw_total)))

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        docs = _DEV_DOCS if fold_idx is None else [d for i, d in enumerate(_DEV_DOCS) if i % num_folds == fold_idx]
        return self._score_docs(candidate, docs)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return self._score_docs(candidate, _TEST_DOCS)
