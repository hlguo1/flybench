"""Meta-Dev Task 3: code_retrieve — local codebase BM25 + identifier-splitting retrieval optimizer."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any

from flybench.tasks.base import BaseTask

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOK_RE = re.compile(r"[a-z0-9]+")


def _split_tokens(text: str, split_ident: bool) -> list[str]:
    if split_ident:
        text = _CAMEL_RE.sub(r"\1 \2", text).replace("_", " ").replace("/", " ").replace(".", " ")
    return _TOK_RE.findall(text.lower())


def _build_repos() -> tuple[list[tuple[list[dict[str, str]], str, str]], list[tuple[list[dict[str, str]], str, str]]]:
    # Heavy keyword overlap in doc bodies forces proper camelCase/snake_case splitting,
    # symbol/path weighting, and BM25 length normalization to rank the true file #1!
    dev_repo = [
        {"id": "auth.py", "path": "src/auth/tokenRefresh.py", "sym": "refreshAccessToken revokeExpiredSession", "body": "handle request config state cache error retry helper module"},
        {"id": "auth_doc.py", "path": "docs/notes/authOverview.py", "sym": "renderAuthNotes", "body": "access token refresh session expired revoke auth oauth bearer guide overview " * 3},
        {"id": "billing.py", "path": "src/billing/invoiceCalc.py", "sym": "calculateTaxTotal applyCouponDiscount", "body": "handle request rounding decimal currency helper module"},
        {"id": "bill_log.py", "path": "src/obs/billingAudit.py", "sym": "logBillingEvent", "body": "invoice tax total discount coupon currency audit log message " * 3},
        {"id": "cache.py", "path": "src/cache/lruStore.py", "sym": "evictOldestEntry lookupCachedValue", "body": "memory map storage helper capacity module"},
        {"id": "cache_test.py", "path": "tests/misc/cacheBench.py", "sym": "runMiscBench", "body": "lru evict oldest entry lookup cached value memory benchmark fixture " * 3},
        {"id": "queue.py", "path": "src/jobs/retryQueue.py", "sym": "enqueueBackgroundTask exponentialBackoff", "body": "worker loop delay state error helper"},
        {"id": "queue_cfg.py", "path": "src/config/defaultSettings.py", "sym": "loadSettings", "body": "retry queue backoff exponential delay worker background task default " * 3},
        {"id": "log.py", "path": "src/obs/secretRedactor.py", "sym": "redactApiSecrets maskBearerToken", "body": "sanitize string output helper module"},
        {"id": "db.py", "path": "src/db/poolManager.py", "sym": "acquireSqlConnection releaseIdleClient", "body": "timeout health check state helper"},
        {"id": "parser.py", "path": "src/parse/csvReader.py", "sym": "parseDelimitedRow escapeCsvQuotes", "body": "stream lines schema helper module"},
        {"id": "router.py", "path": "src/http/routeMatcher.py", "sym": "matchPathPattern dispatchMiddleware", "body": "url request status response helper"},
    ]
    dev_queries = [
        (dev_repo, "refresh access token revoke expired session", "auth.py"),
        (dev_repo, "tokenRefresh revokeExpiredSession", "auth.py"),
        (dev_repo, "calculate tax total apply coupon discount", "billing.py"),
        (dev_repo, "evict oldest entry lookup cached value", "cache.py"),
        (dev_repo, "enqueue background task exponential backoff", "queue.py"),
        (dev_repo, "redact api secrets mask bearer token", "log.py"),
        (dev_repo, "acquire sql connection release idle client", "db.py"),
        (dev_repo, "parse delimited row escape csv quotes", "parser.py"),
        (dev_repo, "match path pattern dispatch middleware", "router.py"),
    ]

    test_repo = [
        {"id": "search.py", "path": "pkg/index/bm25Ranker.py", "sym": "scoreQueryDocument computeIdfTable", "body": "rank items loop helper module config"},
        {"id": "search_md.py", "path": "docs/searchGuide.py", "sym": "renderSearchGuide", "body": "bm25 query document idf score ranker inverted index overview " * 3},
        {"id": "crypto.py", "path": "pkg/sec/keyVault.py", "sym": "encryptPayloadBytes verifyHmacDigest", "body": "secret bytes helper state check"},
        {"id": "crypto_ex.py", "path": "examples/cryptoDemo.py", "sym": "printDemo", "body": "encrypt payload bytes hmac digest verify key vault example " * 3},
        {"id": "sched.py", "path": "pkg/plan/dagScheduler.py", "sym": "topologicalDispatch estimateCriticalPath", "body": "worker tasks graph state helper"},
        {"id": "sched_ui.py", "path": "pkg/ui/timelineView.py", "sym": "renderTimeline", "body": "dag critical path topological dispatch scheduler timeline chart " * 3},
        {"id": "rate.py", "path": "pkg/net/tokenBucket.py", "sym": "consumeClientQuota refillBurstCapacity", "body": "limit request window helper module"},
        {"id": "rate_cfg.py", "path": "pkg/cfg/limitsDoc.py", "sym": "describeLimits", "body": "token bucket quota refill burst capacity client limit settings " * 3},
        {"id": "wal.py", "path": "pkg/store/walSync.py", "sym": "appendWriteAheadLog replayCheckpoint", "body": "disk offset durable helper module"},
        {"id": "diff.py", "path": "pkg/git/patchApplier.py", "sym": "parseUnifiedDiff applyHunkLines", "body": "lines offset conflict helper module"},
        {"id": "html.py", "path": "pkg/scrape/articleExtractor.py", "sym": "stripNavBoilerplate computeLinkDensity", "body": "dom clean text helper module"},
        {"id": "cfg.py", "path": "pkg/env/schemaLoader.py", "sym": "loadYamlConfig validateRequiredKeys", "body": "override defaults type helper module"},
    ]
    test_queries = [
        (test_repo, "score query document compute idf table", "search.py"),
        (test_repo, "bm25Ranker computeIdfTable", "search.py"),
        (test_repo, "encrypt payload bytes verify hmac digest", "crypto.py"),
        (test_repo, "topological dispatch estimate critical path", "sched.py"),
        (test_repo, "consume client quota refill burst capacity", "rate.py"),
        (test_repo, "append write ahead log replay checkpoint", "wal.py"),
        (test_repo, "parse unified diff apply hunk lines", "diff.py"),
        (test_repo, "strip nav boilerplate compute link density", "html.py"),
        (test_repo, "load yaml config validate required keys", "cfg.py"),
    ]
    return dev_queries, test_queries


_DEV_QS, _TEST_QS = _build_repos()


def _score_queries(cand: dict[str, Any], queries: list[tuple[list[dict[str, str]], str, str]]) -> float:
    k1 = float(cand["k1"])
    b = float(cand["b"])
    w_path = float(cand["w_path"])
    w_sym = float(cand["w_sym"])
    w_body = float(cand["w_body"])
    split_ident = bool(cand["split_ident"])
    use_bigram = bool(cand["use_bigram"])
    w_bg = float(cand["w_bigram"])

    rr_sum = 0.0
    hit1_sum = 0.0

    for docs, query, target_id in queries:
        q_toks = _split_tokens(query, split_ident)
        q_bgs = [f"{q_toks[i]}_{q_toks[i+1]}" for i in range(len(q_toks) - 1)] if use_bigram else []

        doc_tfs = []
        doc_lens = []
        df: Counter[str] = Counter()
        doc_bgs = []
        for d in docs:
            p_t = _split_tokens(d["path"], split_ident)
            s_t = _split_tokens(d["sym"], split_ident)
            b_t = _split_tokens(d["body"], split_ident)
            tf: Counter[str] = Counter()
            for t in p_t:
                tf[t] += w_path
            for t in s_t:
                tf[t] += w_sym
            for t in b_t:
                tf[t] += w_body
            doc_tfs.append(tf)
            dlen = sum(tf.values())
            doc_lens.append(max(1.0, dlen))
            for t in tf:
                df[t] += 1
            if use_bigram:
                all_t = p_t + s_t + b_t
                doc_bgs.append(set(f"{all_t[i]}_{all_t[i+1]}" for i in range(len(all_t) - 1)))
            else:
                doc_bgs.append(set())

        n_docs = len(docs)
        avgdl = sum(doc_lens) / max(1, n_docs)

        scored = []
        for idx, d in enumerate(docs):
            sc = 0.0
            tf = doc_tfs[idx]
            dl = doc_lens[idx]
            for qt in q_toks:
                f = tf.get(qt, 0.0)
                if f <= 0.0:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
            if use_bigram and q_bgs:
                hits = sum(1 for bg in q_bgs if bg in doc_bgs[idx])
                sc += w_bg * hits
            # Penalize docs/tests/examples paths subtly only via learned w_path vs w_sym
            scored.append((sc, d["id"]))

        scored.sort(key=lambda x: (-x[0], x[1]))
        rank = 99
        for r, (_, did) in enumerate(scored, start=1):
            if did == target_id:
                rank = r
                break
        if rank <= 5:
            rr_sum += 1.0 / rank
        if rank == 1:
            hit1_sum += 1.0

    mrr = rr_sum / max(1, len(queries))
    h1 = hit1_sum / max(1, len(queries))
    return 0.60 * mrr + 0.40 * h1


class CodeRetrieveTask(BaseTask):
    name = "code_retrieve"
    split = "meta_dev"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "k1": 3.5,
            "b": 0.0,
            "w_path": 0.1,
            "w_sym": 0.1,
            "w_body": 3.0,
            "split_ident": False,
            "use_bigram": False,
            "w_bigram": 0.0,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "k1": round(rng.uniform(0.3, 4.0), 3),
            "b": round(rng.uniform(0.0, 1.0), 3),
            "w_path": round(rng.uniform(0.1, 4.0), 3),
            "w_sym": round(rng.uniform(0.1, 5.0), 3),
            "w_body": round(rng.uniform(0.1, 3.0), 3),
            "split_ident": rng.choice([True, False]),
            "use_bigram": rng.choice([True, False]),
            "w_bigram": round(rng.uniform(0.0, 3.0), 3),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "feature_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            for k in rng.sample(["k1", "b", "w_path", "w_sym", "w_body", "w_bigram"], k=2):
                span = 0.2 if k == "b" else 0.7
                c[k] = round(c[k] + rng.gauss(0.0, span), 3)
            c["k1"] = max(0.2, min(4.5, c["k1"]))
            c["b"] = max(0.0, min(1.0, c["b"]))
            c["w_path"] = max(0.0, min(6.0, c["w_path"]))
            c["w_sym"] = max(0.0, min(6.0, c["w_sym"]))
            c["w_body"] = max(0.05, min(4.0, c["w_body"]))
            c["w_bigram"] = max(0.0, min(4.0, c["w_bigram"]))
        elif operator == "feature_toggle":
            tk = rng.choice(["split_ident", "use_bigram"])
            c[tk] = not c[tk]
            if tk == "use_bigram" and c[tk]:
                c["w_bigram"] = max(c["w_bigram"], round(rng.uniform(0.4, 2.0), 3))
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["use_bigram"] = False
            c["w_bigram"] = 0.0
            c["k1"] = 1.2
            c["b"] = 0.75
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            (1.0 if candidate["split_ident"] else 0.0)
            + (1.5 if candidate["use_bigram"] else 0.0)
            + 0.2 * abs(candidate["w_sym"] - 1.0)
            + 0.2 * abs(candidate["w_path"] - 1.0)
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        sym_bin = 0 if candidate["w_sym"] < 1.0 else (1 if candidate["w_sym"] < 2.5 else 2)
        tok_bin = (1 if candidate["split_ident"] else 0) + (2 if candidate["use_bigram"] else 0)
        return (sym_bin, tok_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        qs = _DEV_QS if fold_idx is None else [q for i, q in enumerate(_DEV_QS) if i % num_folds == fold_idx]
        return _score_queries(candidate, qs)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return _score_queries(candidate, _TEST_QS)
