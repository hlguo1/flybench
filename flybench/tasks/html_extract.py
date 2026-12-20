"""Meta-Holdout Task 5: html_extract — boilerplate-free HTML-to-clean-text extractor."""

from __future__ import annotations

import random
import re
from html.parser import HTMLParser
from typing import Any

from flybench.tasks.base import BaseTask

_WORD_RE = re.compile(r"[a-z0-9]+")


class _BlockParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[tuple[str, str, int, int]] = []  # (tag, text, total_chars, link_chars)
        self._stack: list[str] = []
        self._cur_tag: str | None = None
        self._cur_parts: list[str] = []
        self._link_chars = 0

    def _flush(self) -> None:
        if self._cur_tag and self._cur_parts:
            txt = " ".join("".join(self._cur_parts).split())
            if txt:
                self.blocks.append((self._cur_tag, txt, len(txt), self._link_chars))
        self._cur_tag = None
        self._cur_parts = []
        self._link_chars = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._stack.append(tag)
        if tag in ("p", "h1", "h2", "li", "pre", "td", "nav", "footer", "aside"):
            self._flush()
            self._cur_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self._cur_tag:
            self._flush()
        if self._stack and self._stack[-1] == tag:
            self._stack.pop()

    def handle_data(self, data: str) -> None:
        if "script" in self._stack or "style" in self._stack:
            return
        if self._cur_tag is None and data.strip():
            self._cur_tag = self._stack[-1] if self._stack else "p"
        if self._cur_tag:
            self._cur_parts.append(data)
            if "a" in self._stack:
                self._link_chars += len(data.strip())


def _parse_pages(pages: list[tuple[str, str]]) -> list[tuple[list[tuple[str, str, int, int]], set[str]]]:
    parsed = []
    for html, gold in pages:
        p = _BlockParser()
        p.feed(html)
        p._flush()
        parsed.append((p.blocks, set(_WORD_RE.findall(gold.lower()))))
    return parsed


def _build_pages() -> tuple[list[tuple[list[tuple[str, str, int, int]], set[str]]], list[tuple[list[tuple[str, str, int, int]], set[str]]]]:
    dev_raw = [
        (
            "<html><script>var ads=1;</script><nav><a>Home</a> <a>Docs</a> <a>Pricing</a> <a>Login</a></nav>"
            "<h1>Fast CPU Search</h1><p>Running experiments in two seconds lets developers test hundreds of ideas overnight without renting cloud GPUs.</p>"
            "<pre>python3 -m flybench.meta_eval --strict</pre>"
            "<footer><a>Privacy</a> <a>Terms</a> <a>Status</a> copyright 2026</footer></html>",
            "Fast CPU Search Running experiments in two seconds lets developers test hundreds of ideas overnight without renting cloud GPUs python3 m flybench meta_eval strict",
        ),
        (
            "<html><aside><a>Sponsor</a> <a>Newsletter</a> <a>Podcast</a></aside>"
            "<h2>Evaluating Guardrails</h2><p>Strict disjoint templates prevent keyword overfitting and reveal whether normalization generalizes across unseen attacks.</p>"
            "<p>False positive rate matters as much as recall when teams deploy scanners on real engineering chats.</p>"
            "<nav><a>Prev</a> <a>Next</a> <a>Share</a></nav></html>",
            "Evaluating Guardrails Strict disjoint templates prevent keyword overfitting and reveal whether normalization generalizes across unseen attacks False positive rate matters as much as recall when teams deploy scanners on real engineering chats",
        ),
        (
            "<html><style>.x{color:red}</style><nav><a>Menu</a> <a>Search</a> <a>Account</a></nav>"
            "<h1>Lossless Coding</h1><p>Byte-exact roundtrip assertions ensure compression experiments never corrupt user archives while chasing higher savings ratios.</p>"
            "<td>latency_p95 0.7ms</td>"
            "<footer><a>About</a> <a>Careers</a> <a>Help</a></footer></html>",
            "Lossless Coding Byte exact roundtrip assertions ensure compression experiments never corrupt user archives while chasing higher savings ratios latency_p95 0 7ms",
        ),
        (
            "<html><nav><a>Top</a> <a>New</a> <a>Ask</a> <a>Jobs</a></nav>"
            "<p>Short cookie banner accept reject settings</p>"
            "<h2>Bandit Search</h2><p>UCB1 operator selection allocates trials toward productive mutations while preserving exploration of structural jumps.</p>"
            "<pre>ucb = mean + c * sqrt(log(t) / n)</pre>"
            "<aside><a>Related1</a> <a>Related2</a> <a>Related3</a></aside></html>",
            "Bandit Search UCB1 operator selection allocates trials toward productive mutations while preserving exploration of structural jumps ucb mean c sqrt log t n",
        ),
        (
            "<html><nav><a>Blog</a> <a>Guides</a> <a>Forum</a></nav>"
            "<h1>Quality Diversity</h1><p>MAP-Elites archives maintain distinct high-performing strategies across behavior bins so crossover combines complementary ideas.</p>"
            "<p>Greedy single-lineage search gets trapped quickly in noisy optimization landscapes.</p>"
            "<footer><a>RSS</a> <a>Twitter</a> <a>GitHub</a></footer></html>",
            "Quality Diversity MAP Elites archives maintain distinct high performing strategies across behavior bins so crossover combines complementary ideas Greedy single lineage search gets trapped quickly in noisy optimization landscapes",
        ),
        (
            "<html><script>track()</script><aside><a>Promo</a> <a>Deals</a> <a>Subscribe</a></aside>"
            "<h2>Holdout Checks</h2><p>Unseen benchmark tasks detect whether a meta-optimizer truly learned general search principles instead of memorizing dev quirks.</p>"
            "<footer><a>Legal</a> <a>Contact</a> <a>Sitemap</a></footer></html>",
            "Holdout Checks Unseen benchmark tasks detect whether a meta optimizer truly learned general search principles instead of memorizing dev quirks",
        ),
    ]
    test_raw = [
        (
            "<html><nav><a>Docs</a> <a>API</a> <a>CLI</a> <a>Sign in</a></nav>"
            "<p>Enable cookies to personalize your reading experience across tabs.</p>"
            "<h1>DAG Scheduling</h1><p>Critical-path weighting prioritizes tasks that block long downstream chains across heterogeneous worker machines.</p>"
            "<pre>makespan = max(finish_time)</pre>"
            "<footer><a>Cookies</a> <a>Security</a> Copyright Acme Labs 2026</footer></html>",
            "DAG Scheduling Critical path weighting prioritizes tasks that block long downstream chains across heterogeneous worker machines makespan max finish_time",
        ),
        (
            "<html><aside><a>Buy Now</a> <a>Compare</a> Subscribe for daily product tips</aside>"
            "<h2>Symbolic Regression</h2><p>High-degree polynomials fit noisy samples inside the training range yet diverge wildly during out-of-range extrapolation.</p>"
            "<p>Fold cross-validation combined with parsimony selects compact equations that capture the underlying physics.</p>"
            "<footer><a>Store</a> <a>Terms</a> All rights reserved worldwide</footer></html>",
            "Symbolic Regression High degree polynomials fit noisy samples inside the training range yet diverge wildly during out of range extrapolation Fold cross validation combined with parsimony selects compact equations that capture the underlying physics",
        ),
        (
            "<html><style>body{margin:0}</style><nav><a>Index</a> <a>Archive</a> Browse all categories</nav>"
            "<h1>Code Retrieval</h1><p>Splitting camelCase and snake_case identifiers dramatically boosts lexical match quality for natural language bug queries.</p>"
            "<td>mrr_at_5 0.91</td>"
            "<nav><a>Older</a> <a>Newer</a> Navigation bar</nav></html>",
            "Code Retrieval Splitting camelCase and snake_case identifiers dramatically boosts lexical match quality for natural language bug queries mrr_at_5 0 91",
        ),
        (
            "<html><script>analytics();</script><aside><a>Ad</a> <a>Click</a> Sponsored partner showcase</aside>"
            "<h2>Open Source CI</h2><p>Automated leaderboard checks verify contributor pull requests reproducibly in seconds without specialized GPU hardware.</p>"
            "<footer><a>License</a> <a>Privacy</a> Terms of service apply</footer></html>",
            "Open Source CI Automated leaderboard checks verify contributor pull requests reproducibly in seconds without specialized GPU hardware",
        ),
    ]
    return _parse_pages(dev_raw), _parse_pages(test_raw)


_DEV_PAGES, _TEST_PAGES = _build_pages()


def _score_pages(cand: dict[str, Any], pages: list[tuple[list[tuple[str, str, int, int]], set[str]]]) -> float:
    f1s = []
    min_len = int(cand["min_len"])
    link_cap = float(cand["link_cap"])
    p_bonus = float(cand["p_bonus"])
    h_bonus = float(cand["h_bonus"])
    nav_pen = float(cand["nav_pen"])
    code_keep = bool(cand["code_keep"])
    table_keep = bool(cand["table_keep"])
    thresh = float(cand["thresh"])

    for blocks, gold in pages:
        pred_words: set[str] = set()
        for tag, txt, total_c, link_c in blocks:
            ld = link_c / max(1, total_c)
            if ld > link_cap:
                continue
            sc = 0.0
            if tag == "p":
                sc += p_bonus
            elif tag in ("h1", "h2"):
                sc += h_bonus
            elif tag in ("nav", "footer", "aside"):
                sc -= nav_pen
            elif tag == "pre" and code_keep:
                sc += 1.2
            elif tag == "td" and table_keep:
                sc += 1.0
            if total_c >= min_len:
                sc += 0.6
            if sc >= thresh:
                pred_words.update(_WORD_RE.findall(txt.lower()))
        if not pred_words or not gold:
            f1s.append(0.0)
        else:
            inter = len(pred_words & gold)
            prec = inter / len(pred_words)
            rec = inter / len(gold)
            f1s.append(2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / max(1, len(f1s))


class HtmlExtractTask(BaseTask):
    name = "html_extract"
    split = "meta_holdout"

    def baseline_candidate(self) -> dict[str, Any]:
        return {
            "min_len": 8,
            "link_cap": 0.95,
            "p_bonus": 0.5,
            "h_bonus": 0.1,
            "nav_pen": 0.0,
            "code_keep": False,
            "table_keep": False,
            "thresh": 0.4,
        }

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return {
            "min_len": rng.choice([5, 10, 20, 35, 50, 70]),
            "link_cap": round(rng.uniform(0.1, 0.95), 3),
            "p_bonus": round(rng.uniform(0.0, 2.0), 3),
            "h_bonus": round(rng.uniform(0.0, 2.0), 3),
            "nav_pen": round(rng.uniform(0.0, 2.5), 3),
            "code_keep": rng.choice([True, False]),
            "table_keep": rng.choice([True, False]),
            "thresh": round(rng.uniform(0.2, 1.5), 3),
        }

    def operators(self) -> list[str]:
        return ["local_tweak", "feature_toggle", "structural_jump", "prune_simplify"]

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        c = dict(candidate)
        if operator == "local_tweak":
            for k in rng.sample(["min_len", "link_cap", "p_bonus", "h_bonus", "nav_pen", "thresh"], k=2):
                if k == "min_len":
                    c[k] = max(4, min(90, int(c[k] + rng.choice([-12, -6, 6, 12]))))
                elif k == "link_cap":
                    c[k] = round(max(0.05, min(1.0, c[k] + rng.gauss(0.0, 0.15))), 3)
                else:
                    c[k] = round(max(0.0, min(3.0, c[k] + rng.gauss(0.0, 0.35))), 3)
        elif operator == "feature_toggle":
            tk = rng.choice(["code_keep", "table_keep"])
            c[tk] = not c[tk]
        elif operator == "structural_jump":
            c = self.random_candidate(rng)
        elif operator == "prune_simplify":
            c["nav_pen"] = round(max(c["nav_pen"], 1.5), 3)
            c["link_cap"] = round(min(c["link_cap"], 0.4), 3)
        return c

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}

    def complexity(self, candidate: dict[str, Any]) -> float:
        return (
            (1.0 if candidate["code_keep"] else 0.0)
            + (1.0 if candidate["table_keep"] else 0.0)
            + 0.3 * candidate["nav_pen"]
        )

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        ld_bin = 0 if candidate["link_cap"] < 0.35 else (1 if candidate["link_cap"] < 0.7 else 2)
        keep_bin = (1 if candidate["code_keep"] else 0) + (2 if candidate["table_keep"] else 0)
        return (ld_bin, keep_bin)

    def evaluate_dev(self, candidate: dict[str, Any], fold_idx: int | None = None, num_folds: int = 3) -> float:
        pages = _DEV_PAGES if fold_idx is None else [p for i, p in enumerate(_DEV_PAGES) if i % num_folds == fold_idx]
        return _score_pages(candidate, pages)

    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        return _score_pages(candidate, _TEST_PAGES)
