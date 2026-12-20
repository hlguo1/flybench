# flybench

The **fruit-fly CPU benchmark suite & meta-RSI lab** for evolving self-improving search algorithms in ~3–5 seconds on a MacBook Air.

Why? Most AI autoresearch runs take minutes per experiment on a GPU, making it prohibitively expensive to study the **search loop itself** (idea diversity, MAP-Elites, UCB bandits, anti-overfitting CV gates, novelty restarts). `flybench` shrinks 6 real optimization tasks to pure Python stdlib so an entire 6-task × 3-seed meta-evaluation finishes in **~5 seconds**.

## The 6 Fruit-Fly Tasks
**Meta-Dev (4 tasks — optimize `flybench/search_strategy.py` against these):**
1. **`prompt_guard`** — micro prompt-injection/secret classifier weights & toggles (hard benign distractors)
2. **`micro_compress`** — real lossless delta/RLE/dict/zlib pipeline (**asserts byte-exact roundtrip decompression**)
3. **`code_retrieve`** — local codebase BM25 + camel/snake identifier splitting ranker with overlapping distractors
4. **`symbolic_law`** — ridge symbolic regression with noisy dev points & out-of-range test extrapolation (severe overfitting trap!)

**Meta-Holdout (2 unseen tasks — audit true meta-generalization):**
5. **`html_extract`** — boilerplate-free HTML-to-clean-text extractor (`HTMLParser`, unseen page layouts)
6. **`job_schedule`** — heterogeneous parallel-machine DAG scheduler (**asserts full precedence validity**)

## Quickstart

```bash
git clone https://github.com/hlguo1/flybench.git
cd flybench

# Zero external dependencies — runs in ~5 seconds!
python3 -m unittest discover -s tests -v
python3 -m flybench.meta_eval --strict --compare
```

## Round-1 Results (`v0_greedy_karpathy` → `e6_smooth_noise_cv_qd`)

| Strategy | Meta-Dev Gain (4) | Meta-Holdout Gain (2) | Overall Gain | Mean Overfit Gap ↓ | Diversity | Time |
|---|---:|---:|---:|---:|---:|---:|
| `random_search` | `+0.5996` | `+0.8192` | `+0.6728` | `+0.1557` | `12.06` | `7.38s` |
| `v0_greedy_karpathy` | `+0.5696` | **`+0.8495`** | `+0.6629` | `+0.1701` | `9.39` | `2.96s` |
| **`e6_smooth_noise_cv_qd`** | **`+0.6831`** | `+0.7806` | **`+0.7156`** | **`+0.1119`** | **`12.00`** | `5.05s` |

### Per-Task Highlights (`greedy_karpathy` → `e6_smooth_noise_cv_qd`)
- **`prompt_guard`:** test `0.789` → **`0.942`** (overfit gap `+0.1206` → **`-0.0460`**)
- **`symbolic_law`:** out-of-range test `0.104` → **`0.314`** (**3× higher**, gap `+0.8079` → **`+0.5881`**)
- **`micro_compress`:** lossless savings `0.879` → **`0.885`**
- **`code_retrieve`:** `1.000` → `0.974` (baseline `0.302`)

See `LEADERBOARD.md` and `results.tsv` for all 6 experiments including honest discards (`exp01`, `exp04`, `exp05`) and the Round-2 meta-holdout challenge.

## Repository Layout
- `flybench/search_strategy.py` — **THE ONE MUTABLE META-RSI FILE**
- `flybench/meta_eval.py` — frozen AST-guarded meta-evaluator (`--compare`, `--strict`, `--json`)
- `flybench/tasks/` — 6 frozen deterministic CPU tasks (`base.py` enforces exact `budget_evals=60.0`)
- `PROGRAM.md` — autonomous meta-RSI instructions
- `LEADERBOARD.md` / `results.tsv` — tracked progression table & experiment log

## Keep Meta-Evolving Overnight
Point any coding agent at `PROGRAM.md`:
> "Read `PROGRAM.md` and run 10 keep-or-revert experiments editing only `flybench/search_strategy.py` to beat `e6_smooth_noise_cv_qd` (`meta_dev_gain > +0.6831`) while also lifting `meta_holdout_gain` above `+0.85`."

## License
MIT
