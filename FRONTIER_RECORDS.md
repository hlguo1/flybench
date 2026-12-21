# `flybench` v3 Open-Ended Frontier Records

Discovered by the multi-core pure-stdlib island swarm (`python3 -m flybench.swarm`).
Every record is re-verified byte-for-byte / invariant-checked on both `dev` and unseen `test`.

| Task | Split | Best Test Score | Dev Score | Baseline Test | Strategy | Formula / Pipeline |
|---|---|---:|---:|---:|---|---|
| `online_binpack` | `meta_dev` | **`0.9604`** | `0.9711` | `0.8859` | `map_elites_raw` | `fill_ratio` |
| `byte_codec` | `meta_dev` | **`0.6917`** | `0.6574` | `0.5469` | `shinka_bandit` | `transpose(2) -> zlib(9)` |
| `chaos_forecast` | `meta_dev` | **`0.6989`** | `0.6960` | `0.5189` | `current_strategy` | `af=0.64, as=0.07 \| max(min((0.635 if cos_t > inv(vol) else (trend if -..., (x_t - ewma_s))` |
| `capset_priority` | `meta_holdout` | **`0.7452`** | `0.8366` | `0.6531` | `current_strategy` | `min(sym_diff, abs((-1.92 * c0)))` |
| `tsp_large` | `meta_holdout` | **`0.7740`** | `0.8532` | `0.6124` | `island_ga` | `start=0 \| pdiv(d_cent, (min(d_cent, d_cur) * d_cur))` |

## Notes
- **Unsaturatable ceilings:** `online_binpack` (L1/bins < 1.0), `byte_codec` (entropy-bounded < 1.0), `chaos_forecast` (noise σ=0.22), `capset_priority` (F₃⁵/F₃⁶/F₃⁷ 3-AP verified), `tsp_large` (Prim MST/tour < 1.0).
- Ledgers stored as append-only JSONL under `ledger/<task>.jsonl`.
