# ADR-0026: At about 0.8M parameters, coarse-to-fine (NCM) loses to plain mask-predict on Sudoku; E22 stops under its pre-registered rule

- **Status:** Accepted (2026-11-30, project owner: "approve ADR-0026 and push the branch")
- **Date:** 2026-11-30
- **Deciders:** project owner
- **Relates to:** ADR-0025 (the decision to build and evaluate this), E22, freeze commit `f22e81b`. It supersedes nothing.

## Context

ADR-0025 built an opt-in coarse-to-fine generator (`src/microgpt_ncm.{h,c}`) and pre-registered a four-way comparison on 9×9 Sudoku. The four generators are the same network, trained on the same 1.92M examples:
- **NCM:** residual-VQ codes, 12 levels, 12 forward passes;
- **K1:** one-shot parallel, 1 pass;
- **MP:** mask-predict, 12 passes;
- **AR:** autoregressive, 81 passes.

Both gates passed before the sealed set was used:
- **G0:** 18 finite-difference checks pass, and the tokeniser reconstructs 99.60% of development grids, against an amended threshold of ≥ 99.5%;
- **G1:** MP solved 74.0% of the 40-clue development boards, against a threshold of 20%.

The sealed set S1 has 900 boards: 300 each at 40, 35 and 30 clues, with unique solutions. It was written blind by Subagent A, verified by Subagent B, and has zero overlap with the 2M training grids. It was frozen in `f22e81b` (SHA-256 `20bb08d3…a5a2`) and run once on 2026-11-30. The hashes of all checkpoints and of the sealed file were checked by the run script.

## Result (sealed, single run)

The table shows exact full-board solves from the raw greedy decode.

| | NFE | 40 clues | 35 clues | 30 clues (primary) |
|---|---|---|---|---|
| NCM | 12 | 49.7% | 11.7% | 0.0% |
| K1 | 1 | 0.7% | 0.0% | 0.0% |
| **MP** | 12 | **77.3%** | **62.0%** | **33.0%** |
| AR | 81 | 43.7% | 12.7% | 2.0% |
| *PROP (model-free)* | — | 100% | 98.0% | 81.0% |
| *SOLVER (model-free)* | — | 100% | 100% | 100% |

**Pre-registered hypotheses** (30-clue bin, exact two-sided McNemar, α = 0.05):

| Hypothesis | Difference | Discordant boards | p | Outcome |
|---|---|---|---|---|
| H1: NCM > AR | −2.0 points | NCM-only 0, AR-only 6 | 0.031 | **Not supported.** AR is better, significantly. |
| H2: NCM > K1 by ≥ 5 points | 0.0 points | 0, 0 | 1 | **Not supported.** Both are at the floor. |
| H3: NCM > MP | −33.0 points | 0, 99 | 3e-30 | **Not supported.** MP is far better. |

**Secondary results (descriptive, pre-registered in E22 §4.4):**
- **NCM vs K1 on the easier bins.** NCM solves 147 boards to K1's 0 on 40 clues, and 35 to 0 on 35 clues (both p < 1e-10). So coarse-to-fine iteration beats one-shot prediction when the bin isn't at the floor. H2 failed because it was stated on a bin where both models solve nothing, not because NCM equals K1.
- **NCM vs AR on the easier bins:** +6.0 points on 40 clues (p = 0.089) and −1.0 on 35 (p = 0.80). NCM ties AR with 12 passes instead of 81, at about a tenth of AR's decode time (128 ms against 1,240 ms per board).
- **Oracle@16** (best of 16 samples at temperature 1, counting a board if any valid solution appears; solutions are unique):

  | | 40 clues | 35 clues | 30 clues |
  |---|---|---|---|
  | MP | 96.0% | 84.7% | 62.3% |
  | NCM | 79.0% | 36.7% | 5.7% |
  | K1 | 2.7% | 0.0% | 0.0% |

- **Clamped decode** (given clues overwritten): within 0.3 points of the raw decode for every variant.
- **NCM's per-level trajectory** on 40 clues, in mean cells correct: 8.8, 10.1, 11.9, 12.0, 11.7, 16.0, 19.3, 26.4, 41.6, 60.4, 69.9, 78.5. The late-dominance ratio, as operationalised at the freeze, is 0.11 in every bin.
  - **Levels 1–5 add essentially nothing.** That is consistent with the analytic result that ℓ = 1 and ℓ = 9 are constant across valid grids (E22 §3.1 item 1).
  - **Most cells are decided at levels 8–11.**
- **The tokeniser reconstructs 893/900 (99.22%) of the sealed solutions exactly.** That is below the 99.5% G0 threshold measured on development grids. It caps NCM at 99.2%, far above anything NCM reached, so it doesn't affect any comparison above.
- **Development predicted the sealed result well.** Every sealed solve rate is within 6 points of its development counterpart, and the orderings are identical. That includes the expectation written into the freeze record: H1 and H2 limited by the floor, and H3 reversed.

## Decision

1. **Apply the pre-registered rule for "H1 fails"** (E22 §4.5): *the paper's ordering doesn't reproduce at about 1M parameters.* Record the negative, keep `microgpt_ncm` as an instrument only, and stop E22. No 6×6 rerun (dropped by amendment, E22 §4.6).
2. **State the finding as the data supports it.** At 0.8M parameters and 1.92M examples, iterative unmasking in digit space (MP) beats coarse-to-fine generation in residual-VQ code space (NCM) at equal NFE, in every difficulty bin, by 28–50 points. The hierarchy beats one-shot prediction, but it is the weaker way to spend 12 passes. This is a bounded negative on the paper's Sudoku claim at roughly 1/30 of its parameters and 1/27 of its examples. It doesn't test the paper's scale.
3. **No model-based number here is a Sudoku capability claim.** Under ADR-0007, constraint propagation alone solves 81–100% and the solver 100%. Every model is below propagation in every bin.
4. **The sealed set S1 is spent.** It is committed under `experiments/E22-data/` alongside this ADR, with its run outputs.

## Consequences

**Easier:**
- `microgpt_ncm` remains as a tested instrument: a bidirectional transformer with arbitrary masks, vector inputs and a finite-difference-checked backward. If a non-autoregressive organelle is ever wanted for constrained outputs, **MP is the variant to start from**, not NCM.
- **The clue-copy finding is reusable** (E22 §3.1 item 3). Without a direct path from prefix cell to target cell, a small bidirectional model sits at the ln 9 stationary point indefinitely.

**Harder:** nothing new. The module is opt-in and the core engine is unchanged.

**Ruled out:**
- Claiming NCM-style generation helps microgpt-c-scale models on structured outputs without new evidence.
- Re-running S1. It is spent.

## Evidence

- **Freeze:** commit `f22e81b`, E22 §5.1 (hashes, commands, operational definitions).
- **Sealed outputs**, committed under `experiments/E22-data/sealed_results/`:
  - `analysis.txt` (the output of the frozen `e22_analyse.py`);
  - per-variant logs and per-board TSVs;
  - `baseline.log` and `tok_eval.log`.
- **Development, G1 and the sweeps:** E22 §3.1. Logs are in `~/dev/projects.github/microgpt-c-ncm-artifacts/` and not committed.
- **Not read:** the paper's PDF figures; S-FLM and FMLM+ (E22 §0).
