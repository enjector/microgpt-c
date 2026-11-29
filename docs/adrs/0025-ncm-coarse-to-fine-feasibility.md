# ADR-0025: A coarse-to-fine (NCM-style) generator is built as an opt-in module with its own checked backward, and evaluated on Sudoku under the sealed protocol

- **Status:** Accepted (2026-11-29, project owner: "approve ADR-0024, build it in microgpt-c"; this ADR was drafted as 0024 and renumbered, see below)
- **Date:** 2026-11-29
- **Deciders:** project owner
- **Numbering note:** ADRs 0001–0023 live on `feat/oql-tier1`, which is unmerged. This branch is cut from `main`, which has no `docs/adrs/`. This ADR was drafted and approved as **0024**. It was renumbered to **0025** on 2026-11-29 because a parallel session committed `feat/oql-tier1:docs/adrs/0024-rmsnorm-backward-fix.md` (commit `5037141`). Only the number changed. The format and process follow `feat/oql-tier1:docs/adrs/README.md`.

## Context

*Next-Concept Modeling* (NCM) works in two stages:
- **A tokeniser.** A multiscale residual VQ-VAE turns a sequence into K levels of discrete codes, from coarse to fine.
- **A generator.** A transformer predicts each level's codes all at once, conditioned on the reconstruction of the earlier levels. That gives K forward passes instead of L.

**Reported on 9×9 Sudoku:** 99.5%, 96.5% and 86.1% of boards solved at 40, 35 and 30 clues, with 12 forward passes (NFE), against 14.6%, 5.1% and 1.0% for a 25M-parameter AR model. (**Measured by the authors**; read in full, see [E22 §0](../../experiments/E22-ncm-coarse-to-fine-sudoku.md).)

Facts that force a decision:

1. **The core engine can't host it.** (**Verified in code** at `main` `80f5eba`.)
   - Attention is causal only (`microgpt.c:2226`).
   - Input is one token id per call (`forward_backward_one`, `forward_inference`).
   - There are no vector inputs, no block-diagonal masks and no batched multi-position outputs.
2. **The core RMSNorm backward is wrong on `main`.** It divides by `rms²` instead of `rms³` (`microgpt.c:1672`, `:1813`). *Update 2026-11-29:* fixed on `feat/oql-tier1` in commit `9344358` (ADR-0024 there), which isn't yet on `main`. This module carries its own correct RMSNorm either way.
   - **Measured** against finite differences in `organelles-c` (ADR-0002 there).
   - Any new comparison trained on it carries that defect.
3. **Compute is about two orders of magnitude below the paper's.** (*Unvalidated estimate*; mat-vec kernel **measured** at 41 GFLOP/s single-thread.)
   - A generator of about 0.8M parameters gets about 1.2M training examples in 8 CPU-hours.
   - That is about 2% of the paper's 51M examples, at about 3% of its 25M parameters.
4. **A model-free solver gets 100% on Sudoku.** Under ADR-0007, the question can only be about the generator architecture against other generators at equal budget, not about solving Sudoku.
5. **The paper doesn't isolate the hierarchy.** It runs no K=1 ablation and no Sudoku ablation, and the one trajectory shown gains 17 of its 81 cells at the last level. Whether coarse-to-fine matters, rather than plain bidirectional parallel prediction, is **unvalidated**.

## Decision

1. **Build NCM, if it is built, as an opt-in module.** `src/microgpt_ncm.{h,c}` plus `demos/ncm/sudoku/` will contain:
   - its own small bidirectional transformer, supporting a block-diagonal-plus-prefix mask, a causal mask and vector inputs;
   - the residual VQ tokeniser, with EMA codebooks, nested dropout and a straight-through estimator.

   `microgpt.{h,c}` is **not changed**. It stays C99 with zero dependencies, and uses `scalar_t`.
2. **Pin every hand-written backward with a central finite-difference test** in the same change that introduces it.
3. **Implement all four generators in that one module, from shared blocks:**
   - NCM (K = 12);
   - one-shot parallel (K1);
   - causal AR;
   - mask-predict (MP, T = 12).

   They are compared at equal parameters (±10%) and equal training examples, so the comparison is free of the engine confound and the RMSNorm defect.
4. **Evaluate with the Tier 1 sealed protocol** (as in ADR-0012 and ADR-0022), with hypotheses H1–H3 and the decision rules of E22 §4. The steps are:
   1. Subagent A writes the set blind.
   2. Subagent B verifies it.
   3. A script confirms zero overlap with training.
   4. A freeze commit carries the set's SHA-256 and the pre-stated comparisons.
   5. The set is run once.

   SOLVER and propagation-only baselines are reported beside every model number.
5. **Two gates come before the sealed set is spent:**
   - **G0, engineering:** the finite-difference checks pass, and the tokeniser reconstructs at least 99.5% of development grids exactly. (Amended from 100% on 2026-11-29, before the freeze, by the project owner. The best tokeniser reaches 99.60%; see E22 §4.6.)
   - **G1, learnability:** within 8 CPU-hours, at least one generator solves 20% or more of the 40-clue development boards.

   If G1 fails on 9×9, close E22 as "compute-bound at this scale", written up from the development data. (Amended 2026-11-29, before G1 finished, by the project owner. The first draft reran the protocol on 6×6 Sudoku with a fresh sealed set. See E22 §4.6.)

## Consequences

**Easier:**
- A non-autoregressive generator class becomes available to organelles, for constrained outputs such as boards, typed graphs or configurations, without touching the engine every demo depends on.
- The four-way comparison answers a question the paper leaves open: does the hierarchy matter, or only parallel bidirectional prediction?

**Harder:**
- There will be a second transformer implementation in the repository, about 700 lines of its own.
- Fixes to one won't reach the other automatically. The finite-difference tests are the guard.

**Ruled out:**
- Adding mask modes or vector inputs to `microgpt.c` for this experiment.
- Reporting any NCM Sudoku number as "MicroGPT-C solves Sudoku": the solver baseline is 100%.
- Tuning on the sealed set.

**Follow-up:**
- Approval of this ADR.
- Then commissioning sealed set #S1 (Subagent A writes it, Subagent B verifies it).
- Then G0, G1 and the freeze.
- A results ADR records the outcome and supersedes nothing.

## Evidence

**Read in full:**
- `docs/research/papers/NextConceptModeling/`: `main.tex`, every file in `sections/`, every file in `appendix/`. Line ranges are in E22 §0.
- `feat/oql-tier1:docs/adrs/{README,0000,0001,0007,0012,0022}.md`.
- `feat/oql-tier1:docs/reports/2026-11-24-tier1-codegen-interim-report.md`.

**Partly read:**
- `figs/sudoku_levels_hard.tex`: the step headers only.
- `src/microgpt.c`: lines 1650–1677 and 1809–1813, plus `grep` for causal and mask. This is not a full read.

**Not read:** the paper's PDF figures; S-FLM and FMLM+, the source of the Sudoku setup and the baseline numbers.

**Measured:** single-thread 128×512 mat-vec at 41.2 GFLOP/s on this machine.

## Alternatives considered

- **Extend the core engine** with attention-mask modes, vector inputs and multi-position outputs. Rejected:
  - it is invasive for a per-token, KV-cache engine;
  - it rebuilds every `microgpt_lib_<md5>` variant;
  - it would build on a known-wrong RMSNorm backward.
- **Build it in `organelles-c` instead.** That is the gated rebuild, with runtime geometry and a gradient-checked engine. **Viable, and possibly better.** It isn't chosen here because the request was MicroGPT-C. The owner may redirect, and the module's design carries over unchanged.
- **Use the existing 4×4 Sudoku demo.** Rejected as the primary task:
  - every method would probably saturate on 16 cells;
  - the demo fills one move at a time with a rule-checking judge, which ADR-0007 classes as the verifier acting as the policy.
- **Emulate NCM on the causal engine by serialising codes.** Rejected: it loses parallelism within a level, which is the property under test.
- **Run AR on the stock engine as the main baseline.** Rejected as primary, because it carries the RMSNorm defect and a different implementation. It is kept as an optional, labelled secondary.
- **Skip the tokeniser and predict digits directly.** That is the K1 baseline, kept as the key ablation.
