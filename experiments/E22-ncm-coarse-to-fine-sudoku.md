# E22 — Is a small coarse-to-fine generator (residual VQ codes + level-parallel transformer) feasible in MicroGPT-C? Sudoku first

**Status:** 🔴 **Closed: bounded negative (sealed, 2026-11-30).** H1, H2 and H3 are all not supported. At about 0.8M parameters and 1.92M examples, mask-predict beats NCM at equal NFE in every bin. NCM beats one-shot K1 on the easier bins and ties AR. Results: [ADR-0026](../docs/adrs/0026-ncm-sudoku-sealed-results.md), §7. Built under [ADR-0025](../docs/adrs/0025-ncm-coarse-to-fine-feasibility.md) (Accepted).

**Origin:** *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation* (Kumbong, Khare et al., Stanford / Together AI), LaTeX source at `docs/research/papers/NextConceptModeling/` — present in the primary checkout but **untracked**, not on `main` and not in this worktree.

**Short answer.** Yes, at a scale about two orders of magnitude below the paper. But it can't be built on the core engine as it stands. It needs a separate opt-in module, `microgpt_ncm.{h,c}`, with its own small bidirectional transformer and a backward pass checked against finite differences. Whether a model of ≤1M parameters learns 9×9 Sudoku within a CPU budget at all is the main unknown. A development-only gate (G1, §4.6) decides that before any sealed set is used.

---

## 0. Reading log (per `CLAUDE.md` research discipline)

**Read in full** (all paths under `docs/research/papers/NextConceptModeling/`):

| File | Lines |
|---|---|
| `main.tex` | 1–208 |
| `macros.tex` | 1–53 |
| `sections/abstract.tex` | 1–2 |
| `sections/intro.tex` | 1–113 |
| `sections/related.tex` | 1–55 |
| `sections/method.tex` | 1–209 |
| `sections/results.tex` | 1–366 |
| `sections/conc.tex` | 1–21 |
| `sections/ack.tex` | 1–8 |
| `appendix/theory.tex` | 1–105 |
| `appendix/datasets.tex` | 1–32 |
| `appendix/architecture.tex` | 1–126 |
| `appendix/baselines.tex` | 1–48 |
| `appendix/extended_results.tex` | 1–100 |
| `appendix/ablations.tex` | 1–274 |
| `appendix/analysis.tex` | 1–71 |
| `appendix/hierarchy.tex` | 1–12 |
| `appendix/limit-impacts.tex` | 1–15 |
| `appendix/story_{continuation,composition,perturbation}.tex` | 1–10 each |
| `appendix/translation_trajectory.tex` | 1–47 |
| `appendix/samples.tex` | 1–226 |
| `appendix/samples_owt.tex` | 1–71 |

**Partly read:**
- `figs/sudoku_levels_hard.tex` (1,930 lines of TikZ). Lines 1–40 and 1880–1930 were read, plus every per-step header (code count and cells correct), extracted with `grep`. The per-cell digit nodes were not read.
- `figs/architecture.tex`, `figs/teaser.tex`. Only the text labels were extracted.

**Not read:**
- The other `figs/*.tex` files: story samples, palette, logo.
- `main.bib`.
- All PDF figures: the ablation curves, schedule shapes, utilisation plots and scaling plots.

Claims below that depend on a PDF figure say so.

**Project documents read in full, for the evaluation protocol** (paths are in the `microgpt-c-port` worktree, branch `feat/oql-tier1`):

| File | Lines |
|---|---|
| `docs/adrs/README.md` | 1–46 |
| `docs/adrs/0000-template.md` | 1–25 |
| `docs/adrs/0001-record-architecture-decisions.md` | 1–33 |
| `docs/adrs/0007-parity-and-model-free-baselines.md` | 1–65 |
| `docs/adrs/0012-blind-lexicon-and-beam-in-pool.md` | 1–87 |
| `docs/adrs/0022-example-driven-search-sealed.md` | 1–76 |
| `docs/reports/2026-11-24-tier1-codegen-interim-report.md` | 1–142 |

**Engine code read** (`main` at `80f5eba`):
- `src/microgpt.c`:
  - lines 1650–1677, `rmsnorm_bwd`;
  - lines 1809–1813, a second RMSNorm-backward copy;
  - the header comment block, lines 54–66;
  - `grep` for causal, mask and encoder.
- `src/microgpt.h`: the public function list, by `grep`.
- `demos/character-level/sudoku/README.md`: the first 80 lines.

The engine claims in §2.1 rest only on these reads. This is **not** a full read of `microgpt.c`.

---

## 1. What the paper claims, and what it leaves out

### 1.1 Method (`sections/method.tex`)

**Stage 1: tokeniser.** A multiscale residual VQ-VAE.
- An encoder maps the L tokens to `z ∈ R^{L×d}`. For every dataset the encoder has **zero transformer blocks**: it is the token embedding (`appendix/architecture.tex`, tokeniser table).
- For each level k = 1..K:
  - the residual is downsampled to ℓ_k vectors and each is snapped to the nearest entry of codebook V_k;
  - a reconstruction operator R_k maps the chosen entries back to length L;
  - the result is added to the cumulative reconstruction ẑ^(k).
- The lengths grow: ℓ_1 < … < ℓ_K = L.
- A decoder (1 to 4 transformer blocks) maps ẑ^(K) to per-position token distributions.
- **Training:**
  - reconstruction cross-entropy, plus commitment and quantisation MSE, with a straight-through estimator;
  - EMA codebooks;
  - **nested dropout**: only the first k levels are kept, for a sampled cutoff k.

**Stage 2: generator.** The tokeniser is frozen.
- `p(r_1..K) = Π_k Π_i p(r_k^i | ẑ^(k−1))`: levels are generated in order, and the codes within a level are sampled **independently, in one forward pass**.
- **Input** for level k is ẑ^(k−1), resized to ℓ_k positions and projected to the hidden width.
- **Attention is block-diagonal:** each level's block attends only to itself and to the prompt prefix. In the ablation table this beats block-causal and sliding-window (TinyStories PPL 15.41 vs 19.63 and 17.84).
- **Conditioning corruption:** some input codes are replaced with random codes from the same codebook, at a linearly decreasing rate per level. This is what makes the model robust to errors from earlier levels. "Moderate corruption greatly improves generation quality" (the PDF figure was not read).
- **Loss weight** is w_k ∝ ℓ_k^−α. The choice of α hardly matters for perplexity at α ≤ 1.
- `appendix/theory.tex` shows that the objective is an ELBO under a point-mass posterior.

### 1.2 Sudoku specifics

| Setting | Value | Source |
|---|---|---|
| L | 89 | `appendix/datasets.tex` |
| Text vocabulary | 12 | tokeniser table |
| K | 12 levels | tokeniser table |
| Codebook size | **16 per level** | tokeniser table |
| d | 256 | tokeniser table |
| Tokeniser | 0 encoder blocks, 1 decoder block, 14.9M parameters, 10k updates × batch 1,024 | tokeniser table |
| Generator | 25.46M parameters, 8 blocks, width 512, prefix 91, 50k updates × batch 1,024 (≈ 51M training examples) | generator table |
| Level schedule | 1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 89 | `figs/sudoku_levels_hard.tex` step headers |

- **Inferred, not stated:** 89 = 81 cells + 8 row separators.
- **Headline result** (`results.tex`, reasoning table):

  | Method | Easy (40 clues) | Medium (35) | Hard (30) | NFE |
  |---|---|---|---|---|
  | **NCM** | **99.5%** | **96.5%** | **86.1%** | **12** |
  | FMLM+ | 97.7% | 92.8% | 81.3% | 16 |
  | DUO | 96.3% | 84.7% | 58.4% | — |
  | AR, greedy (25M) | 14.6% | 5.1% | 1.0% | 128 |

- **Tokeniser reconstruction on Sudoku:** 100% at every difficulty.

### 1.3 Gaps and caveats that bear on reproduction

These are observations from the text read, not criticisms.

1. **`Down_k` and `R_k` are never specified.** The text only says "downsampled" and "resize". These are free design choices for us.
2. **No Sudoku training-set size, generator, or test-set size is given.** The setup is deferred to S-FLM (Deschenaux et al.), which was not read.
3. **Baseline numbers are copied, not re-run.** "Baseline results: Agarwal et al." The very weak AR figures (1.0% hard, at 25M parameters and 128 NFE) come from another paper's setup.
4. **Single seed** ("All experiments employed seed 42"). No variance is reported.
5. **No ablation on Sudoku, and no K=1 ablation anywhere.** The level-count ablation is K ∈ {4, 8, 16, 32}, on TinyStories only. So the paper never isolates whether the *hierarchy* matters for Sudoku, as opposed to *bidirectional, all-positions-at-once prediction from the clues*.
6. **The one Sudoku trajectory shown is late-dominated.** Cells correct after each step were:

   | Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | Cells correct (of 81) | 16 | 15 | 16 | 21 | 19 | 25 | 28 | 44 | 55 | 62 | 64 | **81** |

   - Through step 7, fewer cells are right than there are clues (30).
   - The last level, which has a full code per cell from a 16-entry codebook, is enough to encode the digit outright.
   - The text says "later levels correct earlier partial solutions". One sample also fits a weaker reading: the final level does most of the solving.

   §4 measures this directly.

---

## 2. Feasibility in MicroGPT-C

### 2.1 Engine gap (`main` @ `80f5eba`)

| NCM needs | Core engine has | Gap |
|---|---|---|
| Bidirectional / block-diagonal attention | Causal only ("Causal masking: the model only attends to positions ≤ current", `microgpt.c:2226`) | **Missing** |
| Continuous input vectors (resized ẑ, projected) | Token-id input only: `forward_backward_one(model, token_id, …)`, `forward_inference(model, token_id, pos_id, …)` | **Missing** |
| All ℓ_k outputs from one forward pass | One token per call, with a KV cache | **Missing** (it could be emulated, but at ℓ_k× the cost and with causal leakage) |
| VQ-VAE: codebooks with EMA, straight-through, nested dropout, a decoder block | None | **Missing** |
| A correct RMSNorm backward | `rmsnorm_bwd` divides by `d·rms²` (`microgpt.c:1672`, and again at `:1813`). The correct form is `rms³`: see the memory note and `organelles-c` ADR-0002. | **Known defect** |
| Compile-time model shapes | `#define` per demo | Fine for a new module that owns its own shapes |

**Conclusion:**
- Building NCM *inside* the core would mean adding attention-mask modes, vector inputs and batched multi-position outputs to a per-token, KV-cache engine that carries a known wrong gradient.
- That is invasive, and it would rebuild every `microgpt_lib_<md5>` variant.
- The feasible route is an **orthogonal opt-in module**, like `microgpt_pipeline.{h,c}`. It would own a small bidirectional transformer and the RVQ tokeniser, and every hand-written backward would be pinned by finite-difference tests.

**Size estimate** (*unvalidated*), about **2,000–2,500 lines of C99** with zero dependencies:
- tokeniser: about 600;
- masked transformer, forward and backward: about 700;
- training, data generation, solver and evaluation: about 500;
- finite-difference and unit tests: about 300.

### 2.2 Compute

**Measured on this machine:** a single-thread vectorised mat-vec at 128×512 runs at **41 GFLOP/s** (`-O3 -march=native -ffast-math`; 8 performance cores).

**Assumed, unvalidated:**
- end-to-end training efficiency of about 25%, giving about 10 GFLOP/s per thread and about 80 GFLOP/s on 8 threads.

**Proposed generator:**
- d = 128, 4 layers, 4 heads, MLP 512: about **0.8M parameters**.
- **Positions per example:** 81 (clue prefix) + Σℓ_k. The paper's schedule rescaled to 81 cells is 1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 81, so Σℓ_k = 314. That gives about 395 positions in all.
- **Training cost:** about 6 · 0.8M · 395 ≈ **1.9 GFLOP per example**.

**What that buys:**
- about 40 examples/s, which is about **150k per hour**, or about **1.2M examples in 8 CPU-hours**;
- against the paper's about 51M examples at 25M parameters, that is **about 2% of the examples and about 3% of the parameters**;
- the tokeniser (d = 64, 1 decoder block, 81 positions) is cheap by comparison.

**The risk is learnability, not engineering.** At 2% of the data and 3% of the parameters, it's unknown whether *any* of the generator variants solves 9×9 boards. That is why gate G1 (§4.6) exists, and why a 6×6 fallback is pre-registered.

### 2.3 The model-free baseline makes this a generator question, not a solver question

Under ADR-0007 (`feat/oql-tier1:docs/adrs/0007-parity-and-model-free-baselines.md`), any gain must be compared with what the verifier and scaffolding do alone.
- For Sudoku, a deterministic propagation-plus-backtracking solver gets **100%** by construction, in microseconds.
- So E22 can't claim that NCM is a good Sudoku solver for MicroGPT-C.

The question it can answer is:

> **At equal tiny parameter and data budgets, on an output that must satisfy global constraints, does coarse-to-fine level-parallel generation beat (a) left-to-right AR and (b) one-shot parallel prediction with no hierarchy?**

This is the architectural claim the paper makes ("well suited to tasks that require global planning"). It's also the one MicroGPT-C's organelles would inherit, as a generator class for constrained outputs such as typed graphs, boards and configurations.

The solver's 100% and a **propagation-only** baseline (naked and hidden singles, no search) are reported next to the models. The propagation-only baseline shows how much of each difficulty bin is solvable by purely local inference, which is roughly what one parallel pass can imitate.

---

## 3. Design of the small version

**Task.** 9×9 Sudoku, with the paper's difficulty bins: exactly 40, 35 and 30 clues, unique solution. The sequence is 81 cells in row-major order, with no separators.
- Prefix: 81 tokens over 10 symbols (blank and the digits 1–9).
- Target: 81 tokens over the digits 1–9.

**Tokeniser:**
- **Encoder:** a digit embedding only, d = 64 (the paper's encoder has 0 blocks).
- **Levels:** K = 12, with ℓ = 1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 81. Each codebook has 16 entries and uses EMA with decay 0.99.
- **`Down_k`:** 1-D area averaging over the row-major sequence. **`R_k`:** 1-D linear interpolation back to 81. These are our choices, because the paper doesn't specify them.
- **Decoder:** 1 bidirectional block plus a linear output to 9 digits.
- **Training:** nested dropout with p = 0.5 (as in the paper's Sudoku setting) and commitment β = 0.25.
- **Gate:** at least 99.5% exact reconstruction (G0, amended 2026-11-29; see §4.6).

**Generator.** A bidirectional transformer, d = 128, 4 layers, 4 heads, MLP 512, about 0.8M parameters.
- **Input blocks:**
  - the clue prefix, which is a token embedding;
  - for each level, `Linear(resize(ẑ^(k−1)) → 128)` plus a level embedding and a position embedding.
- **Attention:** block-diagonal plus prefix, as in the paper's prefix-LM. Prefix positions don't attend to targets.
- **Corruption:** a linearly decreasing rate per level. Its mean is chosen on development data only.
- **Loss:** α = 0. **Decoding:** greedy argmax per code.

**Baselines in the same module.** All share the same transformer blocks, initialisation, optimiser, schedule, parameter count (±10%) and training examples. Only the mask, the inputs and the output order differ. That removes the engine confound and the RMSNorm defect from the comparison.

| ID | Variant | NFE / board |
|---|---|---|
| **NCM** | K = 12 coarse-to-fine, as above | 12 |
| **K1** | One-shot parallel: prefix → 81 digits in one bidirectional pass, no tokeniser (the paper's missing ablation) | 1 |
| **AR** | Causal: prefix, then 81 digits left to right | 81 |
| **MP** | Mask-predict: bidirectional, iterative unmasking of the most confident cells, T = 12 (MDLM-style, NFE matched to NCM) | 12 |
| *SOLVER* | Propagation plus backtracking (model-free) | — |
| *PROP* | Naked and hidden singles only, no search (model-free) | — |

**Training data.** An in-repo, seeded generator:
- a random solved grid by randomised backtracking;
- cells removed down to a clue count uniform in 30–40;
- uniqueness checked by the solver.

Every training example is fresh. The hash of every training solution grid is logged for the overlap check (§5).

### 3.1 Decisions made during the build (2026-11-29, development data only, before the freeze)

Each of these was made without touching the sealed set. Each applies to all four variants equally unless it says otherwise.

1. **The two coarsest useful levels carry no information about the answer. This is proved, not measured.** With 1-D row-major area pooling:
   - ℓ = 1 averages the board, and every valid grid holds each digit nine times;
   - ℓ = 9 averages one row per code, and every row holds 1–9 once.

   Both pooled values are therefore identical for every valid solution. A unit test pins this (`tests/test_microgpt_ncm.c`, "constant levels"), and shows that ℓ = 26 is not constant. In training, level 1 uses one code, and decoding the first five levels gets about 9 of 81 cells right, which is chance. **Consequence for H2:** NCM's twelve passes include at least two that can't help, so a null on H2 is more likely than §4.3 assumed.
2. **Shared position ids.** A target position that stands for exactly one cell (every K1, MP and AR target, and NCM's ℓ = 81 level) uses the same position embedding as that cell's clue. Coarse NCM levels keep their own entries. Target-side digits use their own token ids (10–19), separate from the prefix's 0–9.
3. **A clue side-channel (`--clue-in 1`).** Every target position also gets, as a vector input, the one-hot clue (blank or 1–9) of the cells it covers. For coarse NCM levels this is area-pooled through the same `Down_k`. K1, MP and AR target positions become vector inputs of the form [target-token one-hot (10) | clue one-hot (10)]. NCM's are [pooled reconstruction (64) | pooled clue (10)].
   - **Why.** Without it, K1 training sat at loss 2.1972 = ln 9 for the whole run: 600 steps on 20k boards, small model, with a second run at 0.8M parameters, while a single board was memorised normally. Copying clue i into target i requires attention to find prefix position i, and from a uniform start every target sees the same averaged prefix. The model stays at a stationary point, which the paper's 51M examples presumably get past and ours don't.
   - **Measured A/B** (identical seed, data and model): the loss without the side-channel was 2.1972 at step 600. With it, the loss fell to 1.24 by step 300, about the value from copying the clues alone, ((81−35)/81)·ln 9 ≈ 1.25. It reached 0.97 by step 600.
   - The prefix block is kept, so global attention over all clues still exists.
4. **Tokeniser.** Nested dropout p = 0.3 (the `tok_d` run) gave 99.60% exact full-depth reconstruction on 2,000 development grids. p = 0.5 gave 99.40%, and the 4,000-step run 99.22%. This meets the amended G0 (≥ 99.5%; §4.6). It did not meet the original 100%.
5. **Build flags.** Measurements use the project's Release flags (`-O3 -ffast-math -funroll-loops -march=native`, float). Without `-ffast-math` the float mat-vec reductions don't vectorise, and training runs 2.3× slower with identical losses. All 18 finite-difference checks pass under these flags.
   - **Measured throughput** at 0.8M parameters on 8 threads: NCM 68 examples/s (T = 395), K1 179 examples/s (T = 162).
   - So 8 hours gives about 1.96M NCM examples, above the 1.2M estimate in §2.2.
6. **NCM corruption rate: 0.5** (mean over levels; level k's rate is 2·0.5·(11−k)/11, clamped to 1). Chosen on development data only. Each candidate was trained on 96k examples with seed 42 and evaluated by free-running decode on the 900 development boards.

   | Corruption | Cells right, 40 clues | 35 clues | 30 clues |
   |---|---|---|---|
   | 0.0 | 46.5 | 42.0 | 37.4 |
   | 0.1 | 47.9 | 43.2 | 38.1 |
   | 0.25 | 48.3 | 43.3 | 38.6 |
   | **0.5** | **51.3** | **46.5** | **41.2** |

   Results rise steadily with corruption, and 0.5 is the edge of the sweep. A higher setting only saturates more levels, because the coarsest level is already at rate 1. No board was solved at this budget.
   - **K1 at the same 96k examples:** 70.7, 65.3 and 58.6 cells. So at equal examples NCM is well behind the one-shot baseline.
7. **G1 budget.** 30,000 steps × batch 64 = **1.92M examples per variant**, with the same seed (42) and data order. That is NCM's measured 8-thread throughput × 7.8 h.
   - The variants run concurrently on 4 threads each (NCM alongside K1, then MP, then AR), so wall time is longer than 8 h. The budget that counts is the example count, which is identical for every variant.
8. **G1 result: PASSED** (2026-11-30, development boards only; these are not sealed results). Each variant trained on 1.92M examples, seed 42, corruption 0.5 for NCM. Decoding is greedy, from the raw output with no clue clamping, on the 900 development boards (300 per bin).

   | Variant | NFE | 40 clues solved (cells) | 35 clues | 30 clues |
   |---|---|---|---|---|
   | NCM | 12 | 49.7% (78.6) | 15.0% (74.6) | 1.0% (66.0) |
   | K1 | 1 | 0.0% (74.4) | 0.0% (70.0) | 0.0% (63.3) |
   | MP | 12 | **74.0%** (80.4) | **66.7%** (79.5) | **31.7%** (73.0) |
   | AR | 81 | 47.7% (76.5) | 18.7% (70.4) | 2.7% (60.8) |
   | *PROP* (model-free) | — | 100% | 98.3% | 83.7% |
   | *SOLVER* (model-free) | — | 100% | 100% | 100% |

   MP clears the 20% threshold on 40 clues, so G1 passes.
   - **NCM's per-level trajectory, 40 clues:** 8.9, 10.1, 11.8, 12.3, 11.8, 16.2, 19.3, 26.3, 41.9, 60.6, 69.9, 78.6 cells. The gains come from levels 8–12, and the last level adds 8.7 cells.
   - **Paired development comparisons** (McNemar's exact test, informational only, not the pre-registered test):
     - **NCM vs K1:** NCM wins on 40 and 35 clues (149–0 and 45–0 discordant boards) and is a tie on 30 (3–0, p = 0.25).
     - **NCM vs AR:** no difference in any bin (p ≥ 0.23).
     - **NCM vs MP:** MP wins in every bin (p < 1e-9).
   - **Floor effect on the pre-registered primary bin.** H1–H3 are stated on the 30-clue bin, where NCM, K1 and AR all solve 0–3% of development boards. On the sealed set, H1 and H2 will therefore probably have too few discordant pairs to reach significance. **The hypotheses are left unchanged.** Moving the primary bin after seeing these numbers would be choosing the test by its outcome. The 40- and 35-clue bins are already reported per bin (§4.1, §4.4).
9. **Sealed set S1.**
   - **Location:** `~/dev/projects.github/microgpt-c-ncm-sealed/sealed_s1.tsv`. It is unread by the experimenter.
   - **SHA-256:** `20bb08d3033d2b473dd5c67adee2318f0626d14ae80d76da5a23ea89e338a5a2`.
   - **Verification:** Subagent B passed every check.
   - **PROP solves** 300/300, 294/300 and 243/300 at 40, 35 and 30 clues. Development set: 100%, 98.3% and 83.7%, so the two sets have matching difficulty.

---

## 4. Pre-registration (draft; locks at the freeze commit)

### 4.1 Primary metric

The proportion of boards **completely and exactly solved**, from the raw decode, with no clamping of clue cells. It is reported per bin on the sealed set: 300 boards per bin, 900 in all.

### 4.2 Primary hypotheses

All tests are paired over the same boards (McNemar's exact test on discordant pairs, α = 0.05, two-sided). With n = 300 the standard error is at most 2.9 points.

- **H1. NCM vs AR, on the hard bin.** NCM > AR.
- **H2. NCM vs K1, on the hard bin.** NCM > K1 by at least 5 points. This is **the "hierarchy matters" claim.**
- **H3. NCM vs MP, on the hard bin, at matched NFE = 12.** NCM > MP.

### 4.3 Pre-stated expectations

These are recorded so the result can surprise us, not as targets.
- **AR:** low in every bin. The paper's 25M AR gets 1–15%.
- **NCM − K1 on hard:** expected within [−5, +15] points. A tie is a live outcome.
- **The ordering NCM ≥ MP ≥ K1 ≥ AR:** expected, but held with low confidence.

### 4.4 Secondary measurements (descriptive, no pass/fail)

- **Cell accuracy per bin.**
- **Per-level trajectory:** mean cells correct after decoding ẑ^(k), for each k, per bin. Plus the **late-dominance ratio:** the share of finally-correct cells first gained at the last level. This tests the reading in §1.3 item 6.
- **Clamped decode:** given clues overwrite their cells.
- **Best-of-16 with a validity check,** for NCM, K1 and MP. This is pool-bounded selection, so under ADR-0007 it is credited to the model's candidates. Because solutions are unique, a valid board is the correct one, so this is Oracle@16.
- **Cost:** NFE, wall-clock time per board, training FLOPs, and the tokeniser's training cost.
- **Model-free baselines:** SOLVER and PROP solve rates, per bin.
- **Optional:** the AR baseline on the stock core engine, labelled "carries the RMSNorm defect".

### 4.5 Decision rules

| Outcome | Decision |
|---|---|
| H1 and H2 pass | Keep `microgpt_ncm` as a supported generator class. Write a follow-up ADR proposing a constrained-output organelle use, such as typed graphs. |
| H1 passes, H2 null | **Finding: at this scale the hierarchy adds nothing.** Bidirectional parallel prediction is the active ingredient. Keep K1 as the simpler generator. Report as a bounded negative on the paper's coarse-to-fine claim. |
| H1 fails | **Finding: the paper's ordering doesn't reproduce at about 1M parameters.** Record the negative, keep the module as an instrument only, and stop. |
| H3 | Reported, but it doesn't change the decision. MP is a secondary comparison. |

### 4.6 Gates before the sealed set is used

**G0, engineering** (it must pass before any training run counts):
- every hand-written backward agrees with central finite differences (relative error below 1e-4 in double precision): masked attention, RMSNorm, the projections, the resize operators, and the straight-through path;
- the tokeniser reconstructs **at least 99.5%** of 2,000 development solution grids exactly at full depth.
  - **Amended 2026-11-29, before the freeze, by the project owner** ("amend G0 to 99.5% and continue"). The first draft required 100%, the paper's figure. The best tokeniser reaches 99.60% (1,992 of 2,000, §3.1 item 4).
  - **Why the amendment doesn't bias the comparison.** A reconstruction ceiling of 99.5% caps NCM's solve rate at 99.5%, which is far above any rate expected at this scale.
  - **Reported alongside the sealed result.** The tokeniser's own exact-reconstruction rate on the sealed solutions, so a reader can see how much of any NCM failure is the tokeniser's. Only that count is computed; the boards themselves aren't inspected.
  - **Status: passed** with `tok_d` (99.60%).

**G1, learnability** (development data only):
- within **8 wall-clock hours on 8 threads per model** (the budget §2.2's arithmetic assumes; "CPU-hours" in the first draft meant this) at about 0.8M parameters, with every variant trained on the same number of examples as NCM gets in that budget, at least one of NCM, K1 or MP must solve **at least 20% of the 40-clue development boards**.
- **If G1 fails:** stop. Record "compute-bound at MicroGPT-C scale" and close E22 with a write-up of the development results, labelled development-only. The unspent 9×9 sealed set is discarded unread.
  - **Amended 2026-11-29, before G1 finished, by the project owner** ("Yes", in reply to a proposal to drop the 6×6 fallback). The first draft reran the protocol on 6×6 Sudoku (2×3 boxes; bins at 18, 15 and 12 clues) with a fresh sealed set.
  - **Why it was dropped.** The 96k-example pilots already put NCM well behind K1, at 51 cells against 71 on the 40-clue boards. §3.1 item 1 shows two levels carry no information. And a solver gets 100%. A 6×6 rerun would most likely add another bounded negative, at the cost of a further sealed cycle.

**Tuning:**
- the corruption rate, the learning rate and the steps may be tuned on development boards only;
- after the freeze commit, nothing changes.

---

## 5. Sealed evaluation protocol (the Tier 1 protocol, adapted)

This follows ADR-0012 and ADR-0022 on `feat/oql-tier1`.

1. **Write the set blind.** Subagent A, with no access to this repository, writes its own puzzle generator from a one-paragraph spec:
   - 9×9 boards, unique solution, exactly 40, 35 and 30 clues;
   - 300 boards per bin;
   - one line per board: `puzzle<TAB>solution`, with `.` for blanks.

   It produces the set from a seed it chooses and doesn't disclose. Output goes to `~/dev/projects.github/microgpt-c-ncm-sealed/` (outside the repo). I don't read that directory.
2. **Verify it independently.** Subagent B checks, with its own solver: validity, uniqueness, the clue counts, that every clue is a subset of its solution, and that there are no duplicate puzzles. It rewords nothing; it only regenerates any board that fails. I don't read the set.
3. **Check overlap.** A script compares the sealed solution-grid hashes with the logged training hashes and prints **only the count**, which must be 0.
4. **Freeze.** The code, hyperparameters, checkpoints and the sealed file's **SHA-256** go into one commit. Its message states the comparisons in §4.2 and the decision rules in §4.5.
5. **Run once.** The sealed set is run once, by all variants. The file is committed alongside the results ADR, and the set is marked **spent**.

**On "blind" for Sudoku.** There is no wording to tune against, but the risks of contamination are real:
- choosing hyperparameters or difficulty definitions after seeing test boards;
- overlap between test boards and training boards.

Steps 1–4 close both. Clue count is a weak proxy for difficulty, so Subagent B also records PROP solvability per board. That allows a post-hoc split, labelled as post hoc.

### 5.1 Freeze record (2026-11-30)

**Approved** by the project owner on 2026-11-30: "yes, freeze with hashes only and run sealed". The checkpoints aren't committed; their SHA-256 hashes are. The files are kept outside the repo in `~/dev/projects.github/microgpt-c-ncm-artifacts/`, next to the sealed directory. That directory holds the checkpoints, the G1 logs, `SHA256SUMS`, the development sets and the scripts.

**Frozen inputs (SHA-256):**

| File | SHA-256 |
|---|---|
| `sealed_s1.tsv` (unread) | `20bb08d3033d2b473dd5c67adee2318f0626d14ae80d76da5a23ea89e338a5a2` |
| `g1_ncm.bin` | `55d3ce80bd175c21a324663726c9a653b85af080cbc3540608f728051fc67f84` |
| `g1_k1.bin` | `abd0f40c067c24f19c74fc10948ab408a8fba300884ecd41c82a918f07d36a66` |
| `g1_mp.bin` | `2c6866594f1fdaf5bdc6782acbc0be6f20421c965d28320201e8f32f60d51824` |
| `g1_ar.bin` | `e02399e807a206de85f074ee1fceebccf1bfdaa7c4046bbb7af6408633436177` |
| `tok_d.bin` (tokeniser) | `10fed0ef79d89199dca11bed8b065343ad85b61241b0ae0034bb9427d56fb9e2` |
| `train.tsv` (2,000,000 boards, clues 30–40) | `20dfaa6a1126c58c243d076808bf0abe81222cc0572310a0090a75b2fdf6c034` |
| `dev.tsv` (900 development boards) | `1149df488a7cbea65839864e81df51895cf99e67c1d9daa4c8df81a16c7948fe` |

**Training:** `g1_run.sh 0.5` (copy in the artifacts directory). For each variant, `ncm_sudoku train --variant V --data train.tsv --steps 30000 --batch 64 --threads 4 --warmup 300 --clue-in 1 --seed 42`, plus `--tok tok_d.bin --corrupt 0.5` for NCM. Adam: lr 1e-3, warmup then cosine to 10%, weight decay 0.01, clip 1.0. Network: d 128, 4 layers, 4 heads, MLP 512.

**Binary:** `ncm_sudoku`, built from this commit with the CMake Release configuration (`-O3 -ffast-math -funroll-loops`, float). Before the freeze it reproduced every G1 development number exactly from the stored checkpoints (per-bin solved counts and cell means identical for all four variants).

**Sealed run:** `demos/ncm/sudoku/e22_sealed_run.sh <binary> <artifacts> <sealed dir>`. It checks every hash above, refuses to run twice, and writes `sealed_results/`. Its contents are:
- the SOLVER and PROP baselines;
- the tokeniser's exact-reconstruction count;
- greedy decoding for all four variants, with best-of-16 at temperature 1.0 for NCM, K1 and MP;
- per-board TSVs.

**Analysis:** `demos/ncm/sudoku/e22_analyse.py`, frozen here and dry-run on development data before the sealed run. Operational definitions, fixed now:
- **H1:** the NCM − AR difference on the 30-clue bin is > 0 and exact two-sided McNemar p < 0.05.
- **H2:** the NCM − K1 difference on the 30-clue bin is ≥ 5 points and p < 0.05.
- **H3:** the NCM − MP difference on the 30-clue bin is > 0 and p < 0.05.
- **Late-dominance ratio** = (cells correct after level 12 − after level 11) / cells correct after level 12, averaged per bin. That is the net share added by the last level. Per-cell first-gain tracking wasn't recorded, so this net form replaces the §4.4 wording.
- **Decision rules:** §4.5, unchanged.
- **Expectation, written down before the run:** the development results (§3.1 item 8) suggest H1 and H2 won't be supported, because the hard bin is at the floor, and H3 will fail in the opposite direction (MP > NCM). This is recorded so that the sealed result can't be presented afterwards as a surprise.

---

## 6. What this document does *not* establish

- **Nothing about the paper's scale.** The sealed result (§7) is at about 1/30 of its parameters and 1/27 of its examples.
- **S-FLM and FMLM+ (the source of the paper's Sudoku setup and baselines) were not read**, so there is no claim here about their training-set sizes or test sets.
- **A home for the module is open.** It might belong in `organelles-c`, the gated rebuild with a correct backward, rather than here. See the alternatives in ADR-0025.

---

## 7. Sealed result (2026-11-30, single run of S1 from freeze `f22e81b`)

Full table, tests and secondary results: [ADR-0026](../docs/adrs/0026-ncm-sudoku-sealed-results.md). Raw outputs: `E22-data/sealed_results/`. The spent set: `E22-data/sealed_s1.tsv`.

| Exact solve, raw greedy | NFE | 40 clues | 35 clues | 30 clues |
|---|---|---|---|---|
| NCM | 12 | 49.7% | 11.7% | 0.0% |
| K1 | 1 | 0.7% | 0.0% | 0.0% |
| MP | 12 | 77.3% | 62.0% | 33.0% |
| AR | 81 | 43.7% | 12.7% | 2.0% |
| PROP / SOLVER | — | 100% / 100% | 98.0% / 100% | 81.0% / 100% |

- **H1, NCM > AR on 30 clues: not supported.** AR is better, 6–0 discordant boards, p = 0.031.
- **H2, NCM > K1 by ≥ 5 points: not supported.** Both solve 0%.
- **H3, NCM > MP: not supported.** MP is better, 99–0 discordant boards, p = 3e-30.
- **Decision (§4.5, "H1 fails"):** the paper's ordering doesn't reproduce at about 1M parameters. The module is kept as an instrument only, and E22 stops.

