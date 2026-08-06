# Stage 2 protocol: frozen direct context extrapolation

## Research question

Stage 2 asks one deliberately narrow and neutral question:

> What happens when the validation-selected Stage 1 model is frozen and used, without any target-size adaptation, to generate Ising fields on token grids larger than those seen in training?

The expected result may be poor, but failure is not built into the code or the decision rule. Stage 2 reports what happens and keeps engineering limits separate from physical-distribution errors.

## What is frozen

The Stage 2 runner loads the Stage 1 config and checkpoint and verifies that their model configurations agree. It then freezes every parameter and reuses exactly:

- the per-spin vocabulary and binary clean-token head;
- the trained Transformer weights;
- raw integer-coordinate axial 2D RoPE, with no interpolation or frequency scaling;
- the Stage 1 mask-conditioning convention;
- the Stage 1 sampler method, number of reverse steps, time schedule, temperature, and confidence-noise setting.

Stage 2 creates no optimizer and performs no training or fine-tuning. It does not use patch tokens, RG views, target-size checkpoint selection, target-size hyperparameter tuning, NTK scaling, or YaRN scaling.

## Widths and the unseen-distance interval

Stage 1 was trained at $W=32,48,64$. Stage 2 provides three evaluation configurations:

| Phase | Widths | Purpose |
|---|---|---|
| Feasibility pilot | $64,96,128$ | Check the in-distribution control, execution, memory, time, and initial degradation |
| Twofold-size comparison | $64,128$ | Reproduce the positive control and isolate the direct $64\rightarrow128$ comparison with the same frozen protocol |
| Confirmatory run | $64,96,128,192,256$ | Add widths with a nonempty conservative unseen-distance interval |

The predeclared reliable training radius is $R_{seen}=32$. For width $W$, the confirmatory tail is

$$
r \in R_{\mathrm{tail}}
\quad\Longleftrightarrow\quad
R_{\mathrm{seen}} < r
\leq \left\lfloor \frac{W}{4} \right\rfloor.
$$

Consequently, $W=96$ and $W=128$ are useful engineering and transition probes but do not provide a nonempty conservative tail under this definition. The first confirmatory widths are $W=192$ and $W=256$. The code labels an empty interval as unavailable instead of treating short-range agreement as proof of context extrapolation.

## Monte Carlo reference protocol

The model generates each complete $W\times W$ field from an all-MASK state. References follow Protocol W:

1. Stage 0 test chains 0 and 1 provide one fixed open crop per selected parent configuration.
2. Independent Stage 0 test chains 2 and 3 provide an MC-vs-MC noise control.
3. Chain and parent identity, not individual spins or overlapping crops, is the independent Monte Carlo unit.
4. Target and control chains are never used for Stage 1 training or checkpoint selection.

The open crops are not wrapped at their boundaries. Two-point correlations use the Stage 1 open-window estimator. Low-frequency structure factors use a separable Hann taper to avoid introducing an artificial periodic seam.

## Recorded outcomes

For each width, the runner records:

- one-forward probe status, full reverse-sampling status, elapsed time, and peak CUDA memory;
- the requested and effective model and MC sample counts;
- short-range $G(r)$ and connected $G_c(r)$ relative-$L_2$ errors;
- unseen-tail errors, fitted $\eta$, and adjacent-bin effective exponents when the tail exists;
- tapered low-wave-number structure-factor error;
- open-boundary energy, signed and absolute magnetization, Binder cumulant, and directional-correlation diagnostics inherited from Stage 1;
- results separated by sampler seed;
- the same statistics for independent MC versus MC.

OOM means an engineering context limit. Successful execution means only shape extrapolation. Physical context extrapolation requires agreement with independent MC in the predeclared tail. This version does not declare a scientific pass/fail threshold after looking at the results; it reports descriptive errors and the MC noise floor.

## Commands

Run the small local smoke test with the existing Stage 1 smoke checkpoint:

```powershell
.\.venv\Scripts\python.exe scripts\run_stage2_context_extrapolation.py `
  --config configs\stage2_smoke.json `
  --checkpoint outputs\stage1_smoke\checkpoint_best.pt
```

On the GPU server, run the inexpensive feasibility pilot first:

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_pilot.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

To reproduce only the direct twofold linear-size comparison, without rerunning the larger widths:

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_w128.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

This comparison uses the same seed structure, sample counts, MC controls, checkpoint, and sampler as the confirmatory run. It is a computational subset of the existing protocol, not a target-size retraining or post-result hyperparameter search. Because $W/4=R_{seen}=32$ at $W=128$, it has no nonempty predeclared unseen-distance tail; it tests whether local and transition-range statistics remain stable when the linear context is doubled.

Only after the pilot establishes a feasible width and batch size should the predeclared confirmatory configuration be run:

```bash
python scripts/run_stage2_context_extrapolation.py \
  --config configs/stage2_direct_context_confirmatory.json \
  --checkpoint outputs/stage1_50k_expanded_nelbo_absorbing_lr1e4/checkpoint_best.pt
```

All generated samples, CSV files, reports, and figures are written below `outputs/` and remain excluded from Git.

## Output layout

```text
outputs/stage2_*/
├── run_config.json
├── stage1_config_snapshot.json
├── checkpoint_manifest.json
├── source_manifest.json
├── environment.json
├── stage2_result.json
├── STAGE2_REPORT.md
├── tables/
│   ├── width_metrics.csv
│   └── sampling_seed_metrics.csv
├── figures/
│   ├── stage2_correlation_W*.png/.pdf
│   ├── stage2_configurations_W*.png/.pdf
│   └── stage2_width_summary.png/.pdf
└── samples/
    └── stage2_W*.npz
```

## Later work that is intentionally excluded

The proposed $3\times3$ exact categorical tokenizer and the RG multiscale idea are later interventions, not part of this neutral baseline test.

- Exact $3\times3$ tokenization maps nine spins to one of $2^9=512$ clean tokens. It is a lossless computational representation, not RG.
- Physical multiscale training first constructs block-spin views $C_b(X)$ for factors such as $b\in\{1,2,5\}$ and then applies the same fixed tokenizer at every scale.
- A later RG-aware model may add explicit scale conditioning, physical-coordinate positions, an RG-consistency objective, and held-out scale factors.

Those changes should be compared only after Stage 2 has measured the unmodified baseline. Otherwise it would be impossible to tell whether a gain comes from patch compression, scale supervision, positional changes, or RG consistency.
