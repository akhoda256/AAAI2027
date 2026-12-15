# Final synthetic experiment with horizon-scaled error cost

This version uses

\[
C=\kappa n
\]

instead of one fixed \(C\) for every prompt horizon. The default is
\(\kappa=5\):

| Prompt type | Horizon \(n\) | \(C=\kappa n\) |
|---|---:|---:|
| Small | 10 | 50 |
| Moderate | 20 | 100 |
| Complex | 30 | 150 |

Thus \(C/n=5\) for every prompt type, making refinement cost and verified-error
cost comparable across horizons.

## Scenarios

1. `noisy_refinement`: correlated gradual progress, regressions, and a random
   interior final substantial improvement.
2. `multi_stage_breakthrough`: random discrete stages and a random interior
   final major breakthrough.
3. `iid_uniform`: a neutral IID random appendix check.

For the structured scenarios,

\[
J\sim \operatorname{Unif}
\{\lceil0.2n\rceil,\ldots,\lfloor0.85n\rfloor\},
\qquad
F\sim U(0,0.2).
\]

After \(J\), only tiny polishing improvements are permitted, so the optimum is
not artificially pushed to the horizon.

## Recommended full run

```bash
python self_refinement_final_scaled_experiment.py \
  --scenarios noisy_refinement,multi_stage_breakthrough,iid_uniform \
  --prompt-types small,moderate,complex \
  --kappa 5 \
  --alphas 2,2.25,2.5,3,4,5 \
  --relative-errors 0,0.05,0.1,0.2,0.3 \
  --paper-errors 0,0.1,0.3 \
  --instances 5000 \
  --bootstrap 2000 \
  --confidence 0.95 \
  --lambda-value 1 \
  --seed 2027 \
  --trace-samples 10 \
  --final-round-min-relative 0.20 \
  --final-round-max-relative 0.85 \
  --final-failure-low 0.0 \
  --final-failure-high 0.2 \
  --post-final-gamma-max 0.25 \
  --major-improvement-threshold 0.025 \
  --output results/final_scaled_experiment
```

## Main-paper-only run

```bash
python self_refinement_final_scaled_experiment.py \
  --scenarios noisy_refinement \
  --prompt-types small,moderate \
  --kappa 8 \
  --alphas 2,2.25,2.5,3,4,5 \
  --relative-errors 0,0.05,0.1,0.2,0.3 \
  --paper-errors 0,0.1,0.3 \
  --instances 5000 \
  --bootstrap 2000 \
  --confidence 0.95 \
  --seed 2027 \
  --output results/noisy_refinement_scaled
```

## Sensitivity analysis

Run the same experiment separately with, for example,

\[
\kappa\in\{2.5,5,10\}.
\]

Do not combine these runs into one directory.

## Outputs

- `summary.csv`
- `paper_table.csv`
- `prompt_classes.csv`
- `task_diagnostics.csv`
- `trace_samples.csv`
- `metadata.json`
- `figures/main_tradeoff__<scenario>.pdf`
- `figures/gains__<scenario>.pdf`
- `figures/violations__<scenario>.pdf`

The output tables include both `kappa` and the horizon-specific value of `C`.

## Major-improvement diagnostic

The default diagnostic threshold is

\[
0.025.
\]

This matches the lower end of the substantial final-drop scale in the
`noisy_refinement` generator. The threshold affects only diagnostic columns and
`trace_samples.csv`; it does not affect generated trajectories, stopping
decisions, competitive ratios, or theorem audits.

