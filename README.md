# RestrictNET

Research code and archived evaluation outputs for the two preliminary LabOS comparisons. The original experiments used the name RestrictLM. The two results come from different components. They do not establish the performance of one integrated network.

## Check the results

Run `python verify.py` from this directory with Python 3.12. This standard-library check recomputes paired totals and all 30 held-out RMSE and mean absolute error comparisons. It uses saved model outputs, with no external services or model inference.

## Refit the prediction heads

Use a fresh Python 3.12 environment. The [reproduction guide](replay/README.md) describes the training inputs, split sizes, seeds, checks and limitations.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

This fits the M2 classifier head and the N1 regression head from frozen numeric features. It also recomputes paired success from both individual correctness flags. The 3/3 pilot result is an audit of recorded system decisions. The classifier fit is a separate test. Upstream encoders, complete system checkpoints, raw sequences and the end-to-end inference pipeline are outside this archive.

Optional checks are `python check_layers.py` for synthetic tensors and `(cd paired && python analyse.py)` to regenerate the three summary CSVs. The latter rewrites the summaries, so run the integrity checks first.

## A. Host-dependent selection

Each simulated pair earns one point only if both decisions are correct. Three cases required different answers. The two stable controls are reported separately in `paired/pilot_by_run.csv`.

| Configured system | Checkpoint | Changed cases solved |
|---|---|---|
| LabOS + GPT-6.3 Astra | — | 0/3 |
| LabOS + GPT-6.1 Sol | — | 0/3 |
| M2 + distance | 81923 | 1/3 |
| M2 + distance | 81924 | 3/3 |
| M2 + distance | 81925 | 2/3 |

The 3/3 result is the highest of three runs on the same three cases. Only one case passed in every run. The M2 system included a programmed context lookup and a retrospective distance check. This small pilot compares configured systems with different tools. It cannot isolate the contribution of the learned classifier.

The separate 240-unit simulation in `paired/scores.csv` covers six configurations and three repeated checkpoints. The pilot units are marked. There are no additional LabOS runs in that file. The bootstrap groups repeats by unit. In the archived tables, linked means M2, swapped denotes the context-swap control, and the distance suffix denotes the additional check.

## B. Relative MfeI cleavage efficiency

The endpoint is a log ratio of sequencing coverage, a proxy for relative cleavage efficiency. Each of the 27 held-out contexts contributes equally to root mean squared error (RMSE). The same context identifiers recur across comparisons. See [Kamps-Hughes et al. (2013)](https://doi.org/10.1093/nar/gkt257) for the experimental data.

| Model | Limiting comparison RMSE |
|---|---:|
| Calibrated fixed recognition rule | 0.67598 |
| RestrictNET (N1 with a fitted prediction head) | 0.13057 |

RestrictNET reduced prediction error by 80.68% compared with the fixed rule. Two other approaches achieved slightly lower errors on the same 27 contexts. One used random neural network features with a trained prediction head. The other used a statistical model that learned how pairs of nucleotides affected the outcome. These results do not establish an advantage from pretraining or generalisation to other enzymes.

[Full results for all comparisons](efficiency/metrics.json) include the individual scores and the model selected on validation data.

The split audit records 109 training groups and 27 test groups after overlap removal. The prediction file replaces sequence labels with stable anonymous IDs and omits raw counts. It supports recalculation of RMSE and mean absolute error. Read likelihoods and confidence intervals are archived estimates.
