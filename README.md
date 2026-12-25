# RestrictNET

Research code and archived evaluation outputs for the two preliminary LabOS comparisons. The original experiments used the name RestrictLM. The two results come from different components. They do not establish the performance of one integrated network.

## Check the results

Run `python verify.py` from this directory with Python 3.12. This standard-library check recomputes paired totals and all 30 held-out RMSE and mean absolute error comparisons. It uses saved model outputs, with no external services or model inference.

For the original paired analysis and numerical checks, use an isolated Python environment.

```sh
python -m pip install -r requirements.txt
python check_layers.py
(cd paired && python analyse.py)
python verify.py
```

The analysis rewrites the three summary CSVs. The numerical tests use synthetic tensors. The archive includes the M2 layers, N1 convolutional backbone and binomial regression routines. Trained checkpoints, original sequences, host lookup, data preparation and the end-to-end inference pipeline are outside this review package. The provided results can be checked without retraining. The original study files are identified by their hashes in `sources.sha256`.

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
