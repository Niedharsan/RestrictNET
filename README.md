# RestrictNET

RestrictNET studies how biological context affects restriction cloning. This archive contains two preliminary studies using separate components, originally called RestrictLM. The studies do not evaluate an integrated network.

## Host-dependent enzyme selection

Three simulated tasks each had two conditions with different correct answers. A pair counted as solved only when both answers were correct.

| System | Pairs solved |
| --- | --- |
| LabOS + GPT-6.3 Astra | 0/3 |
| LabOS + GPT-6.1 Sol | 0/3 |
| M2 + distance, checkpoint 81923 | 1/3 |
| M2 + distance, checkpoint 81924 | 3/3 |
| M2 + distance, checkpoint 81925 | 2/3 |

**3/3 was the best of three runs** on the same cases. Only one pair passed in every M2 run. M2 included a programmed context lookup and a retrospective distance check. The comparison therefore cannot isolate the contribution of the learned classifier.

[Results by run](paired/pilot_by_run.csv) include two additional controls. The [larger simulation](paired/scores.csv) covers 240 units and includes no additional LabOS runs.

## Relative MfeI cleavage efficiency

We used a log ratio of sequencing coverage as a proxy for relative cleavage efficiency, using data from [Kamps-Hughes et al. (2013)](https://doi.org/10.1093/nar/gkt257). Each of the 27 held-out contexts contributed equally to the root mean squared error (RMSE).

| Selected comparisons | RMSE |
| --- | ---: |
| Calibrated fixed recognition rule | 0.67598 |
| RestrictNET N1 with a fitted prediction head | 0.13057 |
| Random convolutional features with a fitted head, three runs | 0.12340–0.12927 |
| Statistical model using all flanking nucleotide pairs | 0.11999 |

N1 reduced RMSE by **80.68%** relative to the fixed rule. Other models achieved lower errors on the same test set. These results do not establish an advantage from pretraining or generalisation to other enzymes. [All comparisons](efficiency/metrics.json) · [Data split](efficiency/split-audit.json)

## Reproducing the results

Run `python verify.py` with Python 3.12 to check the archived scores without model inference. The [reproduction guide](replay/README.md) explains how to refit both prediction heads from frozen features. The pilot scores come from recorded decisions. The archive excludes the upstream encoders, complete checkpoints, raw sequences and end-to-end inference pipeline.
