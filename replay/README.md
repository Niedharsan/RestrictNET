# Reproduction guide

Run `python -B reproduce.py` from the repository root after installing the pinned requirements in a Python 3.12 environment. The check is offline. It fits two prediction heads in memory and reconstructs pair scores. It does not retrain the upstream encoders, generate new designs or query LabOS.

## Inputs and expected results

| Check | Input | Expected result |
|---|---|---|
| Table 1A | Individual correctness flags for each condition | On the three changed cases both GPT systems score 0/3. The M2 + distance system scores 1/3, 3/3 and 2/3 on the same three cases. |
| M2 classification | Frozen feature tensors, categorical codes and simulated targets | 5,058 held-out class predictions match the archive in each of five separate fits. |
| Table 1B | Frozen numerical features and pooled read counts | Fixed rule 0.675976, fitted N1 head 0.130571. The relative reduction is 80.68%. |
| Second comparison | Same features with the second count column | Fixed rule 0.424760, fitted N1 head 0.093495. |

### Paired results

The two flag files provide one row per task pair, model configuration and run. The two columns record correctness under the two conditions as 0 or 1. Both must equal 1 to earn credit. The pilot has five distinct pairs, of which three require a change. The larger archived simulation covers 240 units, including the pilot units. There are no additional GPT comparisons in that simulation. The script joins by unit, configuration and seed, checks the two answers against the paired totals and verifies the counts. It cannot independently regrade the original biological answers.

### Classifier fitting

The M2 component is a separate five-class classification experiment. Its seeds are different from the system checkpoints in Table 1A. Refitting this component alone cannot regenerate the paired system decisions.

The arrays in `classifier.npz` use the original row order. The frozen feature tensor is x, a and b are categorical inputs, and target contains integer labels. The split vector identifies 5,904 fit rows and three disjoint holdouts (profile 2,952, enzyme 1,404, both 702). The primary holdout excludes both groups from fitting. The expected array contains held-out predictions in seed order and is used only for the final comparison. The input archive contains no identity mapping or encoder parameters.

The head uses weighted cross-entropy, AdamW and a fixed training budget. The configuration records the original seeds, batch size, learning rate, number of updates and class weighting. Each fit must match the archived held-out predictions exactly. Hardware and library differences can affect floating-point results.

### Regression fitting

The three features files contain consecutive blocks of a numeric matrix with 288 columns. Concatenate them in numeric order to match observations.csv. The row column is the original zero-based index. Gaps represent 190 excluded test overlaps and 137 excluded validation overlaps. Group identifiers are anonymous and unique to a partition.

- 35,098 training rows and 7,566 validation rows were retained. Standardisation and the initial fit use only training rows. The validation likelihood selects the regularisation penalty.
- The final fit uses all 42,664 non-test rows across 109 groups. The 8,817 test rows represent 27 disjoint groups. The fixed baseline is calibrated on the same non-test rows.
- The observed and predicted log ratios are aggregated within each held-out group with the original 0.5 correction. The script checks each of the 27 predictions, then checks the equal-weight group RMSE and the per-read loss. The absolute tolerances are given in reproduce.py.
- The fitted head uses existing features, so the test cannot establish whether pretraining was necessary. The other comparison models are checked from archived predictions by verify.py.

The pooled counts derive from [Kamps-Hughes et al.](https://doi.org/10.1093/nar/gkt257). The original sequencing run accessions and excluded run are listed in regression.json. No raw read download is required. The model inputs are processed numeric records, with no sequence strings or genomic coordinates.

## Files and integrity

The root checksum list covers the packaged inputs and archived outputs. originals.sha256 identifies the local source files used to construct the export, including the original training and evaluation programs. These upstream files are not required to run the packaged analysis. The numeric archives are loaded with pickle disabled. No fitted model is saved.

Tested with Python 3.12.9 on macOS ARM64. The original PyTorch, NumPy, pandas and SciPy versions are pinned in requirements.txt.
