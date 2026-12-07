# Explainable material classification from raw FMCW radar data

Code, results and figures for the master's thesis *Explainable Material Classification from Raw FMCW Radar Data: Validating SHAP, LIME and Grad-CAM Explanations* (Mary Asha Reddy Boreddy).

The project classifies materials from raw FMCW radar ADC recordings and tests whether explanations from SHAP, LIME, occlusion, permutation importance and Grad-CAM can be trusted. Two data sets were recorded and analysed with the same pipeline:

| Data set | Classes | Files | Content |
|---|---|---|---|
| porous | 6 | 210 | yellow cotton, black, orange sponge, thermacoal, white cushion, yellow sheet |
| metal | 8 | 280 | aluminium, copper, galvanised steel, iron, brass, plain carbon steel, stainless steel, zinc |

Each file holds 512 frames x 128 chirps x 4 RX x 256 samples. Distances are 20 to 60 cm and angles 0, 15, 20 and 30 degrees left and right.

## Contents

```
radar_validate_shap_lime_gradcam_v7_full.ipynb         full run, porous data set   (TODO: confirm)
radar_validate_shap_lime_gradcam_v7_metal_full.ipynb   full run, metal data set    (TODO: confirm)
radar_validate_shap_lime_gradcam_v7.ipynb              earlier / fast version      (TODO: confirm)
radar_validate_shap_lime_gradcam_v7_metal.ipynb        earlier / fast version      (TODO: confirm)
figures/   plots produced by the notebooks (prefix porous_ or metal_)
results/   tables and summaries produced by the notebooks
```

The results in the thesis come from the two FULL runs only.

### Result files

| File | Content |
|---|---|
| `report_*.csv`, `results_*.json`, `summary_porous.txt` | summary of the validation and classification checks |
| `completeness_*.csv` | check that every expected output of a run exists |
| `trust_accuracy_*_all.csv` | accuracy of the classifiers on grouped splits |
| `trust_metrics_*`, `trust_scorecard_*` | trust tests per explanation method (faithfulness, stability, randomisation, agreement) with PASS / FAIL / INCONCLUSIVE verdicts |
| `trust_planted_*_all.csv` | planted-signal recovery |
| `trust_attention_noise_*.csv` | share of attribution on noise-only bins |
| `trust_partial_*_all.csv` | accuracy from parts of the range profile |

## Method in short

1. Range FFT (Hann window) of the raw ADC data, averaged over chirps and RX antennas, in dB (128 range bins).
2. Data validation and detection of the useful range.
3. Classifiers (random forest, extra trees, SVM, logistic regression, k-NN) evaluated with splits that keep all recordings of one pose (material, distance) together, plus leave-one-distance-out and a permutation test.
4. Explanations: TreeSHAP, KernelSHAP, LIME, occlusion, permutation importance, a random control, and Grad-CAM for small CNNs.
5. Trust tests against the random control: faithfulness, stability, randomisation, planted signal, agreement, attention on noise-only bins, and an angle analysis.

The notebook is organised in parts A to J (data and validation, features, classification, SHAP, LIME, Grad-CAM, noise and shortcuts, reduced model, angle response, trust tests).

## Running the notebooks

Software: Python 3.12, scikit-learn 1.9.1, shap 0.54.1, lime 0.2.0.1, NumPy, pandas, SciPy, Matplotlib, PyTorch.

A configuration cell at the top sets the run mode, the data set and the data path:

- `FAST`: few samples and splits, for debugging only.
- `FULL`: the full settings, listed below. All reported results come from this mode.

### FULL mode parameters

| Parameter | Value |
|---|---|
| Blocks per file | 16 |
| Window / range FFT | Hann window, 256 samples per chirp, 128 range bins kept |
| Profile averaging | mean magnitude over chirps and 4 RX antennas, then dB |
| Near zone (left out of summary statistics) | first 3 bins |
| Noise floor | median of the last quarter of the bins |
| Useful range | 90th percentile above noise floor by 6 dB, extended by 3 bins (porous: bins 0-82, metal: bins 0-83) |
| Band width for grouped explanations | 4 bins |
| Pose group | (material, distance) |
| Test split | GroupShuffleSplit, 25 % of the groups |
| Cross-validation | GroupKFold |
| Accuracy comparison | 10 random grouped splits, paired t-tests |
| Splits for explanation tests | 5 |
| Hyperparameter search | grouped 3-fold grid search, light grid |
| Permutation test (accuracy) | 30 label shuffles (smallest possible p = 1/31, about 0.032) |
| Leave-one-distance-out | yes (all files of one distance form the test set) |
| Classifiers | random forest, extra trees, SVM (RBF), logistic regression, k-NN |
| Files explained per model and data set | 30 |
| TreeSHAP | tree models (random forest, extra trees) |
| KernelSHAP | SVM and logistic regression; 500 evaluations, 50 background samples |
| LIME | 1000 perturbed samples |
| Occlusion baseline | mean value, per bin and per band |
| Permutation importance | 8 repeats |
| Random control | fresh random scores per file |
| Bootstrap for verdicts | 500 draws, 95 % interval |
| Deletion test | top 10 % of bins removed (mean, donor-file and band baselines) |
| Stability tests | re-run with another seed; 2 % input noise |
| Planted signal | strengths 1, 2, 3; relative positions 0.3 and 0.7; signal and noise region; 3 seeds; tolerance of 1 bin and strict |
| Angle analysis | groups of 7 files per (material, distance); permutation null with 400 shuffles |
| 2-D CNN (range-Doppler maps) | 25 epochs, 3 seeds |
| 1-D CNN (range profiles) | 150 epochs |
| Verdict rule | PASS if lower bound of the 95 % interval of (method - random) is above 0; FAIL if the upper bound is below 0; otherwise INCONCLUSIVE |

All random seeds are fixed. Features are cached on disk, so the raw files are read once. The long trust-test part saves a file per split and resumes after an interruption.

## Data

The raw recordings (about 54 GB for porous and 72 GB for metal) and the feature caches are **not** in this repository because of their size.


