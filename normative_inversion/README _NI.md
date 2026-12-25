# Brain age by normative inversion

Brain-age models trained with a squared-error loss regress to the mean: they overestimate the age of young subjects and
underestimate the age of old subjects. This code estimates brain age the other way round. It fits a normative model of
the MRI features given age in healthy controls, then, for each subject, finds the age that makes their features most
likely (maximum likelihood, flat prior on age). Each subject also gets an uncertainty: a standard error, a posterior
standard deviation and a 95% interval.

The `run_brain_age_filtered.py` script introduces an optional outlier exclusion procedure before model fitting and cross-validation.

## Setup

Python 3.10 or newer, with numpy and scipy (pytest for the tests). From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`. Run all commands below from this `brainage` folder.

All required dependencies are specified in the dedicated Conda environment file provided in this directory and can alternatively be directly installed by creating and activating the corresponding Conda environment before running the script.


## Run it on your own table

Save your data as a CSV file (Excel: *Save as* → CSV). One row per subject, one column per ROI measure, plus an age
column. Comma, semicolon and tab separators all work, as do decimal commas.

| Column | Required | Example |
|---|---|---|
| Age in years | yes | `Age` |
| One column per feature (ROI volume, R1, R2\*, ...) | yes | `Hippocampus_L`, `Thalamus_R`, ... |
| Subject ID | no (row number otherwise) | `Subject` |
| Group label, to separate controls from patients | no | `Group` with values `HC`, `PD` |
| Intracranial volume, for head-size correction | no | `ICV` |

Basic run, using all numeric columns as features:

```powershell
python run_brain_age.py my_table.csv --age-col Age --id-col Subject
```

Typical run for volumes, with patients in the same file:

```powershell
python run_brain_age.py my_table.csv --age-col Age --id-col Subject --group-col Group --train-groups HC --icv-col ICV --icv-adjust ratio --log --df auto
```

Only controls with a known age are used for training. Patients and subjects without an age are never used for
training; they are estimated with a model fitted on all controls.

### Command-line arguments

| Option | What it does |
|---|---|
| `--features "Hippo*,Thal*"` | Feature columns, comma-separated, wildcards allowed. Default: all numeric columns except ID, age, group and ICV. |
| `--exclude col1,col2` | Leave columns out of the default feature set. |
| `--group-col`, `--train-groups` | Group column and the value(s) that mark controls. |
| `--icv-col`, `--icv-adjust {residual,ratio,none}` | Head-size correction: regress ICV out (default) or divide by ICV. Fitted on training controls only. |
| `--log` | Log-transform the features. Recommended for volumes. |
| `--df 3` or `--df auto` | Flexibility of the age curves (spline degrees of freedom). `auto` picks 2–5 by held-out likelihood. |
| `--folds 10` | Cross-validation folds over the controls (balanced over age). |
| `--bootstrap 50` | Wider, better-calibrated intervals that include the uncertainty of the fitted curves. Slower. |
| `--out folder` | Output folder. Default: `results/run_<table name>`. |

### Outputs

| File | Contents |
|---|---|
| `predictions.csv` | Per subject: brain age (`brain_age_ni`), gap, SE, posterior SD, 95% interval (`hdr95`, two pieces if the likelihood has two peaks), two-peak flag, and ridge predictions for comparison. Controls get out-of-fold estimates. |
| `summary.txt` | MAE, RMSE, correlation, slope, correlation of gap with age, and mean gap per age bin, for normative inversion, ridge and ridge with linear bias correction. Also interval coverage. |
| `pred_vs_true.svg` | Predicted against true age for the three methods, with regression lines. |
| `normative_curves.svg` | Each feature against age with the fitted mean curve and 95% band. Check these for poor fits. |
| `df_selection.csv` | Only with `--df auto`: held-out likelihood per df. |

Read `summary.txt` first: a slope near 1 and a correlation of gap with age near 0 mean little regression to the mean.

## Outlier exclusion

An initial normative model is fitted to all eligible control subjects 
to estimate age-dependent mean curves and residual variability 
for each anatomical feature.

Subjects are evaluated based on their standardised residuals 
relative to the fitted normative distributions.

Outlier exclusion can be enabled using the following arguments:

| Argument | Description |
|---|---|
| `--exclude-outliers` | Enables outlier exclusion before cross-validation. |
| `--outlier-z` | Absolute standardised residual threshold (default: 1.96, corresponding to the marginal 95% reference bands). |
| `--outlier-min-rois` | Minimum number of ROIs exceeding the threshold for a subject to be excluded (default: 1). |

Example:

```bash
python run_brain_age_filtered.py data.csv \
    --age-col Age \
    --id-col Subject \
    --exclude-outliers \
    --outlier-z 1.96 \
    --outlier-min-rois 1 \
    --folds 5 \
    --out results_filtered
```

Following outlier exclusion, the retained subset is fixed and used 
for cross-validation. Normative models are refitted independently 
within each training fold, and brain age is estimated for the 
corresponding held-out subjects.

A final normative model is fitted to the entire retained subset.

## Outputs

Results are saved in the specified output directory.

| Output file | Description |
|---|---|
| `normative_curves_initial.svg` | Initial normative curves and 95% reference bands fitted before outlier exclusion. |
| `normative_curves.svg` | Updated normative curves and reference bands fitted to the retained subjects. |
| `excluded_subjects.csv` | List of excluded subjects, flagged ROIs and standardised residuals. |
| `retained_subjects.csv` | List of retained subjects and their assigned cross-validation folds. |
| `qc_final.csv` | Normative quality-control results, including subject retention status and ROI-specific residuals. |
| `predictions.csv` | Brain-age estimates, brain-age gaps and prediction uncertainty. |
| `pred_vs_true.svg` | Predicted versus chronological age scatter plots. |
| `summary.txt` | Experimental settings and performance metrics, including MAE, RMSE, Pearson's correlation and regression slope. |

The initial normative curves, excluded subjects and quality-control 
files are generated when outlier exclusion is enabled.


## Other scripts

| Script | What it does |
|---|---|
| `simulate_regression_to_mean.py` | Simulation check on synthetic R1, R2\* and QSM features: bias by age for ridge, ridge with linear correction, posterior mean and normative inversion. `--features {all,r1,r1_r2s}` selects feature sets. |
| `posterior_single_subject.py` | Per-subject posteriors for simulated subjects, and whether the 95% intervals contain the true age (`--bootstrap 100` for the bootstrap version). |
| `normative_inversion.py` | The estimator itself (`NormativeAgeInversion`), usable from your own Python code. |

Using the estimator directly:

```python
from normative_inversion import NormativeAgeInversion

model = NormativeAgeInversion(df=3).fit(X_controls, age_controls)    # X: subjects x features
brain_age, se = model.predict(X_new, return_std=True)
```

## Tests

```powershell
python -m pytest -q tests
```

## Method in short

1. **Normative model, fitted on controls.** For each feature, a natural cubic spline in age for the mean, and a noise SD
   that changes linearly with age. The correlation between features is estimated from the residuals and shrunk towards
   independence (Ledoit–Wolf).
2. **Inversion.** For a new subject, the log-likelihood of their features is computed on an age grid (0.1-year steps,
   10 years beyond the training range). The brain age is the age with the highest likelihood. The SE comes from the
   curvature of the likelihood at that peak. The posterior under a flat prior gives the SD and the 95% interval.
3. **Why it avoids regression to the mean.** A regression model returns the average age of controls with similar
   features, which is pulled towards the mean age of the training set. Inversion does not use the training age
   distribution, so where features carry little age information the interval widens instead of the estimate drifting
   to the mean.

Related methods: classical calibration (inverse regression), the Klemera–Doubal biological age method, and transition
analysis in skeletal age estimation.

## Notes

- **Never train on patients.** Use `--group-col` and `--train-groups` so that only controls enter the model.
- **Sample size.** With about 100 controls, keep to roughly 10–20 features; summing left and right helps. The summary
  warns when there are more features than one fifth of the number of controls.
- **Volumes.** Use `--log` and an ICV correction. Without the log, skewed measures such as ventricle volume are
  modelled poorly.
- **Ages outside the training range** are extrapolated linearly and less reliable.
