# Train–Test Contamination Experiment

Supporting code for the seminar paper *Data Leakage in Machine Learning* (Open University of Israel, course 20954).

## What it does

The experiment measures how train–test contamination inflates reported performance, and how the effect depends on model capacity.

- **Data:** synthetic. Each sample has 20 random binary features and a random binary label, with 1,000 training and 1,000 test samples. The label is independent of the features, so the true accuracy is 50% (AUC 0.5), and any score above that comes from leakage.
- **Contamination:** a share of the training rows is replaced with exact copies of test rows (features and labels), at 0%, 5%, 10%, 20%, 30%, 50%, 75% and 100%.
- **Models (scikit-learn):** logistic regression, a decision tree of depth 3, and AdaBoost with single-split trees (low capacity); an MLP, a random forest, an unlimited decision tree, and AdaBoost with depth-5 trees (high capacity).
- **Metrics:** accuracy and AUC on the full test set, plus accuracy on the leaked and clean test rows separately. Each value is the mean of 20 repetitions with freshly generated data.

## Main result

![Accuracy and AUC vs contamination](accuracy_vs_contamination.png)

High-capacity models answer every leaked test row correctly and stay at chance on the clean rows, so their accuracy follows 0.5 + 0.5 × contamination. Low-capacity models reach only 56–57% even when the whole training set is copied from the test set.

## Files

| File | Content |
|---|---|
| `leakage_experiment.py` | Runs the experiment and writes the result files |
| `plot_results.py` | Draws the figure from `results_summary.csv` |
| `results_raw.csv` | One row per repetition, model and contamination level |
| `results_summary.csv` | Means and standard deviations over the 20 repetitions |
| `accuracy_vs_contamination.png` | The figure used in the paper |

## How to run

```bash
pip install -r requirements.txt
python leakage_experiment.py .
python plot_results.py .
```

The full run takes a few minutes on a laptop. To add or rerun a single model and merge it into the existing results, set the `ONLY` environment variable to the model's name, for example `ONLY="AdaBoost (depth-5 trees)"`.

## Extension: four more leakage types

The same idea (random labels, so the true accuracy is 50%) applied to four more types from the Kapoor & Narayanan taxonomy, on the same 7 models with 20 repetitions each. The features are continuous (standard normal) here, so that preprocessing and feature selection behave as on real measurements.

| Type | Leaky pipeline | Clean pipeline | Varied |
|---|---|---|---|
| L1.3 Feature selection | The 20 features most associated with the label are chosen on train + test | Chosen on the training set only | Number of candidate features (20 to 2,000) |
| L1.2 Preprocessing | Standardization, mean imputation (20% missing) or PCA fitted on train + test | Fitted on the training set only | The preprocessing step |
| L3.2 Repeated subjects | 2,000 records split at random, so a subject can be on both sides | Split by subject | Records per subject (1 to 20) |
| L2 Label-encoding feature | One extra feature agrees with the label in a share of the rows | No clean version: without the feature the score is 50% | Agreement (50% to 100%) |

![Four leakage types](leakage_types.png)

```bash
python leakage_types_experiment.py .          # all four; or name some, e.g. ... . preprocessing
python plot_leakage_types.py .
```

Outputs: `types_raw_<experiment>.csv` (one row per repetition, setting and model), `types_summary.csv` (means and standard deviations) and `leakage_types.png`. The feature selection experiment is the slowest, about half an hour on a laptop.
