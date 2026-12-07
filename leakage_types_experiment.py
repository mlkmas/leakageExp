"""
Extension: four more leakage types from the Kapoor & Narayanan taxonomy, on random data.

As in the contamination experiment, the label is random and independent of the
features, so the true accuracy is 50% (AUC 0.5) and any score above that comes
from leakage. Features are continuous (standard normal) so that preprocessing
and feature selection behave as they would on real measurements.

Experiments (each run on the same 7 models, 20 repetitions):
  L1.3  feature_selection  Pick the 20 features most associated with the label out
                           of M candidates. Leaky: selection on train + test.
                           Clean: selection on the training set only.
  L1.2  preprocessing      Standardization, mean imputation (20% missing values) or
                           PCA (10 components). Leaky: fitted on train + test.
                           Clean: fitted on the training set only.
  L3.2  repeated_subjects  2,000 records from subjects with r records each; every
                           subject has one random label. Leaky: records split at
                           random. Clean: subjects split, so no subject is on both sides.
  L2    label_feature      20 random features plus one feature that agrees with the
                           label in a share a of the rows (a = 0.5 carries no information).

Usage:  python leakage_types_experiment.py <out_dir> [experiment ...]
Output: types_raw_<experiment>.csv per experiment, and types_summary.csv
"""
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
EXPERIMENTS = sys.argv[2:] or ["feature_selection", "preprocessing", "repeated_subjects", "label_feature"]
N_TRAIN, N_TEST, N_FEATURES = 1000, 1000, 20
SEEDS = range(20)


def models(seed):
    return {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Shallow tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "AdaBoost (stumps)": AdaBoostClassifier(n_estimators=100, random_state=seed),
        "AdaBoost (depth-5 trees)": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=5),
                                                       n_estimators=100, random_state=seed),
        "Deep tree (unlimited)": DecisionTreeClassifier(random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "Neural network (MLP)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=seed),
    }


def evaluate(rows, base, seed, X_tr, y_tr, X_te, y_te, flag=None):
    """Fit every model and record test scores. flag marks test rows whose information leaked."""
    for name, m in models(seed).items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        proba = m.predict_proba(X_te)[:, 1]
        r = dict(base, seed=seed, model=name,
                 accuracy=accuracy_score(y_te, pred), auc=roc_auc_score(y_te, proba))
        if flag is not None:
            r["acc_leaked_rows"] = accuracy_score(y_te[flag], pred[flag]) if flag.any() else np.nan
            r["acc_clean_rows"] = accuracy_score(y_te[~flag], pred[~flag]) if (~flag).any() else np.nan
        rows.append(r)


def random_split(rng, n_features):
    X = rng.standard_normal((N_TRAIN + N_TEST, n_features))
    y = rng.integers(0, 2, size=N_TRAIN + N_TEST)
    return X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:]


# ----------------------------------------------------------------------------- L1.3
def feature_selection(rows, seed):
    for m_cand in [20, 50, 100, 200, 500, 1000, 2000]:
        rng = np.random.default_rng([seed, m_cand])
        X_tr, y_tr, X_te, y_te = random_split(rng, m_cand)
        for cond in ["leaky", "clean"]:
            sel = SelectKBest(f_classif, k=N_FEATURES)
            if cond == "leaky":
                sel.fit(np.vstack([X_tr, X_te]), np.concatenate([y_tr, y_te]))
            else:
                sel.fit(X_tr, y_tr)
            evaluate(rows, {"experiment": "feature_selection", "level": m_cand, "condition": cond},
                     seed, sel.transform(X_tr), y_tr, sel.transform(X_te), y_te)


# ----------------------------------------------------------------------------- L1.2
def preprocessing(rows, seed):
    steps = {
        "Standardization": lambda: StandardScaler(),
        "Mean imputation": lambda: SimpleImputer(strategy="mean"),
        "PCA (10 components)": lambda: PCA(n_components=10, random_state=seed),
    }
    for step_name, make in steps.items():
        rng = np.random.default_rng([seed, len(step_name)])
        X_tr, y_tr, X_te, y_te = random_split(rng, N_FEATURES)
        if step_name == "Mean imputation":  # 20% of the values are missing
            X_tr = np.where(rng.random(X_tr.shape) < 0.2, np.nan, X_tr)
            X_te = np.where(rng.random(X_te.shape) < 0.2, np.nan, X_te)
        for cond in ["leaky", "clean"]:
            step = make()
            step.fit(np.vstack([X_tr, X_te]) if cond == "leaky" else X_tr)
            evaluate(rows, {"experiment": "preprocessing", "level": step_name, "condition": cond},
                     seed, step.transform(X_tr), y_tr, step.transform(X_te), y_te)


# ----------------------------------------------------------------------------- L3.2
def repeated_subjects(rows, seed):
    n_total = N_TRAIN + N_TEST
    for r in [1, 2, 4, 5, 10, 20]:  # divisors of 2,000, so every subject has exactly r records
        rng = np.random.default_rng([seed, r])
        n_subj = n_total // r
        centers = rng.standard_normal((n_subj, N_FEATURES))      # each subject's typical values
        labels = rng.integers(0, 2, size=n_subj)                 # one random label per subject
        subj = np.repeat(np.arange(n_subj), r)
        X = centers[subj] + 0.5 * rng.standard_normal((n_total, N_FEATURES))  # record-level noise
        y = labels[subj]
        for cond in ["leaky", "clean"]:
            if cond == "leaky":                                   # split records
                perm = rng.permutation(n_total)
                tr, te = perm[:N_TRAIN], perm[N_TRAIN:]
            else:                                                 # split subjects
                s_perm = rng.permutation(n_subj)
                test_subj = s_perm[: n_subj // 2]
                te = np.flatnonzero(np.isin(subj, test_subj))
                tr = np.flatnonzero(~np.isin(subj, test_subj))
            seen = np.isin(subj[te], subj[tr])                    # test records whose subject is in training
            evaluate(rows, {"experiment": "repeated_subjects", "level": r, "condition": cond,
                            "share_seen": seen.mean()},
                     seed, X[tr], y[tr], X[te], y[te], flag=seen)


# ----------------------------------------------------------------------------- L2
def label_feature(rows, seed):
    for a in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]:
        rng = np.random.default_rng([seed, int(a * 100)])
        X_tr, y_tr, X_te, y_te = random_split(rng, N_FEATURES)

        def proxy(y):  # agrees with the label in a share a of the rows
            return np.where(rng.random(len(y)) < a, y, 1 - y)[:, None]

        evaluate(rows, {"experiment": "label_feature", "level": a, "condition": "leaky"},
                 seed, np.hstack([X_tr, proxy(y_tr)]), y_tr, np.hstack([X_te, proxy(y_te)]), y_te)


RUN = {"feature_selection": feature_selection, "preprocessing": preprocessing,
       "repeated_subjects": repeated_subjects, "label_feature": label_feature}

for exp in EXPERIMENTS:
    rows = []
    for seed in SEEDS:
        RUN[exp](rows, seed)
        print(f"{exp}: seed {seed} done", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/types_raw_{exp}.csv", index=False)

# summary over every experiment that has results so far
raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/types_raw_*.csv"))], ignore_index=True)
raw["level"] = raw["level"].astype(str)
agg = {"accuracy_mean": ("accuracy", "mean"), "accuracy_sd": ("accuracy", "std"),
       "auc_mean": ("auc", "mean"), "auc_sd": ("auc", "std")}
for col in ["acc_leaked_rows", "acc_clean_rows", "share_seen"]:
    if col in raw:
        agg[col] = (col, "mean")
summary = raw.groupby(["experiment", "level", "condition", "model"], sort=False).agg(**agg).reset_index()
summary.to_csv(f"{OUT}/types_summary.csv", index=False)
print(summary.round(3).to_string())
