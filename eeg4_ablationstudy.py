#!/usr/bin/env python
# coding: utf-8

# In[6]:


import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
import warnings
warnings.filterwarnings("ignore")


# In[7]:


INPUT_CSV = "inputfilepath"
OUTPUT_DIR = "outputfilepath"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_COL = "Group"
RANDOM_STATE = 42
N_FOLDS = 10  # StratifiedKFold folds
KNN_K = 3
PA_K = 3
EPS = 1e-9

# Full feature list 
ALL_FEATURES = [
    'rbp_delta', 'rbp_theta', 'rbp_alpha', 'rbp_beta', 'rbp_gamma',
    'theta_alpha', 'slow_fast', 'mean_mean', 'std_mean', 'var_mean',
    'rms_mean', 'ptp_mean', 'skew_mean', 'kurtosis_mean',
    'hj_mobility_mean', 'hj_mobility_std', 'hj_complexity_mean',
    'Age', 'MMSE'
]


# ---------------- Feature subsets for ablation  ----------------
FEATURE_SETS = {
    'PSD_only': [
        'rbp_delta', 'rbp_theta', 'rbp_alpha', 'rbp_beta', 'rbp_gamma', 'theta_alpha'
    ],

    'Time_hjorth': [
        'mean_mean', 'std_mean', 'var_mean', 'rms_mean', 'ptp_mean',
        'skew_mean', 'kurtosis_mean', 'hj_mobility_mean', 'hj_mobility_std', 'hj_complexity_mean'
    ],

    'RBP_time_hjorth_base': [
        'rbp_delta', 'rbp_theta', 'rbp_alpha', 'rbp_beta', 'rbp_gamma',
        'mean_mean', 'std_mean', 'var_mean', 'rms_mean', 'ptp_mean',
        'skew_mean', 'kurtosis_mean', 'hj_mobility_mean', 'hj_mobility_std', 'hj_complexity_mean'
    ],

    'RBP_time_hjorth_with_MMSE': [
        'rbp_delta', 'rbp_theta', 'rbp_alpha', 'rbp_beta', 'rbp_gamma',
        'mean_mean', 'std_mean', 'var_mean', 'rms_mean', 'ptp_mean',
        'skew_mean', 'kurtosis_mean', 'hj_mobility_mean', 'hj_mobility_std', 'hj_complexity_mean', 'MMSE'
    ],

    'All_features': ALL_FEATURES
}


# In[ ]:


def make_models():
    return {
        'KNN': KNeighborsClassifier(n_neighbors=KNN_K),
        'SVM': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
        'GNB': GaussianNB(),
        'PA-KNN': None  
    }


# In[ ]:


# ---------------- Utility: PA-KNN 
def vectorized_pa_scores(train_X, train_y, query_X, k=PA_K, eps=EPS):
    train_X = np.asarray(train_X, dtype=float)
    query_X = np.asarray(query_X, dtype=float)
    train_y = np.asarray(train_y)
    classes = np.unique(train_y)
    nQ = query_X.shape[0]
    preds = np.empty(nQ, dtype=object)
    scores_list = [None] * nQ
    class_dict = {cls: train_X[train_y == cls] for cls in classes}
    for i in range(nQ):
        x = query_X[i]
        agg_scores = {}
        for cls, Xc in class_dict.items():
            if Xc.size == 0:
                agg_scores[cls] = -np.inf
                continue
            d = np.linalg.norm(Xc - x, axis=1)
            d_sorted = np.sort(d)[:k]
            if d_sorted.size == 0:
                agg_scores[cls] = -np.inf
                continue
            inv = 1.0 / (d_sorted + eps)
            if inv.size == 1:
                T = np.array([1.0])
            else:
                T = np.cumprod(np.concatenate(([1.0], inv[:-1])))
            if T.sum() == 0:
                w = np.ones_like(T) / T.size
            else:
                w = T / T.sum()
            agg_scores[cls] = float(np.dot(w, inv))
        pred = max(agg_scores, key=agg_scores.get)
        preds[i] = pred
        scores_list[i] = agg_scores
    return preds, scores_list


# In[ ]:


def multiclass_specificity_macro(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    spec_list = []
    for i, cls in enumerate(classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        spec_list.append(spec)
    return np.nanmean(spec_list)


# In[ ]:


def compute_fold_metrics_multiclass(y_true, y_pred, probs, classes):
    if y_true.size == 0:
        return None
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    spec = multiclass_specificity_macro(y_true, y_pred, classes)
    try:
        y_bin = label_binarize(y_true, classes=classes)
        roc_ovr = roc_auc_score(y_bin, probs, average='macro', multi_class='ovr')
    except Exception:
        roc_ovr = np.nan
    return {
        'accuracy': float(acc),
        'precision_macro': float(prec),
        'recall_macro': float(rec),
        'f1_macro': float(f1),
        'specificity_macro': float(spec) if not np.isnan(spec) else np.nan,
        'roc_ovr': float(roc_ovr) if not np.isnan(roc_ovr) else np.nan
    }


# In[ ]:


def run_ablation():
    df = pd.read_csv(INPUT_CSV)
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip().str.upper().map(
        lambda s: 'AD' if s.startswith('A') else ('FTD' if s.startswith('F') else ('CN' if s.startswith('C') else s))
    )
    df = df[df[LABEL_COL].isin(['AD','FTD','CN'])].reset_index(drop=True)

    available_feats = set(df.columns)
    for name, flist in FEATURE_SETS.items():
        missing = [f for f in flist if f not in available_feats]
        if missing:
            raise ValueError(f"Feature set '{name}' missing columns: {missing}")

    models = make_models()
    classes = np.array(['AD','CN','FTD'])

    summary_rows = []

    for fs_name, flist in FEATURE_SETS.items():
        print(f"\n=== Feature set: {fs_name} ({len(flist)} features) ===")
        X_all = df[flist].values
        y_all = df[LABEL_COL].values

        skf = StratifiedKFold(n_splits=min(N_FOLDS, max(2, len(y_all)//2)), shuffle=True, random_state=RANDOM_STATE)

        per_model_fold_metrics = {mname: [] for mname in models.keys()}

        fold_idx = 0
        for train_idx, test_idx in skf.split(X_all, y_all):
            fold_idx += 1
            Xtr_raw, Xte_raw = X_all[train_idx], X_all[test_idx]
            ytr, yte = y_all[train_idx], y_all[test_idx]

            imputer = SimpleImputer(strategy='median')
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(imputer.fit_transform(Xtr_raw))
            Xte = scaler.transform(imputer.transform(Xte_raw))

            for mname, model in models.items():
                if mname == 'PA-KNN':
                    continue
                m = model.__class__(**{k:v for k,v in model.get_params().items() if k in model.get_params()})
                try:
                    m.fit(Xtr, ytr)
                except Exception as e:
                    print(f"Model {mname} failed to fit on fold {fold_idx}: {e}")
                    continue
                y_pred = m.predict(Xte)
                if hasattr(m, "predict_proba"):
                    proba = m.predict_proba(Xte)
                    classes_fold = m.classes_
                    p_aligned = np.zeros((proba.shape[0], len(classes)))
                    for j, cls in enumerate(classes_fold):
                        idx = int(np.where(classes == cls)[0])
                        p_aligned[:, idx] = proba[:, j]
                else:
                    p_aligned = np.zeros((len(y_pred), len(classes)))
                    for i,p in enumerate(y_pred):
                        idx = int(np.where(classes == p)[0])
                        p_aligned[i, idx] = 1.0
                metrics = compute_fold_metrics_multiclass(yte, y_pred, p_aligned, classes)
                per_model_fold_metrics[mname].append(metrics)

            y_pred_pa, scores_pa = vectorized_pa_scores(Xtr, ytr, Xte, k=PA_K)
            probs_pa = np.zeros((len(scores_pa), len(classes)))
            for i, d in enumerate(scores_pa):
                vals = np.array([d.get(c, -np.inf) for c in classes], dtype=float)
                vals_safe = vals.copy()
                vals_safe[np.isneginf(vals_safe)] = -1e9
                e = np.exp(vals_safe - np.max(vals_safe))
                probs = e / (np.sum(e) + 1e-12)
                probs_pa[i, :] = probs
            metrics_pa = compute_fold_metrics_multiclass(yte, y_pred_pa, probs_pa, classes)
            per_model_fold_metrics['PA-KNN'].append(metrics_pa)

            print(f" fold {fold_idx} done (n_train={len(train_idx)}, n_test={len(test_idx)})")

        for mname in per_model_fold_metrics.keys():
            folds = [f for f in per_model_fold_metrics[mname] if f is not None]
            if len(folds) == 0:
                continue
            def arr(metric_name):
                vals = [f[metric_name] for f in folds]
                return np.array(vals, dtype=float)
            row = {
                'feature_set': fs_name,
                'model': mname,
                'n_folds': len(folds),
                'n_samples': int(len(y_all))
            }
            for key in ['accuracy','precision_macro','recall_macro','f1_macro','specificity_macro','roc_ovr']:
                a = arr(key)
                row[f'{key}_mean'] = float(np.nanmean(a))
                row[f'{key}_std'] = float(np.nanstd(a, ddof=0))
            summary_rows.append(row)

            per_fold_df = pd.DataFrame(folds)
            per_fold_df.index = np.arange(1, per_fold_df.shape[0]+1)
            per_fold_df.to_csv(os.path.join(OUTPUT_DIR, f"{fs_name}__{mname}__per_fold_metrics.csv"), index_label='fold')

    df_sum = pd.DataFrame(summary_rows)
    cols = ['feature_set','model','n_samples','n_folds'] + \
           [c for metric in ['accuracy','precision_macro','recall_macro','f1_macro','specificity_macro','roc_ovr'] for c in (f'{metric}_mean', f'{metric}_std')]
    df_sum = df_sum[cols]
    df_sum.to_csv(os.path.join(OUTPUT_DIR, "ablation_summary.csv"), index=False)
    print("\nAblation study finished. Summary saved to:", os.path.join(OUTPUT_DIR, "ablation_summary.csv"))
    print("Per-fold CSVs are in:", OUTPUT_DIR)

# %%
if __name__ == "__main__":
    run_ablation()

