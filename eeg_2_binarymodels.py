#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")


# In[ ]:


INPUT_CSV = "file path"
OUTPUT_DIR = "ouput file path"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_COL = "Group"
SUBJ_COL = "subject_id"
EPOCH_COL = "epoch_index"

RANDOM_STATE = 42
N_FOLDS = 10
EPS = 1e-6

# Baseline & PA-KNN settings
K_NEIGHBORS = 5              # KNN
PA_K = 5                     # PA-KNN k

# Models
def make_sklearn_models(random_state=RANDOM_STATE):
    return {
        'KNN': KNeighborsClassifier(n_neighbors=K_NEIGHBORS),
        'SVM': SVC(kernel='rbf', probability=True, random_state=random_state),
        'GNB': GaussianNB()
    }

# TASKS
TASKS = [
    ('AD_vs_FTD', 'AD', 'FTD', False),
    ('AD_vs_CN', 'AD', 'CN', False),
    ('FTD_vs_CN', 'FTD', 'CN', False)
]


TASK_SPLIT_COUNTS = {
    'AD_vs_FTD': {'imb_1': (36, 10), 'imb_2': (9, 23)},
    'AD_vs_CN' : {'imb_1': (36, 10), 'imb_2': (9, 29)},
    'FTD_vs_CN' : {'imb_1': (23, 8), 'imb_2': (10, 29)}
}


# In[ ]:


def normalize_label(g):
    if pd.isna(g): return np.nan
    s = str(g).strip().upper()
    if s.startswith('A'): return 'AD'
    if s.startswith('F'): return 'FTD'
    if s.startswith('C'): return 'CN'
    return s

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
        preds[i] = max(agg_scores, key=agg_scores.get)
        scores_list[i] = agg_scores
    return preds, scores_list


# In[ ]:


def compute_binary_metrics(y_true, y_pred, scores_list, positive_label):
    
    if y_true.size == 0:
        return None
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=positive_label, average='binary', zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=positive_label, average='binary', zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=positive_label, average='binary', zero_division=0)
    y_true_bin = np.array([1 if yt == positive_label else 0 for yt in y_true])
    y_pred_bin = np.array([1 if yp == positive_label else 0 for yp in y_pred])
    try:
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0,1]).ravel()
    except Exception:
        tn = fp = fn = tp = np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'specificity': float(specificity) if not np.isnan(specificity) else np.nan,
        'f1': float(f1),
        'roc_auc': np.nan,   
        'tn': int(tn) if not np.isnan(tn) else np.nan,
        'fp': int(fp) if not np.isnan(fp) else np.nan,
        'fn': int(fn) if not np.isnan(fn) else np.nan,
        'tp': int(tp) if not np.isnan(tp) else np.nan
    }


# In[ ]:


def get_subject_splits(df_task, classA, classB, task_name, random_state=RANDOM_STATE):
    """
    Returns dict of splits: 'all', 'imb_1', 'imb_2' .
    """
    rng = np.random.default_rng(random_state)
    subj_df = df_task[[SUBJ_COL, LABEL_COL]].drop_duplicates().set_index(SUBJ_COL)
    a_subj = subj_df[subj_df[LABEL_COL] == classA].index.tolist()
    b_subj = subj_df[subj_df[LABEL_COL] == classB].index.tolist()

    splits = {}
    splits['all'] = list(set(a_subj + b_subj))
    counts = TASK_SPLIT_COUNTS.get(task_name, {})
    for split in ['imb_1', 'imb_2']:
        if split in counts:
            na, nb = counts[split]
            na_use = min(max(0, int(na)), max(0, len(a_subj)))
            nb_use = min(max(0, int(nb)), max(0, len(b_subj)))
            As = a_subj.copy() if na_use >= len(a_subj) else rng.choice(a_subj, size=na_use, replace=False).tolist()
            Bs = b_subj.copy() if nb_use >= len(b_subj) else rng.choice(b_subj, size=nb_use, replace=False).tolist()
            splits[split] = list(set(As + Bs))
        else:
            splits[split] = list(set(a_subj + b_subj))
    return splits


# In[ ]:


def evaluate_model_pa_knn_cv(X, y, subj_ids, n_splits=N_FOLDS, random_state=RANDOM_STATE, pa_k=PA_K):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    subj_ids = np.asarray(subj_ids)
    skf = StratifiedKFold(n_splits=min(n_splits, max(2, len(y)//2)), shuffle=True, random_state=random_state)
    y_true_all, y_pred_all, scores_all, subj_all = [], [], [], []
    for train_idx, test_idx in skf.split(X, y):
        Xtr_raw, Xte_raw = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        subj_te = subj_ids[test_idx]
        if len(np.unique(ytr)) < 2:
            continue
        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(imputer.fit_transform(Xtr_raw))
        Xte = scaler.transform(imputer.transform(Xte_raw))
        preds_fold, scores_fold = vectorized_pa_scores(Xtr, ytr, Xte, k=pa_k)
        y_true_all.extend(yte.tolist())
        y_pred_all.extend(preds_fold.tolist())
        scores_all.extend(scores_fold)
        subj_all.extend(subj_te.tolist())
    return np.asarray(y_true_all), np.asarray(y_pred_all), scores_all, np.asarray(subj_all)


# In[ ]:


def evaluate_model_sklearn_cv(model, X, y, subj_ids, n_splits=N_FOLDS, random_state=RANDOM_STATE):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    subj_ids = np.asarray(subj_ids)
    skf = StratifiedKFold(n_splits=min(n_splits, max(2, len(y)//2)), shuffle=True, random_state=random_state)
    y_true_all, y_pred_all, scores_all, subj_all = [], [], [], []
    for train_idx, test_idx in skf.split(X, y):
        Xtr_raw, Xte_raw = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        subj_te = subj_ids[test_idx]
        if len(np.unique(ytr)) < 2:
            continue
        imputer = SimpleImputer(strategy='median')
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(imputer.fit_transform(Xtr_raw))
        Xte = scaler.transform(imputer.transform(Xte_raw))
        try:
            model.fit(Xtr, ytr)
        except Exception as e:
            print("Model fit failed:", e)
            continue
        ypred = model.predict(Xte)
        scores_fold = []
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(Xte)
                classes_fold = model.classes_
                for r in proba:
                    scores_fold.append({cls: float(score) for cls, score in zip(classes_fold, r)})
            except Exception:
                for p in ypred:
                    scores_fold.append({p: 1.0})
        elif hasattr(model, "decision_function"):
            try:
                dfun = model.decision_function(Xte)
                classes_fold = model.classes_
                if dfun.ndim == 1:
                    probs_pos = 1/(1+np.exp(-dfun))
                    for prob, pred in zip(probs_pos, ypred):
                        scores_fold.append({classes_fold[1]: float(prob), classes_fold[0]: float(1-prob)})
                else:
                    for row in dfun:
                        scores_fold.append({cls: float(val) for cls, val in zip(classes_fold, row)})
            except Exception:
                for p in ypred:
                    scores_fold.append({p: 1.0})
        else:
            for p in ypred:
                scores_fold.append({p: 1.0})

        y_true_all.extend(yte.tolist())
        y_pred_all.extend(ypred.tolist())
        scores_all.extend(scores_fold)
        subj_all.extend(subj_te.tolist())
    return np.asarray(y_true_all), np.asarray(y_pred_all), scores_all, np.asarray(subj_all)


# In[ ]:


if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV)

# drop duplicated columns 
if df.columns.duplicated().any():
    df = df.loc[:, ~df.columns.duplicated()]

df[LABEL_COL] = df[LABEL_COL].apply(normalize_label)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
exclude = {LABEL_COL, SUBJ_COL, EPOCH_COL}
features = [c for c in numeric_cols if c not in exclude]

if len(features) == 0:
    raise ValueError("No numeric features auto-detected in CSV. Check your columns.")

print(f"Auto-selected {len(features)} numeric feature columns.")
print("Example features:", features[:10])

required_cols_check = [LABEL_COL, SUBJ_COL]
missing_req = [c for c in required_cols_check if c not in df.columns]
if missing_req:
    raise ValueError(f"Missing required column(s) in CSV: {missing_req}")




# In[ ]:


def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)

def run_all():
    sk_models = make_sklearn_models(RANDOM_STATE)

    for task_name, pos_label, neg_label, _ in TASKS:
        print("\n" + "="*80)
        print("Task:", task_name)
        
        df_task = df[df[LABEL_COL].isin([pos_label, neg_label])].copy()

        task_out_dir = os.path.join(OUTPUT_DIR, task_name)
        safe_mkdir(task_out_dir)

        splits = get_subject_splits(df_task, pos_label, neg_label, task_name, random_state=RANDOM_STATE)
        subjects_info = {k: len(v) for k, v in splits.items()}
        print(" Subject counts used:", subjects_info)
        with open(os.path.join(task_out_dir, "subject_counts_used.txt"), "w") as fh:
            fh.write(str(subjects_info))

        summary_rows = []

        for split_name, subj_list in splits.items():
            print(f"\n Split: {split_name} | subjects: {len(subj_list)}")
            if len(subj_list) == 0:
                continue

            mask_subj = df_task[SUBJ_COL].isin(subj_list).values
            label_vals = df_task[LABEL_COL]
            if isinstance(label_vals, pd.DataFrame):
                label_vals = label_vals.iloc[:, 0]
            mask_label = label_vals.isin([pos_label, neg_label]).values
            mask = np.logical_and(mask_subj, mask_label)
            df_split = df_task.loc[mask].copy()
            if df_split.shape[0] == 0:
                print("  no epochs -> skipping")
                continue

            df_split = df_split.dropna(subset=features + [LABEL_COL]).reset_index(drop=True)
            if df_split.shape[0] == 0:
                print("  all rows dropped due to NaNs -> skipping")
                continue

            X_all = df_split[features].values
            y_all = df_split[LABEL_COL].values
            subj_all = df_split[SUBJ_COL].values
            n_epochs = df_split.shape[0]
            n_subjects = len(np.unique(subj_all))
            print(f"  epochs: {n_epochs}, subjects used: {n_subjects}")

            # run baselines (KNN, SVM, GNB)
            for mname, model in sk_models.items():
                print(f"   Running baseline: {mname}")
                y_t_m, y_p_m, scores_m, subj_m = evaluate_model_sklearn_cv(model, X_all, y_all, subj_all, n_splits=N_FOLDS, random_state=RANDOM_STATE)
                metrics_m = compute_binary_metrics(y_t_m, y_p_m, scores_m, positive_label=pos_label) or {}
                # save epoch-wise predictions
                pred_df_m = pd.DataFrame({
                    'subj': subj_m,
                    'y_true': y_t_m,
                    'y_pred': y_p_m,
                    'score_pos': [d.get(pos_label, np.nan) for d in scores_m]
                })
                pred_path_m = os.path.join(task_out_dir, f"{mname}_split_{split_name}_predictions_epochwise.csv")
                pred_df_m.to_csv(pred_path_m, index=False)

                # save epoch-wise metrics as a single-row CSV
                metrics_row_m = {
                    'model': mname,
                    'split': split_name,
                    'n_subjects': n_subjects,
                    'n_epochs': len(y_t_m),
                    **{k: metrics_m.get(k, np.nan) for k in ['accuracy','precision','recall','specificity','f1','roc_auc','tn','fp','fn','tp']},
                    'best_k': np.nan
                }
                metrics_path_m = os.path.join(task_out_dir, f"{mname}_split_{split_name}_metrics_epochwise.csv")
                pd.DataFrame([metrics_row_m]).to_csv(metrics_path_m, index=False)
                summary_rows.append(metrics_row_m)

            # PA-KNN 
            print(f"    Running PA-KNN with k={PA_K} ...")
            y_t_pa, y_p_pa, scores_pa, subj_pa = evaluate_model_pa_knn_cv(X_all, y_all, subj_all, n_splits=N_FOLDS, random_state=RANDOM_STATE, pa_k=PA_K)
            metrics_pa = compute_binary_metrics(y_t_pa, y_p_pa, scores_pa, positive_label=pos_label)
            if metrics_pa is None:
                print("    PA-KNN returned no valid folds -> skipping PA-KNN saving")
            else:
                pred_df_pa = pd.DataFrame({
                    'subj': subj_pa,
                    'y_true': y_t_pa,
                    'y_pred': y_p_pa,
                    'score_pos': [d.get(pos_label, np.nan) for d in scores_pa]
                })
                pred_path_pa = os.path.join(task_out_dir, f"PA-KNN_split_{split_name}_predictions_epochwise.csv")
                pred_df_pa.to_csv(pred_path_pa, index=False)

                metrics_row_pa = {
                    'model': 'PA-KNN',
                    'split': split_name,
                    'n_subjects': n_subjects,
                    'n_epochs': len(y_t_pa),
                    **{k: metrics_pa.get(k, np.nan) for k in ['accuracy','precision','recall','specificity','f1','roc_auc','tn','fp','fn','tp']},
                    'best_k': int(PA_K)
                }
                metrics_path_pa = os.path.join(task_out_dir, f"PA-KNN_split_{split_name}_metrics_epochwise.csv")
                pd.DataFrame([metrics_row_pa]).to_csv(metrics_path_pa, index=False)
                summary_rows.append(metrics_row_pa)

        # save summary 
        if len(summary_rows) > 0:
            df_summary = pd.DataFrame(summary_rows)
            cols_order = ['model','split','n_subjects','n_epochs','accuracy','precision','recall','specificity','f1','roc_auc','tn','fp','fn','tp','best_k']
            for c in cols_order:
                if c not in df_summary.columns:
                    df_summary[c] = np.nan
            df_summary = df_summary[cols_order]
            summary_csv_path = os.path.join(task_out_dir, f"{task_name}_summary_epochwise.csv")
            df_summary.to_csv(summary_csv_path, index=False)
            print(f"\nSaved task summary (epoch-wise) to: {summary_csv_path}")
        else:
            print("No summary rows for task:", task_name)
            print("\nAll done. Results saved under:", OUTPUT_DIR)


# In[ ]:


if __name__ == "__main__":
    run_all()

