#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")


# In[ ]:


INPUT_CSV = "file path"
OUTPUT_DIR =  "output file path"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_COL = "Group"         # label column name 
SUBJ_COL = "subject_id"     # subject id column name
EPOCH_COL = "epoch_index"   # epoch index column

RANDOM_STATE = 42
N_FOLDS = 10

PA_K = 3
KNN_K = 3

# splits counts 
MULTI_SPLIT_COUNTS = {
    'imb_1': {'AD': 36, 'CN': 10, 'FTD': 11},
    'imb_2': {'AD': 8,  'CN': 29, 'FTD': 11}
}


# In[ ]:


# -------------- HELPERS --------------
def normalize_label(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    if s.startswith("A"):
        return "AD"
    if s.startswith("F"):
        return "FTD"
    if s.startswith("C"):
        return "CN"
    return s

def vectorized_pa_scores(train_X, train_y, query_X, k=PA_K, eps=1e-9):
    train_X = np.asarray(train_X, dtype=float)
    query_X = np.asarray(query_X, dtype=float)
    train_y = np.asarray(train_y)
    classes = np.unique(train_y)
    nQ = query_X.shape[0]
    preds = np.empty(nQ, dtype=object)
    scores_list = [None] * nQ
    # pre-split training by class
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
            w = (T / T.sum()) if T.sum() != 0 else (np.ones_like(T)/T.size)
            agg_scores[cls] = float(np.dot(w, inv))
        preds[i] = max(agg_scores, key=agg_scores.get)
        scores_list[i] = agg_scores
    return preds, scores_list


# In[ ]:


def eval_sklearn_multiclass(model, X, y, subj_ids, n_splits=N_FOLDS, random_state=RANDOM_STATE):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    subj_ids = np.asarray(subj_ids)
    classes_global = np.unique(y)
    skf = StratifiedKFold(n_splits=min(n_splits, max(2, len(y)//2)), shuffle=True, random_state=random_state)

    y_true_all = []
    y_pred_all = []
    probs_all = []
    subj_all = []

    for train_idx, test_idx in skf.split(X, y):
        ytr, yte = y[train_idx], y[test_idx]
        if len(np.unique(ytr)) < 2:
            continue
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(X[train_idx]))
        Xte = sc.transform(imp.transform(X[test_idx]))

        m = model.__class__(**model.get_params())
        m.fit(Xtr, ytr)
        ypred = m.predict(Xte)

        
        if hasattr(m, "predict_proba"):
            pro = m.predict_proba(Xte)
            classes_fold = m.classes_
            aligned = np.zeros((pro.shape[0], len(classes_global)))
            for j, cls in enumerate(classes_fold):
                idx_global = int(np.where(classes_global == cls)[0])
                aligned[:, idx_global] = pro[:, j]
        else:
            
            try:
                dfun = m.decision_function(Xte)
                if dfun.ndim == 1:
                    probs_pos = 1.0 / (1.0 + np.exp(-dfun))
                    preds = m.predict(Xte)
                    aligned = np.zeros((len(preds), len(classes_global)))
                    for i, p in enumerate(preds):
                        idx_global = int(np.where(classes_global == p)[0])
                        aligned[i, idx_global] = probs_pos[i]
                else:
                    e = np.exp(dfun - np.max(dfun, axis=1, keepdims=True))
                    probs = e / np.sum(e, axis=1, keepdims=True)
                    classes_fold = m.classes_
                    aligned = np.zeros((probs.shape[0], len(classes_global)))
                    for j, cls in enumerate(classes_fold):
                        idx_global = int(np.where(classes_global == cls)[0])
                        aligned[:, idx_global] = probs[:, j]
            except Exception:
                preds = m.predict(Xte)
                aligned = np.zeros((len(preds), len(classes_global)))
                for i, p in enumerate(preds):
                    idx_global = int(np.where(classes_global == p)[0])
                    aligned[i, idx_global] = 1.0

        y_true_all.extend(yte.tolist())
        y_pred_all.extend(ypred.tolist())
        probs_all.append(aligned)
        subj_all.extend(subj_ids[test_idx].tolist())

    if len(probs_all) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    probs_concat = np.vstack(probs_all)
    return np.array(y_true_all), np.array(y_pred_all), probs_concat, np.array(subj_all)



# In[ ]:


def eval_pa_knn_multiclass(X, y, subj_ids, n_splits=N_FOLDS, random_state=RANDOM_STATE, k=PA_K):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    subj_ids = np.asarray(subj_ids)
    classes_global = np.unique(y)
    skf = StratifiedKFold(n_splits=min(n_splits, max(2, len(y)//2)), shuffle=True, random_state=random_state)

    y_true_all = []
    y_pred_all = []
    probs_all = []
    subj_all = []

    for train_idx, test_idx in skf.split(X, y):
        ytr, yte = y[train_idx], y[test_idx]
        if len(np.unique(ytr)) < 2:
            continue
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(X[train_idx]))
        Xte = sc.transform(imp.transform(X[test_idx]))

        preds_fold, scores_fold = vectorized_pa_scores(Xtr, ytr, Xte, k=k)
        aligned = np.zeros((len(scores_fold), len(classes_global)))
        for i, d in enumerate(scores_fold):
            vals = np.array([d.get(c, -np.inf) for c in classes_global], dtype=float)
            vals_safe = vals.copy()
            vals_safe[np.isneginf(vals_safe)] = -1e9
            e = np.exp(vals_safe - np.max(vals_safe))
            probs = e / np.sum(e)
            aligned[i, :] = probs

        y_true_all.extend(yte.tolist())
        y_pred_all.extend(preds_fold.tolist())
        probs_all.append(aligned)
        subj_all.extend(subj_ids[test_idx].tolist())

    if len(probs_all) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    probs_concat = np.vstack(probs_all)
    return np.array(y_true_all), np.array(y_pred_all), probs_concat, np.array(subj_all)


# In[ ]:


def sample_subjects_for_multiclass(df_all, counts_dict, random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    subj_df = df_all[[SUBJ_COL, LABEL_COL]].drop_duplicates().set_index(SUBJ_COL)
    selected = []
    for cls, n_req in counts_dict.items():
        pool = subj_df[subj_df[LABEL_COL] == cls].index.tolist()
        if len(pool) == 0:
            continue
        n_take = min(len(pool), int(n_req))
        sel = rng.choice(pool, size=n_take, replace=False).tolist()
        selected.extend(sel)
    # return unique list
    return list(dict.fromkeys(selected))


# In[ ]:


def plot_macro_ovr(y_true, probs, classes, ax=None):
    classes = np.array(classes)
    if ax is None:
        fig, ax = plt.subplots(figsize=(8,6))
    fpr_list = []; tpr_list = []; aucs = []
    for i, cls in enumerate(classes):
        ybin = (y_true == cls).astype(int)
        try:
            fpr, tpr, _ = roc_curve(ybin, probs[:, i])
            auc = roc_auc_score(ybin, probs[:, i])
        except Exception:
            fpr, tpr, auc = np.array([0.0,1.0]), np.array([0.0,1.0]), np.nan
        fpr_list.append(fpr); tpr_list.append(tpr); aucs.append(auc)
    all_fpr = np.unique(np.concatenate(fpr_list))
    mean_tpr = np.zeros_like(all_fpr)
    for fpr, tpr in zip(fpr_list, tpr_list):
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= len(classes)
    return all_fpr, mean_tpr, np.nanmean(aucs)


# In[ ]:


def plot_confusion(y_true, y_pred, classes, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close()


# In[ ]:


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    if LABEL_COL not in df.columns:
        raise ValueError(f"Label column '{LABEL_COL}' not found in CSV.")

    df[LABEL_COL] = df[LABEL_COL].apply(normalize_label)
    
    df = df[df[LABEL_COL].isin(['AD','CN','FTD'])].reset_index(drop=True)

    
    exclude = {LABEL_COL, SUBJ_COL, EPOCH_COL}
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [c for c in numeric_cols if c not in exclude]
    if len(features) == 0:
        raise ValueError("No numeric features auto-detected. Ensure CSV has numeric feature columns.")

    print(f"Auto-detected {len(features)} numeric features.")

    
    df = df.dropna(subset=features + [LABEL_COL, SUBJ_COL]).reset_index(drop=True)
    if df.shape[0] == 0:
        raise ValueError("No rows left after dropping NaNs for detected features & label/subject.")

    classes_global = np.unique(df[LABEL_COL].values)
    print("Classes present:", classes_global.tolist())

    # models
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=KNN_K),
        'SVM': SVC(kernel='rbf', probability=True, random_state=RANDOM_STATE),
        'GNB': GaussianNB(),
        'PA-KNN': None
    }

    # splits
    splits = {}
    splits['all'] = df[[SUBJ_COL, LABEL_COL]].drop_duplicates()[SUBJ_COL].tolist()
    for split_name, counts in MULTI_SPLIT_COUNTS.items():
        splits[split_name] = sample_subjects_for_multiclass(df, counts, random_state=RANDOM_STATE)

    summary_rows = []

    for split_name, subj_list in splits.items():
        print(f"\n--- Split: {split_name} | subjects: {len(subj_list)} ---")
        mask_subj = df[SUBJ_COL].isin(subj_list)
        df_split = df.loc[mask_subj].reset_index(drop=True)
        if df_split.shape[0] == 0:
            print(" No data for this split -> skipping")
            continue

        X = df_split[features].values
        y = df_split[LABEL_COL].values
        subj_ids = df_split[SUBJ_COL].values

        
        for name, model in models.items():
            print(" Running model:", name)
            if name == 'PA-KNN':
                y_true_e, y_pred_e, probs_e, subj_e = eval_pa_knn_multiclass(X, y, subj_ids, n_splits=N_FOLDS, random_state=RANDOM_STATE, k=PA_K)
            else:
                y_true_e, y_pred_e, probs_e, subj_e = eval_sklearn_multiclass(model, X, y, subj_ids, n_splits=N_FOLDS, random_state=RANDOM_STATE)

            if y_true_e.size == 0:
                print("  No valid folds for this model -> skipping save/metrics")
                continue

            
            df_epoch = pd.DataFrame({'subj': subj_e, 'y_true': y_true_e, 'y_pred': y_pred_e})
            
            for i, cls in enumerate(classes_global):
                
                if i < probs_e.shape[1]:
                    df_epoch[f'prob_{cls}'] = probs_e[:, i]
                else:
                    df_epoch[f'prob_{cls}'] = np.nan
            epoch_path = os.path.join(OUTPUT_DIR, f"{name}_split_{split_name}_epoch_preds.csv")
            df_epoch.to_csv(epoch_path, index=False)

            # subject aggregation 
            df_subj = df_epoch.groupby('subj').agg({
                'y_true': lambda s: s.mode().iloc[0],
                'y_pred': lambda s: s.mode().iloc[0],
                **{f'prob_{cls}': 'mean' for cls in classes_global}
            }).reset_index()
            subj_path = os.path.join(OUTPUT_DIR, f"{name}_split_{split_name}_subject_preds.csv")
            df_subj.to_csv(subj_path, index=False)

            # epoch-level metrics 
            acc_epoch = float(accuracy_score(y_true_e, y_pred_e))
            try:
                y_bin = label_binarize(y_true_e, classes=classes_global)
                roc_ovr_epoch = float(roc_auc_score(y_bin, probs_e, average='macro', multi_class='ovr'))
            except Exception:
                roc_ovr_epoch = np.nan

            # subject-level metrics
            y_true_s = df_subj['y_true'].values
            y_pred_s = df_subj['y_pred'].values
            probs_s = df_subj[[f'prob_{cls}' for cls in classes_global]].values if all(f'prob_{c}' in df_subj.columns for c in classes_global) else np.array([])
            acc_subj = float(accuracy_score(y_true_s, y_pred_s)) if y_true_s.size>0 else np.nan
            try:
                if probs_s.size>0:
                    y_bin_s = label_binarize(y_true_s, classes=classes_global)
                    roc_ovr_subj = float(roc_auc_score(y_bin_s, probs_s, average='macro', multi_class='ovr'))
                else:
                    roc_ovr_subj = np.nan
            except Exception:
                roc_ovr_subj = np.nan

            row = {
                'model': name,
                'split': split_name,
                'n_subjects': int(len(np.unique(subj_e))),
                'n_epochs': int(y_true_e.size),
                'epoch_accuracy': acc_epoch,
                'epoch_roc_ovr': roc_ovr_epoch,
                'subject_accuracy': acc_subj,
                'subject_roc_ovr': roc_ovr_subj
            }
            summary_rows.append(row)

            
            if split_name == 'all':
                # confusion matrix 
                cm_path = os.path.join(OUTPUT_DIR, f"{name}_confusion_all_epoch.png")
                plot_confusion(y_true_e, y_pred_e, classes_global, cm_path)

                
                fpr, tpr, auc_val = plot_macro_ovr(y_true_e, probs_e, classes_global)
                fig, ax = plt.subplots(figsize=(6,5))
                ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc_val:.3f})")
                ax.plot([0,1],[0,1],'k--', linewidth=1)
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title(f"Macro OVR ROC - {name}")
                ax.legend()
                plt.tight_layout()
                roc_path = os.path.join(OUTPUT_DIR, f"{name}_roc_all_epoch.png")
                fig.savefig(roc_path, dpi=200)
                plt.close(fig)

        

   

    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)
        df_sum.to_csv(os.path.join(OUTPUT_DIR, "multiclass_summary_all_splits.csv"), index=False)
        print("Saved summary:", os.path.join(OUTPUT_DIR, "multiclass_summary_all_splits.csv"))

    
    overlay_fig, overlay_ax = plt.subplots(figsize=(8,6))
    colors = ['C0','C1','C2','C3']
    plotted = 0
    for idx, name in enumerate(['KNN','SVM','GNB','PA-KNN']):
        epoch_path = os.path.join(OUTPUT_DIR, f"{name}_split_all_epoch_preds.csv")
        if not os.path.exists(epoch_path):
            continue
        dfp = pd.read_csv(epoch_path)
        
        prob_cols = [c for c in dfp.columns if c.startswith('prob_')]
        if len(prob_cols) == 0:
            continue
        
        classes_from_cols = [c.replace('prob_','') for c in prob_cols]
        probs_mat = np.vstack([dfp[c].values for c in prob_cols]).T
        y_true_all = dfp['y_true'].values
        try:
            fpr, tpr, auc_val = plot_macro_ovr(y_true_all, probs_mat, classes_from_cols)
            overlay_ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=colors[plotted % len(colors)], linewidth=2)
            plotted += 1
        except Exception:
            continue
    if plotted > 0:
        overlay_ax.plot([0,1],[0,1],'k--', linewidth=1)
        overlay_ax.set_xlabel("False Positive Rate")
        overlay_ax.set_ylabel("True Positive Rate")
        overlay_ax.set_title("ROC Overlay (macro OVR) - ALL split")
        overlay_ax.legend(loc='lower right')
        overlay_path = os.path.join(OUTPUT_DIR, "roc_overlay_all_models_allsplit.png")
        overlay_fig.savefig(overlay_path, dpi=300)
        plt.close(overlay_fig)
        print("Saved ROC overlay:", overlay_path)

    print("All done. Results saved in:", OUTPUT_DIR)

# %%
if __name__ == "__main__":
    main()

