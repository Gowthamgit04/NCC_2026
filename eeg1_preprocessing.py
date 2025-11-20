#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings("ignore")


# In[ ]:


BASE_DIR = r"C:\summer project\eeg\New folder (2)"
OUTPUT_DIR = r"C:\summer project\eeg\processed_results_final"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Preprocessing
L_FREQ = 0.5
H_FREQ = 45.0
NOTCH_FREQ = 50.0
DOWNSAMPLE_TO = 250
RUN_ICA = False
ICA_N_COMPONENTS = 0.95
REJECT_PTP_UMV = 500.0

# Epoching
EPOCH_DURATION = 4.0
EPOCH_OVERLAP = 2.0

# Frequency bands
FREQ_BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 25),
    "gamma": (25, 45)
}

# PSD params
PSD_FMIN = 0.5
PSD_FMAX = 45.0
PSD_MAX_NPERSEG = 2048

print("=== Minimal EEG pipeline (cell-wise, hjorth: mobility+complexity only) ===")
print("BASE_DIR:", BASE_DIR)
print("OUTPUT_DIR:", OUTPUT_DIR)


# In[ ]:


def load_participants_metadata(base_dir):
    ppath = os.path.join(base_dir, "participants.tsv")
    if not os.path.exists(ppath):
        print(f" participants.tsv not found at {ppath}")
        return None
    df = pd.read_csv(ppath, sep="\t", dtype=str)
    # normalize participant_id column
    if 'participant_id' not in df.columns:
        if 'Participant' in df.columns:
            df = df.rename(columns={'Participant':'participant_id'})
        elif 'participant' in df.columns:
            df = df.rename(columns={'participant':'participant_id'})
    if 'participant_id' not in df.columns:
        raise ValueError("participants.tsv must contain a participant_id column")
    df['participant_id'] = df['participant_id'].astype(str)
    # normalize Group, Age, MMSE casing
    if 'group' in df.columns and 'Group' not in df.columns:
        df['Group'] = df['group']
    for alt in ('Age','age','AGE'):
        if alt in df.columns:
            df['Age'] = df[alt]
            break
    for alt in ('MMSE','mmse','Mmse'):
        if alt in df.columns:
            df['MMSE'] = df[alt]
            break
    
    if 'Group' in df.columns:
        df['Group'] = df['Group'].map({'A':'AD','C':'CN','F':'FTD'}).fillna(df['Group'])
    
    return df.set_index('participant_id', drop=False)


# In[ ]:


def find_subject_eeg_files(base_dir, df_part):
    subfolders = [d for d in os.listdir(base_dir) if d.startswith('sub-') and os.path.isdir(os.path.join(base_dir,d))]
    rows = []
    for sub in sorted(subfolders):
        if sub not in df_part.index:
            print(f" {sub} not in participants.tsv -> skipping")
            continue
        epath = os.path.join(base_dir, sub, "eeg")
        if not os.path.exists(epath):
            print(f" {sub} has no eeg folder -> skipping")
            continue
        set_files = [f for f in os.listdir(epath) if f.endswith('.set')]
        if not set_files:
            print(f" No .set in {epath} -> skipping")
            continue
        chosen = os.path.join(epath, set_files[0])
        rows.append({"subject_id": sub, "eeg_file": chosen})
    subj_df = pd.DataFrame(rows)
    subj_df.to_csv(os.path.join(OUTPUT_DIR, "subject_info.csv"), index=False)
    return subj_df


# In[ ]:


def hjorth_mobility_complexity(x):
    
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return 0.0, 0.0
    var_x = np.var(x)
    dx = np.diff(x)
    var_dx = np.var(dx)
    mobility = np.sqrt(var_dx / var_x) if var_x > 0 else 0.0
    # for complexity we need var of second derivative
    ddx = np.diff(dx) if dx.size > 1 else np.array([0.0])
    var_ddx = np.var(ddx) if ddx.size > 0 else 0.0
    mobility_dx = np.sqrt(var_ddx / var_dx) if var_dx > 0 else 0.0

    complexity = (mobility_dx / mobility) if (mobility > 0 and mobility_dx >= 0) else 0.0
    return mobility, complexity


# In[ ]:


def compute_rbp(x, sfreq):
    n = len(x)
    nperseg = min(PSD_MAX_NPERSEG, max(8, n))
    freqs, psd = welch(x, fs=sfreq, nperseg=nperseg)
    mask = (freqs >= PSD_FMIN) & (freqs <= PSD_FMAX)
    freqs = freqs[mask]; psd = psd[mask]
    total = np.trapz(psd, freqs) if freqs.size > 0 else 0.0
    out = {}
    for band, (bmin, bmax) in FREQ_BANDS.items():
        if freqs.size == 0:
            bp = 0.0
        else:
            band_mask = (freqs >= bmin) & (freqs <= bmax)
            bp = np.trapz(psd[band_mask], freqs[band_mask]) if band_mask.any() else 0.0
        out[f"rbp_{band}"] = (bp / total) if total > 0 else np.nan
    return out


# In[ ]:


def safe_mean(arr):
    a = np.array(arr, dtype=float)
    if a.size == 0:
        return np.nan
    return np.nanmean(a)


# In[ ]:


df_participants = load_participants_metadata(BASE_DIR)
if df_participants is None:
    raise SystemExit("participants.tsv required in BASE_DIR")

subject_info_df = find_subject_eeg_files(BASE_DIR, df_participants)
combined_epoch_rows = []

for idx, r in subject_info_df.iterrows():
    subj = r['subject_id']
    fpath = r['eeg_file']
    print(f"\n--- Processing {subj} ---")
    try:
        raw = mne.io.read_raw_eeglab(fpath, preload=True, verbose=False)
    except Exception as e:
        print("   Failed to read:", e)
        continue

    # Preprocessing: load, filter, notch
    try:
        raw.load_data()
        raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, verbose=False)
        raw.notch_filter(freqs=[NOTCH_FREQ], verbose=False)
    except Exception as e:
        print("   Filtering/notch warning:", e)

    # re-reference
    if 'A1' in raw.ch_names and 'A2' in raw.ch_names:
        try:
            raw.set_eeg_reference(['A1','A2'])
        except Exception:
            pass
    else:
        try:
            raw.set_eeg_reference('average', projection=False)
        except Exception:
            pass

    # downsample
    try:
        if DOWNSAMPLE_TO is not None and raw.info['sfreq'] > DOWNSAMPLE_TO:
            raw.resample(DOWNSAMPLE_TO, npad='auto')
    except Exception:
        pass

    sfreq = raw.info['sfreq']

    # quick annotation of bad short windows 
    try:
        win_s = 1.0; step = 0.5
        bad_onsets=[]; bad_durations=[]
        for start in np.arange(0, raw.times[-1]-win_s, step):
            s0 = int(start*sfreq); s1 = int((start+win_s)*sfreq)
            seg = raw.get_data(start=s0, stop=s1)
            if seg.size == 0: continue
            p2p = np.ptp(seg, axis=1)
            if np.any(p2p > REJECT_PTP_UMV):
                bad_onsets.append(float(start)); bad_durations.append(float(win_s))
        if bad_onsets:
            ann = mne.Annotations(onset=bad_onsets, duration=bad_durations,
                                  description=['BAD_artifact']*len(bad_onsets))
            raw.set_annotations(ann + raw.annotations)
    except Exception:
        pass

    
    if RUN_ICA:
        try:
            picks = mne.pick_types(raw.info, eeg=True, meg=False, eog=False)
            ica = mne.preprocessing.ICA(n_components=ICA_N_COMPONENTS, random_state=0, max_iter='auto')
            ica.fit(raw, picks=picks, verbose=False)
            eog_inds, scores = ica.find_bads_eog(raw, threshold=3.0)
            if eog_inds:
                ica.exclude = eog_inds
                ica.apply(raw)
        except Exception as e:
            print("   ICA failed/skipped:", e)

    # epoching
    try:
        epochs = mne.make_fixed_length_epochs(raw, duration=EPOCH_DURATION, overlap=EPOCH_OVERLAP, preload=True, verbose=False)
    except Exception as e:
        print("   Epoching failed:", e)
        continue

    n_epochs = len(epochs)
    print(f"  epochs: {n_epochs}, channels: {len(epochs.ch_names)}")

    # participant metadata 
    meta = df_participants.loc[subj].to_dict() if subj in df_participants.index else {}
    meta_age = meta.get('Age', np.nan)
    meta_group = meta.get('Group', np.nan)
    meta_mmse = meta.get('MMSE', np.nan)

    # per-epoch computation
    for ei in range(n_epochs):
        try:
            ep = epochs[ei]
            data = ep.get_data()[0]  
        except Exception as e:
            print("    Could not get epoch data:", e)
            continue

        # per-channel 
        ch_rbp = []
        ch_means = []; ch_stds = []; ch_vars = []; ch_ptps = []; ch_rms = []; ch_skews = []; ch_kurts = []
        ch_hj_mob = []; ch_hj_comp = []

        for ci in range(data.shape[0]):
            x = data[ci, :].astype(float)
            ch_means.append(np.mean(x))
            ch_stds.append(np.std(x))
            ch_vars.append(np.var(x))
            ch_ptps.append(np.ptp(x))
            ch_rms.append(np.sqrt(np.mean(x**2)))
            ch_skews.append(skew(x, bias=False))
            ch_kurts.append(kurtosis(x, bias=False))
            mobility, complexity = hjorth_mobility_complexity(x)   #  mobility & complexity
            ch_hj_mob.append(mobility)
            ch_hj_comp.append(complexity)
            rbp_res = compute_rbp(x, sfreq)
            ch_rbp.append(rbp_res)

        
        epoch_row = {
            "subject_id": subj,
            "epoch_index": ei,
            # rbp bands aggregated
            "rbp_delta": safe_mean([r.get("rbp_delta", np.nan) for r in ch_rbp]),
            "rbp_theta": safe_mean([r.get("rbp_theta", np.nan) for r in ch_rbp]),
            "rbp_alpha": safe_mean([r.get("rbp_alpha", np.nan) for r in ch_rbp]),
            "rbp_beta":  safe_mean([r.get("rbp_beta",  np.nan) for r in ch_rbp]),
            "rbp_gamma": safe_mean([r.get("rbp_gamma", np.nan) for r in ch_rbp]),
            # ratios 
            "theta_alpha": None,
            "slow_fast": None,
            # aggregated time stats
            "mean_mean": safe_mean(ch_means),
            "std_mean":  safe_mean(ch_stds),
            "var_mean":  safe_mean(ch_vars),
            "ptp_mean":  safe_mean(ch_ptps),
            "rms_mean":  safe_mean(ch_rms),
            "skew_mean": safe_mean(ch_skews),
            "kurtosis_mean": safe_mean(ch_kurts),
            # hjorth (mobility & complexity )
            "hj_mobility_mean": safe_mean(ch_hj_mob),
            "hj_mobility_std":  np.nanstd(ch_hj_mob),
            "hj_complexity_mean": safe_mean(ch_hj_comp),
            # metadata 
            "Age": meta_age,
            "Group": meta_group,
            "MMSE": meta_mmse
        }

        
        ta = epoch_row["rbp_theta"]
        aa = epoch_row["rbp_alpha"]
        da = epoch_row["rbp_delta"]
        be = epoch_row["rbp_beta"]
        # theta/alpha
        epoch_row["theta_alpha"] = (ta / (aa + 1e-12)) if (not np.isnan(ta) and not np.isnan(aa)) else np.nan
        # slow (delta+theta) / fast (alpha+beta)
        epoch_row["slow_fast"] = ((da + ta) / (aa + be + 1e-12)) if (not np.isnan(da) and not np.isnan(ta)) else np.nan

        combined_epoch_rows.append(epoch_row)

    # save per-subject epoch CSV
    subj_epoch_df = pd.DataFrame([r for r in combined_epoch_rows if r['subject_id']==subj])
    subj_csv = os.path.join(OUTPUT_DIR, f"{subj}_epochs_features.csv")
    subj_epoch_df.to_csv(subj_csv, index=False)
    print(f"  Saved per-subject epoch features: {subj_csv}")

# save combined CSV 
combined_epochs_csv = os.path.join(OUTPUT_DIR, "ALL_subjects_epochs_features_with_meta.csv")
pd.DataFrame(combined_epoch_rows).to_csv(combined_epochs_csv, index=False)
print("\n Saved combined epoch-level features:", combined_epochs_csv)

