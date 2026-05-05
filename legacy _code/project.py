"""
GLOBEM Personalized Anomaly Detection Pipeline
================================================
Early warning system for depression deterioration using wearable data.

Concept:
  1. Learn each participant's personal baseline (weeks 1-3)
  2. Flag days where behaviour deviates significantly from that baseline
  3. Test whether anomaly flags predict upcoming PHQ score worsening

Dataset: GLOBEM (PhysioNet - requires free credentialed account)
  https://physionet.org/content/globem/1.1/

Key features used (Fitbit-based, closest to Apple Watch):
  - Sleep: total sleep duration, restless episodes, time in bed
  - Activity: step count, active minutes, sedentary minutes
  - Heart rate: resting HR (if available in your chosen GLOBEM year)
>
Setup:
  pip install pandas numpy scikit-learn torch matplotlib seaborn tqdm
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────

# Update this to where you downloaded GLOBEM
DATA_ROOT = "./globem_data"

# Dataset year to use (INS-W_1 through INS-W_4 in GLOBEM)
DATASET = "INS-W_2"

# Features to use — these are the Fitbit columns available in GLOBEM
# Adjust column names to match the actual rapids.csv columns after loading
FITBIT_SLEEP_FEATURES = [
    "fitbit_sleep_summary_main_SUMDURATION_sleep",     # total sleep minutes
    "fitbit_sleep_summary_main_SUMDURATION_in_bed",    # total time in bed
    "fitbit_sleep_summary_main_COUNTEPISODE_restless", # restless episodes
    "fitbit_sleep_summary_main_SUMDURATION_restless",  # restless duration
]

FITBIT_STEPS_FEATURES = [
    "fitbit_steps_summary_SUMSTEPS",          # total daily steps
    "fitbit_steps_summary_ACTIVEMINUTES",     # active minutes
]

ALL_FEATURES = FITBIT_SLEEP_FEATURES + FITBIT_STEPS_FEATURES

# Anomaly detection settings
BASELINE_WEEKS = 3        # weeks used to learn personal normal
WINDOW_SIZE = 7           # days of history fed into autoencoder
ANOMALY_PERCENTILE = 90   # reconstruction error threshold (top 10% = anomaly)

# PHQ deterioration threshold — PHQ-4 ranges 0-12; a 2+ point increase = worsening
PHQ_DETERIORATION_THRESHOLD = 2

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_globem(data_root: str, dataset: str):
    """
    Load GLOBEM feature data and PHQ survey labels.
    
    After downloading from PhysioNet, your folder structure should be:
      globem_data/
        INS-W_2/
          FeatureData/
            rapids.csv          <- daily wearable features per participant
          SurveyData/
            dep_weekly.csv      <- weekly PHQ depression labels
    """
    feature_path = os.path.join(data_root, dataset, "FeatureData", "rapids.csv")
    survey_path  = os.path.join(data_root, dataset, "SurveyData", "dep_weekly.csv")

    if not os.path.exists(feature_path):
        raise FileNotFoundError(
            f"Could not find {feature_path}\n"
            "Please download GLOBEM from https://physionet.org/content/globem/1.1/\n"
            "and set DATA_ROOT to point to the extracted folder."
        )

    features_df = pd.read_csv(feature_path, parse_dates=["date"])
    survey_df   = pd.read_csv(survey_path,  parse_dates=["date"])

    print(f"Loaded {len(features_df)} feature rows, {features_df['pid'].nunique()} participants")
    print(f"Loaded {len(survey_df)} survey rows")
    return features_df, survey_df


def select_features(features_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Keep only the wearable features we care about + identifier columns."""
    available = [c for c in feature_cols if c in features_df.columns]
    missing   = [c for c in feature_cols if c not in features_df.columns]

    if missing:
        print(f"Warning: {len(missing)} requested features not found in data:")
        for m in missing:
            print(f"  - {m}")
        print("Using available features only.\n")

    # Auto-discover Fitbit columns if none of our predefined ones exist
    if not available:
        print("Auto-discovering Fitbit columns...")
        available = [c for c in features_df.columns
                     if "fitbit" in c.lower() and "steps" in c.lower()
                     or "fitbit" in c.lower() and "sleep" in c.lower()]
        print(f"Found {len(available)} Fitbit columns.")

    keep = ["pid", "date"] + available
    return features_df[keep].copy(), available


# ─────────────────────────────────────────────
# 2. PERSONAL BASELINE + NORMALISATION
# ─────────────────────────────────────────────

def split_baseline_and_test(df: pd.DataFrame, baseline_weeks: int = 3):
    """
    For each participant split their data into:
      - baseline period (first N weeks) for learning normal behaviour
      - test period (remaining weeks) for anomaly evaluation
    """
    baseline_days = baseline_weeks * 7
    baseline_rows, test_rows = [], []

    for pid, group in df.groupby("pid"):
        group = group.sort_values("date").reset_index(drop=True)
        baseline_rows.append(group.iloc[:baseline_days])
        if len(group) > baseline_days:
            test_rows.append(group.iloc[baseline_days:])

    baseline_df = pd.concat(baseline_rows, ignore_index=True)
    test_df     = pd.concat(test_rows,     ignore_index=True)
    return baseline_df, test_df


def fit_personal_scalers(baseline_df: pd.DataFrame, feature_cols: list) -> dict:
    """
    Fit a StandardScaler per participant on their baseline period.
    This is the key personalisation step — each person's normal is different.
    """
    scalers = {}
    for pid, group in baseline_df.groupby("pid"):
        scaler = StandardScaler()

        # Work on a copy of the feature columns
        vals = group[feature_cols].copy()

        # Try to coerce columns to numeric where possible
        def _coerce_series(s: pd.Series) -> pd.Series:
            if np.issubdtype(s.dtype, np.number):
                return s.astype(float)
            # first try numeric coercion
            n = pd.to_numeric(s, errors="coerce")
            if not n.isna().all():
                return n
            # fall back to categorical codes (preserves ordering as integers)
            cat = s.astype("category")
            codes = cat.cat.codes.replace(-1, np.nan).astype(float)
            return codes

        vals = vals.apply(_coerce_series)

        # Fill remaining missing values with per-column median
        vals = vals.fillna(vals.median())

        scaler.fit(vals.values)
        scalers[pid] = scaler
    return scalers


def apply_personal_scalers(df: pd.DataFrame, scalers: dict,
                           feature_cols: list) -> pd.DataFrame:
    """Normalise each participant's data using their personal scaler."""
    scaled_parts = []
    for pid, group in df.groupby("pid"):
        if pid not in scalers:
            continue
        group = group.copy().sort_values("date")

        vals = group[feature_cols].copy()

        # reuse same coercion logic as when fitting
        def _coerce_series(s: pd.Series) -> pd.Series:
            if np.issubdtype(s.dtype, np.number):
                return s.astype(float)
            n = pd.to_numeric(s, errors="coerce")
            if not n.isna().all():
                return n
            cat = s.astype("category")
            codes = cat.cat.codes.replace(-1, np.nan).astype(float)
            return codes

        vals = vals.apply(_coerce_series)
        vals = vals.fillna(vals.median())

        group[feature_cols] = scalers[pid].transform(vals.values)
        scaled_parts.append(group)
    return pd.concat(scaled_parts, ignore_index=True)


# ─────────────────────────────────────────────
# 3. LSTM AUTOENCODER MODEL
# ─────────────────────────────────────────────

class LSTMAutoencoder(nn.Module):
    """
    LSTM-based autoencoder that learns to reconstruct normal daily patterns.
    High reconstruction error = the day looks unusual = potential anomaly.
    
    Architecture:
      Encoder: 2-layer LSTM → compressed latent representation
      Decoder: 2-layer LSTM → reconstructed sequence
    """
    def __init__(self, n_features: int, hidden_size: int = 32, n_layers: int = 2):
        super().__init__()
        self.n_features  = n_features
        self.hidden_size = hidden_size

        self.encoder = nn.LSTM(
            input_size=n_features, hidden_size=hidden_size,
            num_layers=n_layers, batch_first=True, dropout=0.2
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size, hidden_size=hidden_size,
            num_layers=n_layers, batch_first=True, dropout=0.2
        )
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        _, (hidden, _) = self.encoder(x)

        # Repeat latent vector across sequence length for decoder
        latent = hidden[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(latent)
        reconstruction = self.output_layer(decoded)
        return reconstruction


def make_sequences(df: pd.DataFrame, feature_cols: list,
                   window_size: int = 7) -> tuple:
    """
    Convert daily rows into sliding windows of shape (window_size, n_features).
    Returns sequences and the pid+date of the last day in each window.
    """
    sequences, metadata = [], []

    for pid, group in df.groupby("pid"):
        group = group.sort_values("date").reset_index(drop=True)
        vals  = group[feature_cols].fillna(0).values

        for i in range(len(group) - window_size + 1):
            seq  = vals[i : i + window_size]
            date = group["date"].iloc[i + window_size - 1]
            sequences.append(seq)
            metadata.append({"pid": pid, "date": date})

    return np.array(sequences, dtype=np.float32), pd.DataFrame(metadata)


def train_autoencoder(sequences: np.ndarray, n_features: int,
                      epochs: int = 200, batch_size: int = 64,
                      lr: float = 1e-3) -> LSTMAutoencoder:
    """Train the LSTM autoencoder on baseline sequences."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    X      = torch.tensor(sequences)
    loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True)

    model     = LSTMAutoencoder(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss  = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            avg = total_loss / len(loader)
            print(f"  Epoch {epoch+1}/{epochs}  loss: {avg:.4f}")

    return model


def compute_reconstruction_errors(model: LSTMAutoencoder,
                                  sequences: np.ndarray) -> np.ndarray:
    """Compute per-sequence mean squared reconstruction error."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    errors = []
    with torch.no_grad():
        for seq in sequences:
            x     = torch.tensor(seq).unsqueeze(0).to(device)
            recon = model(x)
            mse   = nn.MSELoss()(recon, x).item()
            errors.append(mse)

    return np.array(errors)


# ─────────────────────────────────────────────
# 4. ANOMALY FLAGGING
# ─────────────────────────────────────────────

def flag_anomalies(errors: np.ndarray, threshold_percentile: int = 90) -> np.ndarray:
    """
    Flag sequences whose reconstruction error exceeds the given percentile.
    Threshold is computed from baseline errors — personalised per participant
    in a production system, here we use global for the study.
    """
    threshold = np.percentile(errors, threshold_percentile)
    return (errors > threshold).astype(int), threshold


# ─────────────────────────────────────────────
# 5. LINK ANOMALIES TO PHQ DETERIORATION
# ─────────────────────────────────────────────

def prepare_phq_labels(survey_df: pd.DataFrame,
                       deterioration_threshold: int = 2) -> pd.DataFrame:
    """
    For each participant+week, compute whether PHQ score worsened by
    >= deterioration_threshold points compared to the previous week.
    Returns a binary 'deterioration' label per (pid, date).
    """
    phq_col = next((c for c in survey_df.columns
                    if "phq" in c.lower() or "dep" in c.lower()
                    and c not in ["pid", "date"]), None)

    if phq_col is None:
        raise ValueError(f"Could not find PHQ column. Columns: {survey_df.columns.tolist()}")

    print(f"Using PHQ column: '{phq_col}'")

    labels = []
    for pid, group in survey_df.groupby("pid"):
        group = group.sort_values("date").reset_index(drop=True)
        for i in range(1, len(group)):
            prev  = group[phq_col].iloc[i - 1]
            curr  = group[phq_col].iloc[i]
            delta = curr - prev
            labels.append({
                "pid":           pid,
                "date":          group["date"].iloc[i],
                "phq_score":     curr,
                "phq_delta":     delta,
                "deterioration": int(delta >= deterioration_threshold)
            })

    return pd.DataFrame(labels)


def merge_anomalies_with_labels(anomaly_df: pd.DataFrame,
                                labels_df: pd.DataFrame,
                                lookahead_days: int = 7) -> pd.DataFrame:
    """
    For each PHQ measurement, check whether any anomaly was flagged in
    the N days before the survey. This tests whether the model predicts
    deterioration ahead of time.
    """
    results = []
    for _, label_row in labels_df.iterrows():
        pid  = label_row["pid"]
        date = label_row["date"]

        window_start = date - pd.Timedelta(days=lookahead_days)
        window_end   = date

        participant_anomalies = anomaly_df[
            (anomaly_df["pid"]  == pid) &
            (anomaly_df["date"] >= window_start) &
            (anomaly_df["date"] <  window_end)
        ]

        any_anomaly  = int(participant_anomalies["anomaly_flag"].any())
        mean_error   = participant_anomalies["recon_error"].mean() if len(participant_anomalies) else 0
        anomaly_days = participant_anomalies["anomaly_flag"].sum()

        results.append({
            "pid":             pid,
            "survey_date":     date,
            "deterioration":   label_row["deterioration"],
            "phq_delta":       label_row["phq_delta"],
            "any_anomaly":     any_anomaly,
            "anomaly_days":    anomaly_days,
            "mean_recon_error": mean_error
        })

    return pd.DataFrame(results)


# ─────────────────────────────────────────────
# 6. EVALUATION & VISUALISATION
# ─────────────────────────────────────────────

def evaluate_and_plot(results_df: pd.DataFrame, out_dir: str = "."):
    """Compute metrics and generate key plots for the study."""
    os.makedirs(out_dir, exist_ok=True)

    # --- Metrics ---
    y_true = results_df["deterioration"]
    y_pred = results_df["any_anomaly"]
    y_prob = results_df["mean_recon_error"]

    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(classification_report(y_true, y_pred,
                                 target_names=["No deterioration", "Deterioration"]))

    if y_true.nunique() > 1:
        auc = roc_auc_score(y_true, y_prob)
        print(f"ROC-AUC (reconstruction error as score): {auc:.3f}")

    # --- Plot 1: Distribution of reconstruction errors ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(results_df[results_df["deterioration"] == 0]["mean_recon_error"],
                 bins=30, alpha=0.6, label="No deterioration", color="#4C9BE8")
    axes[0].hist(results_df[results_df["deterioration"] == 1]["mean_recon_error"],
                 bins=30, alpha=0.6, label="Deterioration",    color="#E8604C")
    axes[0].set_xlabel("Mean Reconstruction Error")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Reconstruction Error Distribution\n(Higher = More Anomalous)")
    axes[0].legend()

    # --- Plot 2: Anomaly days vs PHQ delta ---
    axes[1].scatter(
        results_df[results_df["deterioration"] == 0]["anomaly_days"],
        results_df[results_df["deterioration"] == 0]["phq_delta"],
        alpha=0.4, label="No deterioration", color="#4C9BE8", s=20
    )
    axes[1].scatter(
        results_df[results_df["deterioration"] == 1]["anomaly_days"],
        results_df[results_df["deterioration"] == 1]["phq_delta"],
        alpha=0.6, label="Deterioration",    color="#E8604C", s=20
    )
    axes[1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_xlabel("Anomaly Days in Prior Week")
    axes[1].set_ylabel("PHQ Score Change")
    axes[1].set_title("Anomaly Days vs PHQ Score Change")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "anomaly_vs_deterioration.png"), dpi=150)
    plt.close()
    print(f"\nPlot saved to {out_dir}/anomaly_vs_deterioration.png")

    # --- Plot 3: Example participant timeline ---
    plot_example_participant(results_df, out_dir)


def plot_example_participant(results_df: pd.DataFrame, out_dir: str):
    """Plot a single participant's anomaly timeline vs their PHQ scores."""
    # Pick a participant who had at least one deterioration event
    candidates = results_df[results_df["deterioration"] == 1]["pid"].unique()
    if len(candidates) == 0:
        return

    pid = candidates[0]
    p   = results_df[results_df["pid"] == pid].sort_values("survey_date")

    fig, ax1 = plt.subplots(figsize=(12, 5))

    ax1.bar(p["survey_date"], p["anomaly_days"],
            color="#E8604C", alpha=0.5, label="Anomaly days in prior week")
    ax1.set_ylabel("Anomaly Days", color="#E8604C")

    ax2 = ax1.twinx()
    ax2.plot(p["survey_date"], p["phq_delta"], "o-",
             color="#4C9BE8", linewidth=2, label="PHQ score change")
    ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax2.set_ylabel("PHQ Score Change", color="#4C9BE8")

    plt.title(f"Example Participant: Anomaly Days vs PHQ Worsening\n(Participant {pid})")
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "example_participant_timeline.png"), dpi=150)
    plt.close()
    print(f"Timeline plot saved to {out_dir}/example_participant_timeline.png")


# ─────────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────────

def run_pipeline():
    print("=" * 60)
    print("GLOBEM Personalised Anomaly Detection Pipeline")
    print("=" * 60)

    # ── Step 1: Load data ──────────────────────────────────────
    print("\n[1/7] Loading data...")
    features_df, survey_df = load_globem(DATA_ROOT, DATASET)

    # ── Step 2: Select features ────────────────────────────────
    print("\n[2/7] Selecting Fitbit features...")
    features_df, available_features = select_features(features_df, ALL_FEATURES)
    n_features = len(available_features)
    print(f"Using {n_features} features: {available_features}")

    # ── Step 3: Personal baseline split ───────────────────────
    print(f"\n[3/7] Splitting baseline ({BASELINE_WEEKS} weeks) / test periods...")
    baseline_df, test_df = split_baseline_and_test(features_df, BASELINE_WEEKS)
    print(f"Baseline: {len(baseline_df)} rows | Test: {len(test_df)} rows")

    # ── Step 4: Personalised normalisation ────────────────────
    print("\n[4/7] Fitting personal scalers (key personalisation step)...")
    scalers     = fit_personal_scalers(baseline_df, available_features)
    baseline_sc = apply_personal_scalers(baseline_df, scalers, available_features)
    test_sc     = apply_personal_scalers(test_df,     scalers, available_features)

    # ── Step 5: Train autoencoder on baseline ─────────────────
    print("\n[5/7] Building sequences and training LSTM autoencoder...")
    baseline_seqs, _        = make_sequences(baseline_sc, available_features, WINDOW_SIZE)
    test_seqs,     test_meta = make_sequences(test_sc,     available_features, WINDOW_SIZE)

    print(f"Baseline sequences: {len(baseline_seqs)} | Test sequences: {len(test_seqs)}")
    model = train_autoencoder(baseline_seqs, n_features, epochs=200)

    # ── Step 6: Compute errors and flag anomalies ──────────────
    print("\n[6/7] Computing reconstruction errors and flagging anomalies...")
    baseline_errors = compute_reconstruction_errors(model, baseline_seqs)
    test_errors     = compute_reconstruction_errors(model, test_seqs)

    # Use baseline error distribution to set the anomaly threshold
    threshold = np.percentile(baseline_errors, ANOMALY_PERCENTILE)
    print(f"Anomaly threshold (p{ANOMALY_PERCENTILE} of baseline errors): {threshold:.4f}")

    test_meta["recon_error"]   = test_errors
    test_meta["anomaly_flag"]  = (test_errors > threshold).astype(int)
    flagged = test_meta["anomaly_flag"].sum()
    print(f"Flagged {flagged} anomalous windows ({100*flagged/len(test_meta):.1f}% of test set)")

    # ── Step 7: Evaluate against PHQ deterioration ────────────
    print("\n[7/7] Linking anomaly flags to PHQ deterioration...")
    labels_df  = prepare_phq_labels(survey_df, PHQ_DETERIORATION_THRESHOLD)
    results_df = merge_anomalies_with_labels(test_meta, labels_df, lookahead_days=7)

    print(f"\nMatched {len(results_df)} survey events")
    print(f"Deterioration events: {results_df['deterioration'].sum()} "
          f"({100*results_df['deterioration'].mean():.1f}%)")

    evaluate_and_plot(results_df, out_dir="./results")

    # Save results
    results_df.to_csv("./results/anomaly_results.csv", index=False)
    print("\nResults saved to ./results/anomaly_results.csv")
    print("\nPipeline complete.")
    return results_df


if __name__ == "__main__":
    results = run_pipeline()