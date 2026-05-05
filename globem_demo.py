from utilities.helper_functions import *
from models.LSTM import *
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import GroupShuffleSplit
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score
import torch
import torch.nn as nn
import random
from utilities.feature_configs import feature_configs, feature_file_set

globem_data_path = {f"ins_w{i}": os.path.join("globem_data", f"INS-W_{i}") for i in range(1, 5)}
feature_paths = {k: os.path.join(v, "FeatureData") for k, v in globem_data_path.items()}
survey_paths = {key: os.path.join(v, "SurveyData") for key, v in globem_data_path.items()}

os.getcwd()

""" features: bluetooth.csv, call.csv, location.csvm rapids.csv, screen.csv, sleep.csvm steps.csv, wifi.csv """
""" survey: dep_endterm.csv, dep_weekley.csv, ema.csv, post.csv, pre.csv """


# ====================================================

datasets = ["ins_w1", "ins_w2", "ins_w3", "ins_w4"]
feature_files = feature_file_set[7]  # e.g. ["sleep.csv", "steps.csv", "screen.csv"]

FEATURE_CONFIGS = feature_configs[7] # e.g. [[10, 5, 10], [20, 10, 20], [30, 10, 30], [50, 20, 50]] -- list of lists of num features to select per file (in same order as feature_files)

RESULTS_SUBFOLDER = "lstm_experiment_07" #  -- name of subfolder for this experiment run, e.g. "lstm_multifile_experiment_01"

plots_toggle = False  # set to False to skip plotting at the end (can be time consuming with many configs)

good_columns_by_file = get_good_columns_by_feature_file(
    feature_files=feature_files,
    datasets=datasets,
    feature_paths=feature_paths
)

# ==========================
# GLOBAL EXPERIMENT CONFIGS
# ==========================


RESULTS_ROOT = "showcase_results"

RESULTS_DIR = os.path.join(RESULTS_ROOT, RESULTS_SUBFOLDER)
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
CSV_DIR = os.path.join(RESULTS_DIR, "csv")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

DATASETS = ["ins_w1", "ins_w2", "ins_w3", "ins_w4"]
FEATURE_FILES = list(good_columns_by_file.keys())  
# e.g. ["sleep.csv", "steps.csv", "screen.csv"]

WINDOW_DAYS = 28
TARGET_COL = "dep"

EPOCHS = 50
TEST_SIZE = 0.25
RANDOM_STATE = 42

choose_model = TinyProjectedLSTM
SEED = 42

MODEL_PARAMS = {
    "proj_size": 8,
    "hidden_size": 8,
    "dropout": 0.5
}

OPTIMIZER_PARAMS = {
    "lr": 1e-3,
    "weight_decay": 1e-2
}


# ====================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make PyTorch deterministic (important)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

def run_multifile_lstm_experiment(selected_cols_list, verbose=True):
    all_X = []
    all_y = []
    all_meta = []

    # --------------------------
    # Build X, y across datasets
    # --------------------------
    for dataset in DATASETS:
        dep_path = os.path.join(survey_paths[dataset], "dep_endterm.csv")
        dep_df = pd.read_csv(dep_path)

        X_part, y_part, meta_part = build_supervised_multifile_vectors(
            feature_paths_for_dataset=feature_paths[dataset],
            dep_df=dep_df,
            good_columns_by_file=good_columns_by_file,
            num_cols_per_file=selected_cols_list,
            target_col=TARGET_COL,
            n=WINDOW_DAYS
        )

        if len(X_part) == 0:
            continue

        all_X.append(X_part)
        all_y.append(y_part)
        all_meta.append(meta_part)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    meta = pd.concat(all_meta, ignore_index=True)

    if verbose:
        print("\n==============================")
        print(f"Config: {selected_cols_list}")
        print("==============================")
        print("X shape:", X.shape)
        print("y shape:", y.shape)
        print("Class balance:", y.mean())
        print("Any NaN in X?", np.isnan(X).any())

    # --------------------------
    # Normalize
    # --------------------------
    X_mean = X.mean(axis=(0, 1), keepdims=True)
    X_std = X.std(axis=(0, 1), keepdims=True) + 1e-6
    X_norm = (X - X_mean) / X_std

    # --------------------------
    # Split by PID
    # --------------------------
    groups = meta["pid"].values

    splitter = GroupShuffleSplit(
        test_size=TEST_SIZE,
        n_splits=1,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(splitter.split(X_norm, y, groups))

    X_train, X_test = X_norm[train_idx], X_norm[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # --------------------------
    # Tensors
    # --------------------------
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    # --------------------------
    # Model
    # --------------------------
    model = choose_model(input_size=X_train.shape[2], **MODEL_PARAMS)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        **OPTIMIZER_PARAMS
    )

    # --------------------------
    # Tracking
    # --------------------------
    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    train_aucs = []
    test_aucs = []

    # --------------------------
    # Training
    # --------------------------
    for epoch in range(EPOCHS):
        model.train()

        optimizer.zero_grad()
        logits = model(X_train_t)
        loss = criterion(logits, y_train_t)

        loss.backward()
        optimizer.step()

        # evaluation each epoch
        model.eval()
        with torch.no_grad():
            train_logits = model(X_train_t)
            test_logits = model(X_test_t)

            train_loss = criterion(train_logits, y_train_t).item()
            test_loss = criterion(test_logits, y_test_t).item()

            train_probs = torch.sigmoid(train_logits).numpy().ravel()
            test_probs = torch.sigmoid(test_logits).numpy().ravel()

            train_preds = (train_probs >= 0.5).astype(int)
            test_preds = (test_probs >= 0.5).astype(int)

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        train_accs.append(accuracy_score(y_train, train_preds))
        test_accs.append(accuracy_score(y_test, test_preds))

        train_auc = (
            roc_auc_score(y_train, train_probs)
            if len(set(y_train)) == 2
            else np.nan
        )

        test_auc = (
            roc_auc_score(y_test, test_probs)
            if len(set(y_test)) == 2
            else np.nan
        )

        train_aucs.append(train_auc)
        test_aucs.append(test_auc)

        if verbose and epoch % 10 == 0:
            print(
                f"Epoch {epoch} | "
                f"train loss: {train_loss:.4f} | "
                f"test loss: {test_loss:.4f} | "
                f"train acc: {train_accs[-1]:.3f} | "
                f"test acc: {test_accs[-1]:.3f} | "
                f"test AUC: {test_auc:.3f}"
            )

    # --------------------------
    # Final metrics
    # --------------------------
    final_result = {
        "config": str(selected_cols_list),
        "total_features": sum(selected_cols_list),
        "num_samples": len(y),
        "num_train": len(y_train),
        "num_test": len(y_test),
        "class_balance": y.mean(),

        "final_train_loss": train_losses[-1],
        "final_test_loss": test_losses[-1],

        "final_train_acc": train_accs[-1],
        "final_test_acc": test_accs[-1],

        "final_train_auc": train_aucs[-1],
        "final_test_auc": test_aucs[-1],

        "best_test_auc": np.nanmax(test_aucs),
        "best_test_acc": np.nanmax(test_accs),
        "min_test_loss": np.nanmin(test_losses),
    }

    history = {
        "config": selected_cols_list,
        "train_losses": train_losses,
        "test_losses": test_losses,
        "train_accs": train_accs,
        "test_accs": test_accs,
        "train_aucs": train_aucs,
        "test_aucs": test_aucs,
    }

    return final_result, history

all_results = []
all_histories = {}

for config in FEATURE_CONFIGS:
    result, history = run_multifile_lstm_experiment(
        selected_cols_list=config,
        verbose=True
    )

    all_results.append(result)
    all_histories[str(config)] = history

results_df = pd.DataFrame(all_results)
results_df.to_csv(os.path.join(CSV_DIR, "experiment_summary.csv"), index=False)
print(f"Saved summary to: {os.path.join(CSV_DIR, 'experiment_summary.csv')}")

history_rows = []

for config_key, history in all_histories.items():
    num_epochs = len(history["train_losses"])

    for epoch in range(num_epochs):
        history_rows.append({
            "config": config_key,
            "epoch": epoch,
            "train_loss": history["train_losses"][epoch],
            "test_loss": history["test_losses"][epoch],
            "train_acc": history["train_accs"][epoch],
            "test_acc": history["test_accs"][epoch],
            "train_auc": history["train_aucs"][epoch],
            "test_auc": history["test_aucs"][epoch],
        })

history_df = pd.DataFrame(history_rows)
history_df.to_csv(os.path.join(CSV_DIR, "epoch_history.csv"), index=False)

print(f"Saved epoch history to: {os.path.join(CSV_DIR, 'epoch_history.csv')}")

# display(results_df)
if plots_toggle:
    plt.figure(figsize=(9, 5))
    plt.plot(results_df["total_features"], results_df["final_test_auc"], marker="o", label="Final test AUC")
    plt.plot(results_df["total_features"], results_df["best_test_auc"], marker="o", label="Best test AUC")
    plt.xlabel("Total number of features")
    plt.ylabel("AUC")
    plt.title("Test AUC across feature configurations")
    plt.legend()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(results_df["total_features"], results_df["final_test_acc"], marker="o", label="Final test accuracy")
    plt.plot(results_df["total_features"], results_df["best_test_acc"], marker="o", label="Best test accuracy")
    plt.xlabel("Total number of features")
    plt.ylabel("Accuracy")
    plt.title("Test Accuracy across feature configurations")
    plt.legend()
    plt.show()

    plt.figure(figsize=(9, 5))
    plt.plot(results_df["total_features"], results_df["final_test_loss"], marker="o", label="Final test loss")
    plt.plot(results_df["total_features"], results_df["min_test_loss"], marker="o", label="Minimum test loss")
    plt.xlabel("Total number of features")
    plt.ylabel("Loss")
    plt.title("Test Loss across feature configurations")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))

    for config_key, history in all_histories.items():
        plt.plot(history["test_losses"], label=f"Test {config_key}")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Test Loss Curves Across Configurations")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))

    for config_key, history in all_histories.items():
        plt.plot(history["test_aucs"], label=f"Test {config_key}")

    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title("Test AUC Curves Across Configurations")
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))

    for config_key, history in all_histories.items():
        plt.plot(history["test_accs"], label=f"Test {config_key}")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Test Accuracy Curves Across Configurations")
    plt.legend()
    plt.show()

    best_config_key = results_df.sort_values("final_test_auc", ascending=False).iloc[0]["config"]
    history = all_histories[best_config_key]

    plt.figure(figsize=(8, 5))
    plt.plot(history["train_losses"], label="Train loss")
    plt.plot(history["test_losses"], label="Test loss")
    plt.title(f"Train/Test Loss for Best Config {best_config_key}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(history["train_aucs"], label="Train AUC")
    plt.plot(history["test_aucs"], label="Test AUC")
    plt.title(f"Train/Test AUC for Best Config {best_config_key}")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.legend()
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(history["train_accs"], label="Train accuracy")
    plt.plot(history["test_accs"], label="Test accuracy")
    plt.title(f"Train/Test Accuracy for Best Config {best_config_key}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()