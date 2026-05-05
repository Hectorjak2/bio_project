import pandas as pd
import numpy as np
import os

def show_csv_columns(path):
    df = pd.read_csv(path)
    
    print(f"File: {path}")
    print(f"Shape: {df.shape}")
    print("\nColumns:")
    
    for i, col in enumerate(df.columns):
        print(f"{i}: {col}")
    
    return df

def analyze_columns(df):
    stats = []

    for col in df.columns:
        series = df[col]

        # Skip non-numeric early (optional)
        if not np.issubdtype(series.dtype, np.number):
            continue

        total = len(series)
        non_null = series.notna().sum()
        missing_ratio = 1 - non_null / total

        if non_null > 0:
            std = series.std()
            unique = series.nunique()
        else:
            std = 0
            unique = 0

        stats.append({
            "column": col,
            "missing_ratio": missing_ratio,
            "std": std,
            "unique_values": unique
        })

    stats_df = pd.DataFrame(stats)

    # Sort by "goodness"
    stats_df = stats_df.sort_values(
        by=["missing_ratio", "std"],
        ascending=[True, False]
    )

    return stats_df

def evaluate_column(series):
    # Force numeric
    s = pd.to_numeric(series, errors="coerce").dropna()

    if len(s) < 10:
        return {"status": "bad", "reason": "too few numeric values"}

    desc = s.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99])

    mean = desc.get("mean", np.nan)
    std = desc.get("std", np.nan)
    p50 = desc.get("50%", np.nan)
    p99 = desc.get("99%", np.nan)

    issues = []

    if pd.isna(mean) or pd.isna(std) or pd.isna(p50) or pd.isna(p99):
        issues.append("invalid_describe")

    if std == 0:
        issues.append("constant")

    if abs(p99 - p50) > 10 * (abs(p50) + 1e-6):
        issues.append("extreme_outliers")

    if abs(mean) > 1e6:
        issues.append("huge_values")

    if s.nunique() < 5:
        issues.append("low_unique")

    if len(issues) == 0:
        status = "good"
    elif "extreme_outliers" in issues:
        status = "suspect"
    else:
        status = "bad"

    return {
        "status": status,
        "issues": issues,
        "mean": mean,
        "std": std,
        "p50": p50,
        "p99": p99,
        "non_null_numeric": len(s)
    }

   

def get_patient_feature_series(df, pid, feature_col, pid_col="pid", date_col="date"):
    data = df[df[pid_col] == pid].copy()

    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")

    data = data[[pid_col, date_col, feature_col]]
    data = data.dropna(subset=[date_col])
    data = data.sort_values(date_col)

    return data.reset_index(drop=True)

def make_daily_series(series_df, feature_col, date_col="date"):
    df = series_df.copy()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[feature_col] = pd.to_numeric(df[feature_col], errors="coerce")

    df = df.dropna(subset=[date_col])
    df = df[[date_col, feature_col]]

    # normalize timestamp to date only
    df[date_col] = df[date_col].dt.floor("D")

    # if multiple values per day, average only the feature column
    daily = df.groupby(date_col)[feature_col].mean()

    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range)

    return daily

def get_last_n_days(series, n=14):
    return series.tail(n)
def clean_window(window):
    window = window.ffill(limit=2)          # forward fill small gaps
    window = window.fillna(window.mean())   # fill remaining with mean
    return window.values

def get_window_before_date(daily_series, assessment_date, n=14):
    assessment_date = pd.to_datetime(assessment_date)

    start = assessment_date - pd.Timedelta(days=n)
    end = assessment_date - pd.Timedelta(days=1)

    window = daily_series.loc[start:end]

    # ensure exactly n days
    expected_index = pd.date_range(start, end, freq="D")
    window = window.reindex(expected_index)

    return window

def build_supervised_vectors(feature_df, dep_df, feature_col, n=14,
                             pid_col="pid", date_col="date", target_col="dep"):

    X = []
    y = []
    meta = []

    for _, row in dep_df.iterrows():
        pid = row[pid_col]
        assessment_date = pd.to_datetime(row[date_col], errors="coerce")
        target = row[target_col]

        if pd.isna(assessment_date) or pd.isna(target):
            continue

        # 1. get this patient's feature time series
        series_df = get_patient_feature_series(
            feature_df,
            pid=pid,
            feature_col=feature_col,
            pid_col=pid_col,
            date_col=date_col
        )

        if series_df.empty:
            continue

        # 2. convert to daily series
        daily_series = make_daily_series(series_df, feature_col, date_col=date_col)

        # 3. extract n days before assessment
        window = get_window_before_date(daily_series, assessment_date, n=n)

        # 4. skip if no usable data at all
        if window.notna().sum() == 0:
            continue

        # 5. clean/impute window
        vector = clean_window(window)

        # 6. save
        X.append(vector)
        y.append(int(target))   # True/False -> 1/0

        meta.append({
            "pid": pid,
            "assessment_date": assessment_date,
            "feature_col": feature_col,
            "missing_ratio": window.isna().mean()
        })

    return np.array(X), np.array(y), pd.DataFrame(meta)

def build_supervised_multifeature_vectors(
    feature_df,
    dep_df,
    feature_cols,
    n=14,
    pid_col="pid",
    date_col="date",
    target_col="dep"
):
    X = []
    y = []
    meta = []

    for _, row in dep_df.iterrows():
        pid = row[pid_col]
        assessment_date = pd.to_datetime(row[date_col], errors="coerce")
        target = row[target_col]

        if pd.isna(assessment_date) or pd.isna(target):
            continue

        feature_windows = []
        missing_ratios = {}

        for feature_col in feature_cols:
            series_df = get_patient_feature_series(
                feature_df,
                pid=pid,
                feature_col=feature_col,
                pid_col=pid_col,
                date_col=date_col
            )

            if series_df.empty:
                break

            daily_series = make_daily_series(
                series_df,
                feature_col=feature_col,
                date_col=date_col
            )

            window = get_window_before_date(
                daily_series,
                assessment_date,
                n=n
            )

            # skip this whole sample if this feature has no data
            if window.notna().sum() == 0:
                break

            cleaned = clean_window(window)

            feature_windows.append(cleaned)
            missing_ratios[feature_col] = window.isna().mean()

        # only keep sample if all features worked
        if len(feature_windows) != len(feature_cols):
            continue

        # feature_windows shape is: list of num_features arrays, each (n,)
        # np.stack(..., axis=1) gives: (n, num_features)
        sample = np.stack(feature_windows, axis=1)

        X.append(sample)
        y.append(int(target))

        meta.append({
            "pid": pid,
            "assessment_date": assessment_date,
            "feature_cols": feature_cols,
            "mean_missing_ratio": np.mean(list(missing_ratios.values())),
            "missing_ratios": missing_ratios
        })

    return np.array(X), np.array(y), pd.DataFrame(meta)


def get_good_columns_by_feature_file(feature_files, datasets, feature_paths):
    good_columns_by_file = {}

    for feature_file in feature_files:
        print(f"\n==============================")
        print(f"Analyzing feature file: {feature_file}")
        print(f"==============================")

        dfs = []

        # 1. Load the same feature file across all datasets
        for dataset in datasets:
            feature_df_path = os.path.join(feature_paths[dataset], feature_file)

            if not os.path.exists(feature_df_path):
                print(f"{dataset}: missing file -> {feature_df_path}")
                continue

            df_part = pd.read_csv(feature_df_path)
            print(f"{dataset}: loaded shape {df_part.shape}")

            dfs.append(df_part)

        # 2. Concatenate into one df for this feature file
        if len(dfs) == 0:
            print(f"No data found for {feature_file}")
            good_columns_by_file[feature_file] = []
            continue

        df = pd.concat(dfs, ignore_index=True)

        # 3. Print number of columns in the combined feature file
        print(f"\nCombined {feature_file} shape: {df.shape}")
        print(f"Number of columns present: {len(df.columns)}")

        # 4. Evaluate good columns
        c = 0
        d_cols = []

        for col in df.columns:
            if col in ["pid", "date"]:
                continue

            result = evaluate_column(df[col])

            if result["status"] == "good":
                c += 1
                d_cols.append(col)

        # 5. Save good columns under this feature file key
        good_columns_by_file[feature_file] = d_cols

        print(f"Good columns found in {feature_file}: {c}")

        # Optional: print first few good columns only
        # print("First 10 good columns:")
        # for col in d_cols[:10]:
            # print(" ", col)

    return good_columns_by_file

def build_supervised_multifile_vectors(
    feature_paths_for_dataset,
    dep_df,
    good_columns_by_file,
    num_cols_per_file,
    n=14,
    pid_col="pid",
    date_col="date",
    target_col="dep"
):
    if len(num_cols_per_file) != len(good_columns_by_file):
        raise ValueError(
            f"num_cols_per_file has length {len(num_cols_per_file)}, "
            f"but good_columns_by_file has {len(good_columns_by_file)} feature files."
        )

    X = []
    y = []
    meta = []

    feature_files = list(good_columns_by_file.keys())

    # Select requested number of columns from each file
    selected_cols_by_file = {
        feature_file: good_columns_by_file[feature_file][:num_cols]
        for feature_file, num_cols in zip(feature_files, num_cols_per_file)
    }

    # Load each feature file once
    feature_dfs = {}

    for feature_file in feature_files:
        feature_path = os.path.join(feature_paths_for_dataset, feature_file)

        if not os.path.exists(feature_path):
            print(f"Missing feature file: {feature_path}")
            return np.array([]), np.array([]), pd.DataFrame()

        feature_dfs[feature_file] = pd.read_csv(feature_path)

    for _, row in dep_df.iterrows():
        pid = row[pid_col]
        assessment_date = pd.to_datetime(row[date_col], errors="coerce")
        target = row[target_col]

        if pd.isna(assessment_date) or pd.isna(target):
            continue

        file_windows = []
        missing_ratios = {}

        sample_failed = False

        for feature_file in feature_files:
            feature_df = feature_dfs[feature_file]
            feature_cols = selected_cols_by_file[feature_file]

            feature_windows = []

            for feature_col in feature_cols:
                series_df = get_patient_feature_series(
                    feature_df,
                    pid=pid,
                    feature_col=feature_col,
                    pid_col=pid_col,
                    date_col=date_col
                )

                if series_df.empty:
                    sample_failed = True
                    break

                daily_series = make_daily_series(
                    series_df,
                    feature_col=feature_col,
                    date_col=date_col
                )

                window = get_window_before_date(
                    daily_series,
                    assessment_date,
                    n=n
                )

                if window.notna().sum() == 0:
                    sample_failed = True
                    break

                cleaned = clean_window(window)

                feature_windows.append(cleaned)
                missing_ratios[f"{feature_file}:{feature_col}"] = window.isna().mean()

            if sample_failed:
                break

            # For this file: (n, num_features_from_file)
            file_sample = np.stack(feature_windows, axis=1)
            file_windows.append(file_sample)

        if sample_failed:
            continue

        # Across files: concatenate features
        # [(n, sleep_features), (n, step_features), ...] -> (n, total_features)
        sample = np.concatenate(file_windows, axis=1)

        X.append(sample)
        y.append(int(target))

        meta.append({
            "pid": pid,
            "assessment_date": assessment_date,
            "feature_files": feature_files,
            "num_cols_per_file": num_cols_per_file,
            "total_features": sample.shape[1],
            "mean_missing_ratio": np.mean(list(missing_ratios.values())),
            "missing_ratios": missing_ratios
        })

    return np.array(X), np.array(y), pd.DataFrame(meta)
