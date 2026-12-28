"""
Personal Habits DSA Project
Research question:
Are daily changes in Tar practice and Arabic study associated with
daily Quran recitation duration?

Install:
    py -m pip install pandas numpy scipy matplotlib

Run:
    py main.py

Keep main.py and activities.csv in the same folder.
Results are saved in an "outputs" folder.

and Also i made my daily records cleaner and easier to work with since i had written them in my notes
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "activities.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

ACTIVITIES = ["tar_hours", "arabic_hours", "quran_hours"]
ALPHA = 0.05


# -------------------- DSA: MERGE SORT --------------------

def merge_sort(records, key):
    """Sort records by key using merge sort. Time: O(n log n)."""
    if len(records) <= 1:
        return records[:]

    middle = len(records) // 2
    left = merge_sort(records[:middle], key)
    right = merge_sort(records[middle:], key)

    result = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i][key] <= right[j][key]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])
    return result


# -------------------- DSA: BINARY SEARCH --------------------

def binary_search_by_date(sorted_dates, target_date):
    """
    Find a date in a sorted list of dates.
    Returns its index, or -1 if absent. Time: O(log n).
    """
    low, high = 0, len(sorted_dates) - 1

    while low <= high:
        middle = (low + high) // 2

        if sorted_dates[middle] == target_date:
            return middle
        if sorted_dates[middle] < target_date:
            low = middle + 1
        else:
            high = middle - 1

    return -1


# -------------------- DSA: SLIDING WINDOW --------------------

def sliding_window_average(values, window_size=7):
    """
    Calculate rolling averages using a running sum.
    Time: O(n), compared with O(n * window_size) if each
    window were summed from scratch.
    """
    values = list(values)
    if len(values) < window_size:
        return []

    current_sum = sum(values[:window_size])
    averages = [current_sum / window_size]

    for i in range(window_size, len(values)):
        current_sum += values[i] - values[i - window_size]
        averages.append(current_sum / window_size)

    return averages


# -------------------- DATA LOADING / VALIDATION --------------------

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE.name}. Put it beside main.py."
        )

    df = pd.read_csv(DATA_FILE)

    required = ["date"] + ACTIVITIES
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for column in ACTIVITIES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[required].isna().any().any():
        raise ValueError(
            "The dataset contains missing or invalid values. "
            "Check dates and activity-hour columns. Use 0 for a confirmed "
            "day with no activity; do not replace unknown values with 0."
        )

    if (df[ACTIVITIES] < 0).any().any():
        raise ValueError("Activity hours cannot be negative.")

    if df["date"].duplicated().any():
        duplicates = df.loc[df["date"].duplicated(), "date"].dt.date.tolist()
        raise ValueError(f"Duplicate dates found: {duplicates}")

    df = df.sort_values("date").reset_index(drop=True)

    # This project assumes one row per calendar day.
    expected_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    actual_dates = pd.DatetimeIndex(df["date"])
    missing_dates = expected_dates.difference(actual_dates)

    if len(missing_dates):
        missing_text = ", ".join(str(d.date()) for d in missing_dates)
        raise ValueError(
            "Some calendar dates are absent: " + missing_text +
            ". Confirm whether these were zero-activity days or unrecorded days."
        )

    return df


# -------------------- STATISTICAL ANALYSIS --------------------

def correlation_report(x, y, label):
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_rho, spearman_p = stats.spearmanr(x, y)

    print(f"\n{label}")
    print(f"  Pearson r   = {pearson_r:.4f}, p-value = {pearson_p:.4f}")
    print(f"  Spearman ρ  = {spearman_rho:.4f}, p-value = {spearman_p:.4f}")
    print("  Pearson interpretation:", significance_text(pearson_r, pearson_p))
    print("  Spearman interpretation:", significance_text(spearman_rho, spearman_p))

    return {
        "analysis": label,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_rho": spearman_rho,
        "spearman_p": spearman_p,
    }


def significance_text(coefficient, p_value):
    if p_value < ALPHA:
        direction = "positive" if coefficient > 0 else "negative"
        return f"statistically significant {direction} association"
    return "no statistically significant association detected"


def multiple_regression(df, predictors, target="quran_hours"):
    """
    Ordinary least squares using NumPy.
    Coefficient p-values use the Student t distribution.
    """
    y = df[target].to_numpy(dtype=float)
    x = df[predictors].to_numpy(dtype=float)

    # Standardize predictors so coefficient magnitudes are comparable.
    means = x.mean(axis=0)
    stds = x.std(axis=0, ddof=0)
    if np.any(stds == 0):
        raise ValueError("A predictor has no variation.")

    x_standardized = (x - means) / stds
    design = np.column_stack([np.ones(len(x)), x_standardized])

    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    predictions = design @ coefficients
    residuals = y - predictions

    n, k = design.shape
    degrees_freedom = n - k
    mse = np.sum(residuals ** 2) / degrees_freedom
    covariance = mse * np.linalg.inv(design.T @ design)
    standard_errors = np.sqrt(np.diag(covariance))
    t_statistics = coefficients / standard_errors
    p_values = 2 * stats.t.sf(np.abs(t_statistics), df=degrees_freedom)

    ss_total = np.sum((y - y.mean()) ** 2)
    ss_residual = np.sum(residuals ** 2)
    r_squared = 1 - ss_residual / ss_total

    print("\nMULTIPLE LINEAR REGRESSION")
    print("Target: Quran hours")
    print(f"R-squared: {r_squared:.4f}")
    print(f"Adjusted R-squared: "
          f"{1 - (1-r_squared)*(n-1)/degrees_freedom:.4f}")
    print("Coefficients are per one standard deviation increase in predictor.")

    names = ["Intercept"] + predictors
    for name, coefficient, p_value in zip(names, coefficients, p_values):
        print(f"  {name}: coefficient={coefficient:.4f}, p-value={p_value:.4f}")

    return {
        "r_squared": r_squared,
        "adjusted_r_squared": 1 - (1-r_squared)*(n-1)/degrees_freedom,
        "coefficients": dict(zip(names, coefficients)),
        "p_values": dict(zip(names, p_values)),
        "predictions": predictions,
    }


def run_lagged_analysis(df, max_lag=7):
    """
    Positive lag k compares Tar/Arabic on day t-k with Quran on day t.
    For example, lag 1 asks whether yesterday's activity is associated
    with today's Quran duration.
    """
    print("\nLAGGED CORRELATION")
    rows = []

    for activity in ["tar_hours", "arabic_hours"]:
        for lag in range(0, max_lag + 1):
            shifted = df[activity].shift(lag)
            valid = pd.concat([shifted, df["quran_hours"]], axis=1).dropna()

            r, p = stats.pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])
            rows.append({
                "activity": activity,
                "lag_days": lag,
                "pearson_r": r,
                "p_value": p,
                "observations": len(valid),
            })
            print(
                f"  {activity}, lag {lag}: r={r:.4f}, "
                f"p={p:.4f}, n={len(valid)}"
            )

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "lagged_correlations.csv", index=False)
    return result


def first_difference_analysis(df):
    """
    Compare day-to-day changes rather than raw hour levels.
    This helps reduce the effect of shared upward/downward trends.
    """
    changes = df[ACTIVITIES].diff().dropna()

    print("\nFIRST-DIFFERENCE CORRELATIONS")
    results = []
    for activity in ["tar_hours", "arabic_hours"]:
        r, p = stats.pearsonr(changes[activity], changes["quran_hours"])
        rho, sp = stats.spearmanr(changes[activity], changes["quran_hours"])
        print(
            f"  Change in {activity} vs change in Quran: "
            f"Pearson r={r:.4f} (p={p:.4f}); "
            f"Spearman rho={rho:.4f} (p={sp:.4f})"
        )
        results.append({
            "activity": activity,
            "pearson_r": r,
            "pearson_p": p,
            "spearman_rho": rho,
            "spearman_p": sp,
        })

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "first_difference_correlations.csv", index=False
    )
    return changes


# -------------------- VISUALIZATIONS --------------------

def create_plots(df, regression_result, changes, lagged):
    # Plot 1: daily values and 7-day moving averages
    fig, ax = plt.subplots(figsize=(12, 6))
    for column in ACTIVITIES:
        ax.plot(df["date"], df[column], alpha=0.35, label=f"{column} daily")
        averages = sliding_window_average(df[column], 7)
        dates = df["date"].iloc[6:]
        ax.plot(dates, averages, linewidth=2, label=f"{column} 7-day average")
    ax.set_title("Daily Activity and 7-Day Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Hours")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "daily_trends.png", dpi=160)
    plt.close(fig)

    # Plot 2: correlation heatmap
    corr = df[ACTIVITIES].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(ACTIVITIES)), ACTIVITIES, rotation=25, ha="right")
    ax.set_yticks(range(len(ACTIVITIES)), ACTIVITIES)
    for i in range(len(ACTIVITIES)):
        for j in range(len(ACTIVITIES)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    ax.set_title("Correlation Matrix")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_matrix.png", dpi=160)
    plt.close(fig)

    # Plot 3: scatter plots against Quran duration
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, activity in zip(axes, ["tar_hours", "arabic_hours"]):
        ax.scatter(df[activity], df["quran_hours"], alpha=0.75)
        slope, intercept, *_ = stats.linregress(df[activity], df["quran_hours"])
        x_line = np.linspace(df[activity].min(), df[activity].max(), 100)
        ax.plot(x_line, intercept + slope*x_line)
        ax.set_xlabel(activity)
        ax.set_ylabel("quran_hours")
        ax.set_title(f"Quran vs {activity}")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "quran_scatterplots.png", dpi=160)
    plt.close(fig)

    # Plot 4: day-to-day changes
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, activity in zip(axes, ["tar_hours", "arabic_hours"]):
        ax.scatter(changes[activity], changes["quran_hours"], alpha=0.75)
        ax.axhline(0, linewidth=1)
        ax.axvline(0, linewidth=1)
        ax.set_xlabel(f"Daily change in {activity}")
        ax.set_ylabel("Daily change in Quran hours")
        ax.set_title(f"Changes: {activity} vs Quran")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "daily_changes.png", dpi=160)
    plt.close(fig)

    # Plot 5: lagged correlations
    fig, ax = plt.subplots(figsize=(9, 5))
    for activity in ["tar_hours", "arabic_hours"]:
        subset = lagged[lagged["activity"] == activity]
        ax.plot(subset["lag_days"], subset["pearson_r"], marker="o", label=activity)
    ax.axhline(0, linewidth=1)
    ax.set_xticks(range(0, 8))
    ax.set_xlabel("Lag in days (previous activity → current Quran)")
    ax.set_ylabel("Pearson correlation")
    ax.set_title("Lagged Correlation with Quran Recitation")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "lagged_correlations.png", dpi=160)
    plt.close(fig)


# -------------------- MAIN PROGRAM --------------------

def main():
    df = load_data()

    print("=" * 65)
    print("PERSONAL HABITS: TAR, ARABIC, AND QURAN")
    print("=" * 65)
    print(f"Records: {len(df)}")
    print(f"Period: {df['date'].min().date()} to {df['date'].max().date()}")
    print("\nDESCRIPTIVE STATISTICS (hours)")
    print(df[ACTIVITIES].describe().round(3).to_string())

    # DSA demonstration: merge sort by Quran duration
    records = df.to_dict("records")
    ranked = merge_sort(records, "quran_hours")
    print("\nTOP 5 DAYS BY QURAN RECITATION (merge sort)")
    for row in ranked[-5:][::-1]:
        print(f"  {row['date'].date()}: {row['quran_hours']:.2f} hours")

    # DSA demonstration: binary search by date
    date_list = df["date"].tolist()
    search_date = pd.Timestamp("2026-09-15")
    position = binary_search_by_date(date_list, search_date)
    if position != -1:
        print(f"\nBINARY SEARCH: {search_date.date()} found at row index {position}.")
        print(df.iloc[position].to_string())

    # Same-day correlation analysis
    correlation_rows = []
    for activity in ["tar_hours", "arabic_hours"]:
        correlation_rows.append(
            correlation_report(
                df[activity], df["quran_hours"],
                f"Same-day: {activity} vs Quran"
            )
        )
    pd.DataFrame(correlation_rows).to_csv(
        OUTPUT_DIR / "same_day_correlations.csv", index=False
    )

    # Joint association model
    regression_result = multiple_regression(
        df, predictors=["tar_hours", "arabic_hours"]
    )

    # Previous-day / earlier-day associations
    lagged = run_lagged_analysis(df, max_lag=7)

    # Daily changes
    changes = first_difference_analysis(df)

    # Save daily rolling averages
    for column in ACTIVITIES:
        df[f"{column}_7day_avg"] = (
            df[column].rolling(window=7, min_periods=7).mean()
        )
    df.to_csv(OUTPUT_DIR / "processed_data.csv", index=False)

    create_plots(df, regression_result, changes, lagged)

    print("\n" + "=" * 65)
    print("INTERPRETATION GUIDANCE")
    print("=" * 65)
    print(
        "A p-value below 0.05 is commonly treated as evidence of an "
        "association, but it does not prove causation or independence."
    )
    print(
        "Because the series has a time trend, compare raw correlations "
        "with first-difference and lagged analyses."
    )
    print(
        "The lagged tests are exploratory and involve multiple comparisons; "
        "do not select a 'significant' lag without caution."
    )
    print(
        "Only 81 daily observations are available. Avoid strong claims "
        "about long-term behavior or causal effects."
    )
    print(f"\nAll results and plots saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
