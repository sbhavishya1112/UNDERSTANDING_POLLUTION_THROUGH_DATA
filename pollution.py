#UNDERSTANDING POLLUTION THROUGH DATA.

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DATA_URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
CSV_NAME = "AirQualityUCI.csv"


def get_data() -> pd.DataFrame:
    """Load the official UCI dataset, downloading it on the first run."""
    DATA_DIR.mkdir(exist_ok=True)
    csv_path = DATA_DIR / CSV_NAME
    if not csv_path.exists():
        print("Downloading the UCI Air Quality dataset...")
        with urlopen(DATA_URL, timeout=60) as response:
            archive = ZipFile(BytesIO(response.read()))
        member = next((name for name in archive.namelist() if name.endswith(CSV_NAME)), None)
        if member is None:
            raise FileNotFoundError(f"{CSV_NAME} was not found in the UCI download.")
        csv_path.write_bytes(archive.read(member))
    # UCI file uses semicolons between columns and commas for decimal points.
    return pd.read_csv(csv_path, sep=";", decimal=",", encoding="latin1")


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    # The last two columns are empty in the original UCI CSV.
    df = df.dropna(axis=1, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if "Date" not in df or "Time" not in df:
        raise ValueError("Expected Date and Time columns; check the downloaded CSV format.")

    dates = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    times = pd.to_datetime(df["Time"].astype(str).str.strip(), format="%H.%M.%S", errors="coerce")
    df["datetime"] = dates + pd.to_timedelta(times.dt.hour, unit="h") + pd.to_timedelta(times.dt.minute, unit="m")
    df = df.drop(columns=["Date", "Time"]).dropna(subset=["datetime"])
    for col in df.columns:
        if col != "datetime":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # In the UCI source, -200 is a missing-value marker, not a real reading.
    df = df.replace(-200, np.nan).set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.interpolate(method="time", limit=3).dropna(how="all")
    return df


def create_visualizations(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", palette="viridis")

    pollution_cols = [c for c in ["CO(GT)", "C6H6(GT)", "NOx(GT)", "NO2(GT)"] if c in df]
    if not pollution_cols:
        raise ValueError("The dataset does not contain expected pollution columns.")

    # Monthly averages reveal longer-term patterns in the observed year.
    monthly = df[pollution_cols].resample("MS").mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    monthly.plot(ax=ax, marker="o")
    ax.set(title="Monthly average pollution levels", xlabel="Month", ylabel="Concentration (dataset units)")
    ax.legend(title="Pollutant")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "monthly_pollution_trend.png", dpi=160)
    plt.close(fig)

    # Average by hour to show daily variation.
    hourly = df[pollution_cols].groupby(df.index.hour).mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    hourly.plot(ax=ax, marker=".")
    ax.set(title="Average pollution by hour of day", xlabel="Hour", ylabel="Concentration (dataset units)", xticks=range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "hourly_pollution_pattern.png", dpi=160)
    plt.close(fig)

    numeric = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation between pollution and sensor readings")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close(fig)


def train_model(df: pd.DataFrame) -> None:
    """Predict benzene concentration (C6H6) from other measurements."""
    target = "C6H6(GT)"
    if target not in df:
        raise ValueError(f"Target column {target} is missing from the dataset.")
    features = [c for c in df.select_dtypes(include=np.number).columns if c != target]
    model_df = df[features + [target]].dropna()
    if len(model_df) < 100:
        raise ValueError("Not enough complete rows to train the model.")

    # Use an ordered split so later timestamps are held out as test data.
    split = int(len(model_df) * 0.8)
    X_train, X_test = model_df[features].iloc[:split], model_df[features].iloc[split:]
    y_train, y_test = model_df[target].iloc[:split], model_df[target].iloc[split:]
    model = RandomForestRegressor(n_estimators=250, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predicted))
    metrics = pd.DataFrame({"Metric": ["MAE", "RMSE", "R²"], "Value": [mean_absolute_error(y_test, predicted), rmse, r2_score(y_test, predicted)]})
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    pd.DataFrame({"Actual C6H6(GT)": y_test, "Predicted C6H6(GT)": predicted}, index=y_test.index).to_csv(OUTPUT_DIR / "predictions.csv")

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(x=y_test, y=predicted, alpha=0.6, ax=ax)
    low, high = min(y_test.min(), predicted.min()), max(y_test.max(), predicted.max())
    ax.plot([low, high], [low, high], "r--", label="Perfect prediction")
    ax.set(title="Actual vs predicted benzene concentration", xlabel="Actual C6H6(GT) (µg/m³)", ylabel="Predicted C6H6(GT) (µg/m³)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_predictions.png", dpi=160)
    plt.close(fig)

    importance = pd.Series(model.feature_importances_, index=features).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.plot.barh(ax=ax, color=sns.color_palette("viridis", len(importance)))
    ax.set(title="Top factors used by the prediction model", xlabel="Feature importance", ylabel="Input measurement")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)

    print("\nModel results (last 20% of timestamps held out):")
    print(metrics.to_string(index=False, formatters={"Value": "{:.3f}".format}))
    print("\nFeature columns:", ", ".join(features))


def main() -> None:
    raw = get_data()
    df = prepare_data(raw)
    print(f"Rows after preprocessing: {len(df):,}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print("\nMissing values after preprocessing:")
    print(df.isna().sum().to_string())
    create_visualizations(df)
    train_model(df)
    print(f"\nCharts and model outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
