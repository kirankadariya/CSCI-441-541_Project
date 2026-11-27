"""Reproduce the Bike Sharing regression experiments for the final report."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


CALENDAR_CATEGORICAL = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
]
WEATHER_CATEGORICAL = ["weathersit"]
WEATHER_NUMERIC = ["temp", "atemp", "hum", "windspeed"]


def build_pipeline(
    model_name: str, include_weather: bool
) -> Pipeline | TransformedTargetRegressor:
    categorical = CALENDAR_CATEGORICAL.copy()
    numeric: list[str] = []
    if include_weather:
        categorical += WEATHER_CATEGORICAL
        numeric = WEATHER_NUMERIC.copy()

    preprocess = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", StandardScaler(), numeric),
        ],
        remainder="drop",
    )

    if model_name == "Linear Regression":
        model = LinearRegression()
    elif model_name == "Random Forest":
        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1,
        )
    elif model_name == "Deep MLP":
        model = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            max_iter=300,
            tol=0.001,
            learning_rate_init=0.001,
            batch_size=200,
            random_state=42,
            early_stopping=False,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    pipeline = Pipeline([("preprocess", preprocess), ("model", model)])
    if model_name == "Deep MLP":
        return TransformedTargetRegressor(
            regressor=pipeline,
            transformer=StandardScaler(),
        )
    return pipeline


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    predicted = np.maximum(predicted, 0)
    return (
        float(mean_absolute_error(actual, predicted)),
        float(np.sqrt(mean_squared_error(actual, predicted))),
    )


def run_experiments(dataset_path: Path, output_path: Path) -> pd.DataFrame:
    data = pd.read_csv(dataset_path).sort_values(["dteday", "hr"]).reset_index(drop=True)
    required = set(CALENDAR_CATEGORICAL + WEATHER_CATEGORICAL + WEATHER_NUMERIC + ["cnt"])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if data[list(required)].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")

    train_end = int(len(data) * 0.70)
    validation_end = int(len(data) * 0.85)
    train = data.iloc[:train_end]
    validation = data.iloc[train_end:validation_end]
    train_validation = data.iloc[:validation_end]
    test = data.iloc[validation_end:]

    y_train = train["cnt"]
    y_validation = validation["cnt"]
    y_train_validation = train_validation["cnt"]
    y_test = test["cnt"].to_numpy()
    model_names = ["Linear Regression", "Random Forest", "Deep MLP"]
    feature_sets = [("Calendar only", False), ("Calendar + weather", True)]
    rows = []
    fitted_configs = {}

    for model_name in model_names:
        for feature_name, include_weather in feature_sets:
            features = CALENDAR_CATEGORICAL.copy()
            if include_weather:
                features += WEATHER_CATEGORICAL + WEATHER_NUMERIC

            validation_model = build_pipeline(model_name, include_weather)
            with threadpool_limits(limits=1):
                validation_model.fit(train[features], y_train)
            validation_predictions = np.maximum(
                validation_model.predict(validation[features]), 0
            )
            validation_mae, validation_rmse = calculate_metrics(
                y_validation.to_numpy(), validation_predictions
            )

            final_model = build_pipeline(model_name, include_weather)
            with threadpool_limits(limits=1):
                final_model.fit(train_validation[features], y_train_validation)
            test_predictions = np.maximum(final_model.predict(test[features]), 0)
            test_mae, test_rmse = calculate_metrics(y_test, test_predictions)

            rows.append(
                {
                    "model": model_name,
                    "features": feature_name,
                    "validation_mae": validation_mae,
                    "validation_rmse": validation_rmse,
                    "test_mae": test_mae,
                    "test_rmse": test_rmse,
                }
            )
            fitted_configs[(model_name, feature_name)] = (
                final_model,
                features,
                test_predictions,
            )

    results = pd.DataFrame(rows).sort_values(
        ["validation_rmse", "model", "features"]
    ).reset_index(drop=True)
    best = results.iloc[0]
    best_key = (best["model"], best["features"])
    _, best_features, best_predictions = fitted_configs[best_key]

    training_hour_means = train.groupby("hr")["cnt"].mean()
    peak_threshold = training_hour_means.quantile(0.75)
    peak_hours = sorted(
        training_hour_means[training_hour_means >= peak_threshold].index.astype(int)
    )
    peak_mask = test["hr"].isin(peak_hours).to_numpy()
    peak_mae, peak_rmse = calculate_metrics(
        y_test[peak_mask], best_predictions[peak_mask]
    )
    non_peak_mae, non_peak_rmse = calculate_metrics(
        y_test[~peak_mask], best_predictions[~peak_mask]
    )

    results["selected_by_validation"] = (
        (results["model"] == best["model"])
        & (results["features"] == best["features"])
    )
    results["selected_peak_hours"] = (
        ", ".join(map(str, peak_hours)) if len(results) else ""
    )
    results["selected_peak_test_mae"] = np.where(
        results["selected_by_validation"], peak_mae, np.nan
    )
    results["selected_peak_test_rmse"] = np.where(
        results["selected_by_validation"], peak_rmse, np.nan
    )
    results["selected_non_peak_test_mae"] = np.where(
        results["selected_by_validation"], non_peak_mae, np.nan
    )
    results["selected_non_peak_test_rmse"] = np.where(
        results["selected_by_validation"], non_peak_rmse, np.nan
    )
    results["n_train"] = len(train)
    results["n_validation"] = len(validation)
    results["n_test"] = len(test)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False, float_format="%.6f")
    print(f"Rows: train={len(train)}, validation={len(validation)}, test={len(test)}")
    print(f"Selected on validation RMSE: {best['model']} / {best['features']}")
    print(f"Peak hours selected from training data: {peak_hours}")
    print(results[["model", "features", "validation_rmse", "test_mae", "test_rmse"]])
    print(
        f"Selected model peak test MAE/RMSE: {peak_mae:.3f}/{peak_rmse:.3f}; "
        f"non-peak: {non_peak_mae:.3f}/{non_peak_rmse:.3f}"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="Path to UCI hour.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/model_comparison.csv"),
        help="Where to write validation and test metrics",
    )
    args = parser.parse_args()
    run_experiments(args.dataset, args.output)


if __name__ == "__main__":
    main()
