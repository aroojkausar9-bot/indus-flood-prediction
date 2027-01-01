"""Rainfall sensitivity scenarios for trained flood classifiers.

This module perturbs rainfall-derived model inputs and compares predicted
probabilities. It is a sensitivity tool, not a hydrological simulator or
operational flood warning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_RAINFALL_FEATURES = (
    "rainfall_mm",
    "rainfall_lag_",
    "rainfall_roll_",
    "rainfall_yoy_diff",
    "rainfall_anomaly",
    "rainfall_roc_",
    "neighbor_rainfall_",
    "regional_rainfall_",
    "spatial_rainfall_",
    "cumulative_spatial_rainfall",
)


def compare_rainfall_scenarios(
    model,
    scaler,
    features: pd.DataFrame,
    multipliers=(1.0, 1.1, 1.25, 1.5),
    rainfall_features=None,
) -> pd.DataFrame:
    """Return per-row flood probabilities under rainfall multiplier scenarios.

    Parameters
    ----------
    model : fitted binary classifier exposing predict_proba
    scaler : fitted transformer exposing transform, or None
    features : engineered numeric feature frame in the same column order used
        to fit the model. Keep identifiers and labels out of this frame.
    multipliers : rainfall multipliers; 1.0 is the baseline.
    rainfall_features : optional explicit feature names to scale. By default,
        numeric columns with rainfall-related names are selected.

    Notes
    -----
    This applies a proportional perturbation to the selected engineered
    rainfall inputs. It does not recalculate basin hydrology, neighboring
    basin routing, feature engineering, or flood labels.
    """
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("features must be a non-empty pandas DataFrame.")
    multipliers = tuple(float(value) for value in multipliers)
    if not multipliers or any(not np.isfinite(x) or x <= 0 for x in multipliers):
        raise ValueError("multipliers must contain positive finite values.")
    if rainfall_features is None:
        rainfall_features = [
            col for col in features.columns
            if any(token in col.lower() for token in DEFAULT_RAINFALL_FEATURES)
            and pd.api.types.is_numeric_dtype(features[col])
        ]
    else:
        missing = set(rainfall_features) - set(features.columns)
        if missing:
            raise ValueError(f"Unknown rainfall feature columns: {sorted(missing)}")
    if not rainfall_features:
        raise ValueError("No numeric rainfall-derived features were selected.")

    def predict(frame):
        values = scaler.transform(frame) if scaler is not None else frame
        probabilities = model.predict_proba(values)
        classes = list(getattr(model, "classes_", [0, 1]))
        positive_index = classes.index(1) if 1 in classes else len(classes) - 1
        return probabilities[:, positive_index]

    result = pd.DataFrame(index=features.index)
    result["baseline_probability"] = predict(features)
    for multiplier in multipliers:
        scenario = features.copy()
        scenario.loc[:, rainfall_features] = (
            scenario.loc[:, rainfall_features] * multiplier
        )
        label = f"rainfall_x{multiplier:g}"
        result[label] = predict(scenario)
        result[f"{label}_change"] = result[label] - result["baseline_probability"]
    result.attrs["rainfall_features_scaled"] = list(rainfall_features)
    result.attrs["interpretation"] = (
        "Sensitivity scenario only; not a hydrological forecast."
    )
    return result
