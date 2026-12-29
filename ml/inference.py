

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. LOAD TRAINED MODEL BUNDLE
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "ml" / "model_bundle.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model bundle not found: {MODEL_PATH}. "
        "Run train_model.py first."
    )

bundle = joblib.load(MODEL_PATH)

required_keys = [
    "classifier",
    "isolation_forest",
    "features",
    "labels",
]

missing_keys = [
    key for key in required_keys
    if key not in bundle
]

if missing_keys:
    raise ValueError(
        f"Invalid model bundle. Missing keys: {missing_keys}"
    )

classifier = bundle["classifier"]
isolation_forest = bundle["isolation_forest"]

FEATURES = bundle["features"]
LABELS = bundle["labels"]


# --------------------------------------------------
# 2. STAGE ONE: RULE-BASED DETECTION
# --------------------------------------------------

def stage_one_rules(features):

    rps = features["rps"]
    ip_entropy = features["ip_entropy"]
    max_ip_share = features["max_ip_share"]

    # Potential concentrated attack traffic.
    if (
        rps > 1000
        and ip_entropy < 2.0
        and max_ip_share > 0.30
    ):
        return {
            "detected": True,
            "label": "DDoS",
            "reason": (
                "High request rate, low IP entropy "
                "and high traffic concentration."
            ),
        }

    # Potential legitimate high-volume traffic.
    if (
        rps > 1000
        and ip_entropy >= 3.0
        and max_ip_share < 0.20
    ):
        return {
            "detected": True,
            "label": "Flash_Crowd",
            "reason": (
                "High request rate with diverse IP sources "
                "and low traffic concentration."
            ),
        }

    return {
        "detected": False,
        "label": None,
        "reason": "No decisive rule matched. Use ML prediction.",
    }


# --------------------------------------------------
# 3. GET RANDOM FOREST INSIDE CALIBRATED MODEL
# --------------------------------------------------

def get_underlying_forest():

    calibrated_models = getattr(
        classifier,
        "calibrated_classifiers_",
        None,
    )

    if not calibrated_models:
        raise ValueError(
            "Underlying calibrated Random Forest not found."
        )

    calibrated_item = calibrated_models[0]

    forest = getattr(
        calibrated_item,
        "estimator",
        None,
    )

    if forest is None:
        forest = getattr(
            calibrated_item,
            "base_estimator",
            None,
        )

    if forest is None:
        raise ValueError(
            "Could not access the underlying Random Forest."
        )

    return forest


# --------------------------------------------------
# 4. GET TOP THREE EXPLANATIONS
# --------------------------------------------------

def get_top_reasons(features, predicted_label):

    reasons = []

    row = pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES,
    )

    forest = get_underlying_forest()

    # Try SHAP explanations first.
    try:

        import shap

        global _CACHED_EXPLAINER
        if '_CACHED_EXPLAINER' not in globals() or _CACHED_EXPLAINER is None:
            _CACHED_EXPLAINER = shap.TreeExplainer(forest)
        explainer = _CACHED_EXPLAINER
        shap_values = explainer.shap_values(row)

        class_index = list(
            forest.classes_
        ).index(predicted_label)

        if isinstance(shap_values, list):

            contributions = np.asarray(
                shap_values[class_index]
            )[0]

        else:

            values = np.asarray(shap_values)

            if values.ndim == 3:
                contributions = values[0, :, class_index]

            elif values.ndim == 2:
                contributions = values[0]

            else:
                raise ValueError(
                    "Unexpected SHAP output shape."
                )

        ranked_indices = np.argsort(
            np.abs(contributions)
        )[::-1][:3]

        for index in ranked_indices:

            reasons.append({
                "feature": FEATURES[index],
                "value": float(features[FEATURES[index]]),
                "contribution": round(
                    float(contributions[index]), 5
                ),
                "source": "SHAP",
            })

        return reasons

    except Exception as shap_error:

        print(
            "SHAP explanation unavailable; "
            "using feature importance instead."
        )

    # Fallback: global Random Forest feature importance.
    importances = forest.feature_importances_

    ranked_indices = np.argsort(
        importances
    )[::-1][:3]

    for index in ranked_indices:

        reasons.append({
            "feature": FEATURES[index],
            "value": float(features[FEATURES[index]]),
            "contribution": round(
                float(importances[index]), 5
            ),
            "source": "Feature importance fallback",
        })

    return reasons


# --------------------------------------------------
# 5. MAIN INFERENCE FUNCTION
# --------------------------------------------------

def predict_window(features_dict):

    missing = [
        feature for feature in FEATURES
        if feature not in features_dict
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    clean_features = {}

    for feature in FEATURES:

        try:
            value = float(features_dict[feature])

        except (TypeError, ValueError):
            raise ValueError(
                f"Feature '{feature}' must be numeric."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"Feature '{feature}' must be finite."
            )

        clean_features[feature] = value

    input_data = pd.DataFrame(
        [[clean_features[name] for name in FEATURES]],
        columns=FEATURES,
    )

    # ----------------------------------------------
    # STAGE ONE: RULES
    # ----------------------------------------------

    rule_result = stage_one_rules(clean_features)

    # ----------------------------------------------
    # STAGE TWO: MACHINE LEARNING
    # ----------------------------------------------

    probabilities_array = classifier.predict_proba(
        input_data
    )[0]

    probabilities = {
        label: round(float(probability), 4)
        for label, probability in zip(
            classifier.classes_,
            probabilities_array,
        )
    }

    ml_label = max(
        probabilities,
        key=probabilities.get,
    )

    max_probability = max(probabilities.values())

    sorted_probabilities = sorted(
        probabilities.values(),
        reverse=True,
    )

    probability_margin = (
        sorted_probabilities[0]
        - sorted_probabilities[1]
    )

    # ----------------------------------------------
    # UNCERTAINTY ESTIMATION
    # ----------------------------------------------

    uncertain = (
        max_probability < 0.55
        or probability_margin < 0.15
    )

    uncertainty_band = {
        "lower": round(
            max(0.0, max_probability - 0.10), 4
        ),
        "upper": round(
            min(1.0, max_probability + 0.10), 4
        ),
        "type": "heuristic",
    }

    # ----------------------------------------------
    # COMBINE RULES AND ML
    # ----------------------------------------------

    if rule_result["detected"]:

        final_label = rule_result["label"]
        prediction_source = "Stage 1 rules"

    else:

        final_label = ml_label
        prediction_source = "Stage 2 machine learning"

    disagreement = (
        rule_result["detected"]
        and rule_result["label"] != ml_label
    )

    if disagreement:
        uncertain = True

    # ----------------------------------------------
    # ISOLATION FOREST
    # ----------------------------------------------

    anomaly_prediction = int(
        isolation_forest.predict(input_data)[0]
    )

    anomaly_score = float(
        isolation_forest.decision_function(input_data)[0]
    )

    is_anomaly = anomaly_prediction == -1

    # ----------------------------------------------
    # EXPLAINABILITY
    # ----------------------------------------------

    # Explain the ML prediction, not an overridden rule result.
    top_reasons = get_top_reasons(
        clean_features,
        ml_label,
    )

    # ----------------------------------------------
    # RETURN RESULTS
    # ----------------------------------------------

    return {
        "prediction": final_label,
        "prediction_source": prediction_source,
        "probabilities": probabilities,
        "uncertain": uncertain,
        "uncertainty_band": uncertainty_band,
        "anomaly": is_anomaly,
        "anomaly_score": round(anomaly_score, 5),
        "rule_result": rule_result,
        "ml_prediction": ml_label,
        "rule_ml_disagreement": disagreement,
        "top_reasons": top_reasons,
    }


# --------------------------------------------------
# 6. QUICK TEST
# --------------------------------------------------

if __name__ == "__main__":

    sample_traffic = {
        "rps": 4500,
        "ip_entropy": 1.0,
        "url_entropy": 1.2,
        "iat_cv": 0.2,
        "max_ip_share": 0.75,
        "error_rate": 0.40,
    }

    result = predict_window(sample_traffic)

    print("\n========== INFERENCE RESULT ==========")

    for key, value in result.items():
        print(f"{key}: {value}")
