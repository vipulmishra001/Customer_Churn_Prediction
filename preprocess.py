"""Shared preprocessing, validation, scaling, and prediction helpers."""

import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REQUIRED_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

BINARY_MAP = {
    "Male": 1,
    "Female": 0,
    "Yes": 1,
    "No": 0,
}

BINARY_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

CATEGORICAL_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

NUMERIC_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlySpend",
]

SCALED_MODEL_NAMES = {
    "Logistic Regression",
    "SVM",
    "LogisticRegression",
    "SVC",
}

ALLOWED_CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}


def load_and_clean(filepath):
    """Load training CSV, clean TotalCharges without global imputation leakage, and map Churn."""
    df = pd.read_csv(filepath)

    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).copy()

    df = df.drop_duplicates().copy()

    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
        df = df.dropna(subset=["Churn"]).copy()
        df["Churn"] = df["Churn"].astype(int)

    return df


def feature_engineering(df):
    """Create engineered numeric and lifecycle indicators consistently across train and inference."""
    out = df.copy()
    out["AvgMonthlySpend"] = out["TotalCharges"] / (out["tenure"] + 1.0)
    out["NewCustomer"] = (out["tenure"] < 12).astype(int)
    out["LoyalCustomer"] = (out["tenure"] >= 48).astype(int)
    return out


def preprocess(df, feature_columns=None):
    """
    Encode customer features identically for training (feature_columns=None)
    and inference (feature_columns provided).
    """
    out = feature_engineering(df)

    for col in BINARY_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip().map(BINARY_MAP)

    existing_categorical = [col for col in CATEGORICAL_COLUMNS if col in out.columns]
    for col in existing_categorical:
        out[col] = out[col].astype(str).str.strip()

    is_training = feature_columns is None
    out = pd.get_dummies(
        out,
        columns=existing_categorical,
        drop_first=is_training,
        dtype=int,
    )

    if not is_training:
        for drop_col in ("customerID", "Churn"):
            if drop_col in out.columns:
                out = out.drop(columns=[drop_col])
        out = out.reindex(columns=feature_columns, fill_value=0)

    return out


def scale_features(X_train, X_test, save_path="models/scaler.pkl"):
    """Fit StandardScaler strictly on X_train numeric columns and transform both splits."""
    X_train = X_train.copy()
    X_test = X_test.copy()

    available = [col for col in NUMERIC_COLUMNS if col in X_train.columns]
    scaler = StandardScaler()

    if available:
        X_train[available] = scaler.fit_transform(X_train[available])
        X_test[available] = scaler.transform(X_test[available])

    if save_path:
        with open(save_path, "wb") as f:
            pickle.dump(scaler, f)

    return X_train, X_test, scaler


def needs_scaling(model_or_name):
    """Return True if the model name or estimator instance expects scaled numeric features."""
    if isinstance(model_or_name, str):
        return model_or_name in SCALED_MODEL_NAMES
    return type(model_or_name).__name__ in SCALED_MODEL_NAMES


def apply_model_scaling(X, scaler, model_or_name):
    """Apply saved StandardScaler to numeric columns only for models trained on scaled features."""
    out = X.copy()
    if scaler is not None and needs_scaling(model_or_name):
        available = [col for col in NUMERIC_COLUMNS if col in out.columns]
        if available:
            out[available] = scaler.transform(out[available])
    return out


def prepare_single_input(values, feature_columns, scaler, model_or_name):
    """Prepare one individual customer feature dictionary for model prediction."""
    row = pd.DataFrame([values])
    X = preprocess(row, feature_columns=feature_columns)
    return apply_model_scaling(X, scaler, model_or_name)


def validate_and_prepare_bulk_data(df_raw, feature_columns, scaler, model_or_name):
    """
    Validate an uploaded customer CSV and transform it into model-ready features.

    Raises ValueError with clear, user-facing diagnostics if required columns,
    types, missing essential values, or categories are incompatible.
    """
    if df_raw is None or df_raw.empty or len(df_raw.columns) == 0:
        raise ValueError("The uploaded CSV file is empty or contains no customer rows.")

    df = df_raw.copy()
    cleaned_headers = [str(c).strip() for c in df.columns]
    if len(cleaned_headers) != len(set(cleaned_headers)):
        raise ValueError("The uploaded CSV contains duplicate column names after trimming whitespace.")
    df.columns = cleaned_headers

    missing_cols = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "The uploaded CSV is missing required customer columns: "
            + ", ".join(missing_cols)
            + ". Please upload a dataset matching the telecom customer schema."
        )

    warnings_list = []

    # Validate non-TotalCharges required columns have no missing or blank values
    strict_required = [col for col in REQUIRED_FEATURE_COLUMNS if col != "TotalCharges"]
    missing_value_details = []
    for col in strict_required:
        series = df[col]
        is_missing = series.isna()
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            is_missing = is_missing | (series.astype(str).str.strip() == "")
        count_missing = int(is_missing.sum())
        if count_missing > 0:
            missing_value_details.append(f"{col} ({count_missing} missing)")

    if missing_value_details:
        raise ValueError(
            "Essential customer fields contain missing values and cannot be inferred: "
            + ", ".join(missing_value_details)
            + "."
        )

    # Validate numeric fields cleanly without silently fabricating missing numbers
    tenure_num = pd.to_numeric(df["tenure"], errors="coerce")
    if tenure_num.isna().any() or not np.isfinite(tenure_num).all():
        bad_count = int(tenure_num.isna().sum())
        raise ValueError(f"Column 'tenure' must contain valid numbers ({bad_count} invalid value(s) found).")
    if (tenure_num < 0).any():
        raise ValueError("Column 'tenure' cannot contain negative values.")
    df["tenure"] = tenure_num

    monthly_num = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    if monthly_num.isna().any() or not np.isfinite(monthly_num).all():
        bad_count = int(monthly_num.isna().sum())
        raise ValueError(
            f"Column 'MonthlyCharges' must contain valid numbers ({bad_count} invalid value(s) found)."
        )
    if (monthly_num < 0).any():
        raise ValueError("Column 'MonthlyCharges' cannot contain negative values.")
    df["MonthlyCharges"] = monthly_num

    senior_num = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
    if senior_num.isna().any() or not senior_num.isin([0, 1]).all():
        raise ValueError("Column 'SeniorCitizen' must only contain 0 or 1.")
    df["SeniorCitizen"] = senior_num.astype(int)

    # Validate TotalCharges: distinguish bad text vs blank TotalCharges on tenure == 0
    raw_tc = df["TotalCharges"]
    is_blank_tc = raw_tc.isna() | (raw_tc.astype(str).str.strip() == "")
    parsed_tc = pd.to_numeric(raw_tc, errors="coerce")
    invalid_text_tc = (~is_blank_tc) & parsed_tc.isna()
    if invalid_text_tc.any():
        bad_count = int(invalid_text_tc.sum())
        raise ValueError(
            f"Column 'TotalCharges' contains {bad_count} non-numeric value(s) that could not be parsed."
        )

    blank_with_positive_tenure = is_blank_tc & (df["tenure"] > 0)
    if blank_with_positive_tenure.any():
        bad_count = int(blank_with_positive_tenure.sum())
        raise ValueError(
            f"Column 'TotalCharges' is missing in {bad_count} row(s) with tenure > 0. "
            "Missing essential billing values are not filled automatically."
        )

    if is_blank_tc.any():
        blank_count = int(is_blank_tc.sum())
        if blank_count == len(df):
            raise ValueError(
                "All rows in the uploaded CSV have blank 'TotalCharges'. "
                "Please provide valid numeric 'TotalCharges'."
            )
        df = df.loc[~is_blank_tc].copy()
        parsed_tc = parsed_tc.loc[df.index]
        warnings_list.append(
            f"Excluded {blank_count} row(s) with blank TotalCharges (tenure = 0) to avoid fabricating billing values."
        )

    if (parsed_tc < 0).any():
        raise ValueError("Column 'TotalCharges' cannot contain negative values.")
    df["TotalCharges"] = parsed_tc

    # Validate categorical domain values
    for col, allowed in ALLOWED_CATEGORIES.items():
        cleaned_vals = df[col].astype(str).str.strip()
        df[col] = cleaned_vals
        unexpected = sorted(set(cleaned_vals.unique()) - set(allowed))
        if unexpected:
            raise ValueError(
                f"Column '{col}' contains unsupported value(s): {unexpected}. "
                f"Expected one of: {allowed}."
            )

    # Clean optional display / target columns if present
    if "customerID" in df.columns:
        df["customerID"] = df["customerID"].astype(str).str.strip()

    feature_input = df[REQUIRED_FEATURE_COLUMNS].copy()
    X_encoded = preprocess(feature_input, feature_columns=feature_columns)
    X_ready = apply_model_scaling(X_encoded, scaler, model_or_name)

    return df.reset_index(drop=True), X_ready.reset_index(drop=True), warnings_list


def predict_probabilities(model, X):
    """Return 1D numpy array of churn probabilities (class 1 / 'Yes') for one or more rows."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 in classes:
            idx = classes.index(1)
        elif "Yes" in classes:
            idx = classes.index("Yes")
        else:
            idx = probs.shape[1] - 1
        return probs[:, idx].astype(float)

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))

    preds = np.asarray(model.predict(X), dtype=float)
    return preds


def classify_risk(probability):
    """Map churn probability in [0, 1] to Low (<40%), Medium (40-69%), or High (>=70%)."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"
