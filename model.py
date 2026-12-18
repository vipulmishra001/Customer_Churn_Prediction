"""Train, evaluate, compare, and persist all five telecom churn prediction models."""

import os
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from preprocess import (
    load_and_clean,
    needs_scaling,
    preprocess,
    scale_features,
)

warnings.filterwarnings("ignore")


def build_models():
    """Instantiate all five supported machine learning classifiers."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            random_state=42,
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            learning_rate=0.05,
            max_depth=4,
            n_estimators=300,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
    }


def extract_feature_importance(model, feature_names):
    """
    Extract feature importance DataFrame for models that natively expose
    tree importances or linear coefficients. Returns None when unsupported (e.g., RBF SVM).
    """
    if hasattr(model, "feature_importances_"):
        df_imp = pd.DataFrame({
            "Feature": feature_names,
            "Importance": np.asarray(model.feature_importances_, dtype=float),
            "Direction": "Magnitude",
        })
        return df_imp.sort_values("Importance", ascending=False).reset_index(drop=True)

    if hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_[0], dtype=float)
        df_imp = pd.DataFrame({
            "Feature": feature_names,
            "Importance": np.abs(coefs),
            "Coefficient": coefs,
            "Direction": np.where(coefs >= 0, "Increases Churn", "Reduces Churn"),
        })
        return df_imp.sort_values("Importance", ascending=False).reset_index(drop=True)

    return None


def save_diagnostic_plots(results_df, evaluations, best_name, X_columns):
    """Regenerate all PNG evaluation artifacts from the current training run."""
    best_eval = evaluations[best_name]

    # 1. Confusion Matrix (best model)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        best_eval["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.title(f"Confusion Matrix ({best_name})", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Multi-Model ROC Curve
    plt.figure(figsize=(7, 5.5))
    palette = ["#1d4ed8", "#0ea5e9", "#059669", "#f59e0b", "#7c3aed"]
    for idx, row in results_df.iterrows():
        m_name = row["Model"]
        ev = evaluations[m_name]
        lw = 2.8 if m_name == best_name else 1.6
        alpha = 1.0 if m_name == best_name else 0.78
        plt.plot(
            ev["fpr"],
            ev["tpr"],
            linewidth=lw,
            alpha=alpha,
            color=palette[idx % len(palette)],
            label=f"{m_name} (AUC = {ev['auc']:.3f})",
        )
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison (All Models)", fontweight="bold")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Feature Importance (best model if supported, else top-AUC model supporting it)
    imp_df = best_eval["feature_importance"]
    imp_title_model = best_name
    if imp_df is None:
        for _, row in results_df.sort_values("ROC AUC", ascending=False).iterrows():
            candidate = evaluations[row["Model"]]["feature_importance"]
            if candidate is not None:
                imp_df = candidate
                imp_title_model = row["Model"]
                break

    if imp_df is not None:
        top10 = imp_df.head(10).iloc[::-1]
        plt.figure(figsize=(9.5, 5.5))
        plt.barh(top10["Feature"], top10["Importance"], color="#2563eb")
        metric_label = "|Model Coefficient|" if imp_title_model == "Logistic Regression" else "Importance"
        plt.title(f"Top 10 Churn Drivers ({imp_title_model})", fontweight="bold")
        plt.xlabel(metric_label)
        plt.grid(axis="x", alpha=0.2)
        plt.tight_layout()
        plt.savefig("outputs/feature_importance.png", dpi=300, bbox_inches="tight")
        plt.close()

    # 4. Model Comparison Chart (Accuracy & ROC-AUC)
    x = np.arange(len(results_df))
    width = 0.36
    plt.figure(figsize=(10, 5.2))
    bars1 = plt.bar(x - width / 2, results_df["Accuracy"], width, label="Accuracy", color="#1e3a8a")
    bars2 = plt.bar(x + width / 2, results_df["ROC AUC"], width, label="ROC-AUC", color="#2563eb")
    plt.title("Model Performance Comparison (Accuracy vs ROC-AUC)", fontweight="bold")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(x, results_df["Model"], rotation=12)
    plt.grid(axis="y", alpha=0.2)
    plt.legend()
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def train_and_evaluate(data_path="data/telecom_churn.csv"):
    """Run full training, evaluation, and artifact persistence pipeline."""
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    df = load_and_clean(data_path)
    df_encoded = preprocess(df)

    X = df_encoded.drop("Churn", axis=1)
    y = df_encoded["Churn"]
    feature_columns = list(X.columns)

    with open("models/columns.pkl", "wb") as f:
        pickle.dump(feature_columns, f)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train,
        X_test,
        save_path="models/scaler.pkl",
    )

    models = build_models()
    results = []
    trained_models = {}
    evaluations = {}
    best_model = None
    best_name = ""
    best_auc = -1.0

    print("=" * 60)
    print("TRAINING CUSTOMER CHURN MODELS")
    print("=" * 60)

    for name, current_model in models.items():
        print(f"\nTraining {name}...")
        use_scaled = needs_scaling(name)
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test

        current_model.fit(X_tr, y_train)
        pred = current_model.predict(X_te)
        prob = current_model.predict_proba(X_te)[:, 1]

        acc = accuracy_score(y_test, pred)
        precision = precision_score(y_test, pred, zero_division=0)
        recall = recall_score(y_test, pred, zero_division=0)
        f1 = f1_score(y_test, pred, zero_division=0)
        auc = roc_auc_score(y_test, prob)
        cm = confusion_matrix(y_test, pred)
        fpr, tpr, _ = roc_curve(y_test, prob)
        report_text = classification_report(y_test, pred, zero_division=0)
        feat_imp = extract_feature_importance(current_model, feature_columns)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
            "ROC AUC": round(auc, 4),
        })

        trained_models[name] = current_model
        evaluations[name] = {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "auc": float(auc),
            "confusion_matrix": cm,
            "fpr": fpr,
            "tpr": tpr,
            "classification_report": report_text,
            "feature_importance": feat_imp,
            "uses_scaling": use_scaled,
        }

        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model = current_model
            best_name = name

    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/model_results.csv", index=False)

    print("\nBest Model :", best_name)
    print("Best ROC-AUC:", round(best_auc, 4))
    print("\nModel Comparison")
    print(results_df.to_string(index=False))

    with open("models/model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    model_bundle = {
        "models": trained_models,
        "best_model_name": best_name,
        "results": results_df,
        "evaluations": evaluations,
        "feature_columns": feature_columns,
        "sklearn_version": sklearn.__version__,
    }
    with open("models/all_models.pkl", "wb") as f:
        pickle.dump(model_bundle, f)

    print("\nClassification Report (Best Model)\n")
    print(evaluations[best_name]["classification_report"])

    save_diagnostic_plots(results_df, evaluations, best_name, feature_columns)

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("Best Model          :", best_name)
    print("ROC-AUC             :", round(best_auc, 4))
    print("Model               : models/model.pkl")
    print("All Models Bundle   : models/all_models.pkl")
    print("Scaler              : models/scaler.pkl")
    print("Columns             : models/columns.pkl")
    print("Metrics             : outputs/model_results.csv")
    print("Confusion Matrix    : outputs/confusion_matrix.png")
    print("ROC Curve           : outputs/roc_curve.png")
    print("Feature Importance  : outputs/feature_importance.png")
    print("Model Comparison    : outputs/model_comparison.png")

    return model_bundle


if __name__ == "__main__":
    train_and_evaluate()
