"""Streamlit Dashboard for Telecom Customer Churn Intelligence."""

import hashlib
import io
import os
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from preprocess import (
    ALLOWED_CATEGORIES,
    REQUIRED_FEATURE_COLUMNS,
    classify_risk,
    predict_probabilities,
    prepare_single_input,
    validate_and_prepare_bulk_data,
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Telecom Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# DESIGN SYSTEM (CLEAN LIGHT THEME + NAVY/BLUE ACCENTS)
# ============================================================
NAVY = "#0f172a"
PRIMARY_BLUE = "#2563eb"

st.markdown("""
<style>
    .stApp {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    .hero {
        padding: 1.15rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #0f172a 0%, #172554 55%, #1d4ed8 100%);
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }

    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #e0f2fe;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
        letter-spacing: 0.02em;
    }

    .hero h1 {
        color: #ffffff;
        margin: 0;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }

    .hero p {
        color: #dbeafe;
        margin: 0.3rem 0 0;
        font-size: 0.94rem;
    }

    .sidebar-brand {
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
        color: #ffffff;
        padding: 0.9rem 1rem;
        border-radius: 12px;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
    }

    .sidebar-brand h3 {
        color: #ffffff;
        margin: 0;
        font-size: 1.05rem;
        font-weight: 750;
    }

    .sidebar-brand p {
        color: #dbeafe;
        margin: 0.2rem 0 0;
        font-size: 0.8rem;
    }

    .upload-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.35rem;
    }

    .section-title {
        font-size: 1.4rem;
        font-weight: 750;
        color: #0f172a;
        margin: 0.4rem 0 0.15rem;
    }

    .section-subtitle {
        color: #64748b;
        font-size: 0.92rem;
        margin-bottom: 0.95rem;
    }

    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #2563eb;
        border-radius: 13px;
        padding: 0.9rem 1rem;
        min-height: 110px;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.5rem;
    }

    .kpi-card.danger { border-top-color: #dc2626; }
    .kpi-card.warning { border-top-color: #f59e0b; }
    .kpi-card.success { border-top-color: #16a34a; }

    .kpi-label {
        color: #64748b;
        font-size: 0.82rem;
        font-weight: 600;
    }

    .kpi-value {
        color: #0f172a;
        font-size: 1.6rem;
        font-weight: 800;
        margin-top: 0.2rem;
        line-height: 1.2;
    }

    .kpi-help {
        color: #94a3b8;
        font-size: 0.75rem;
        margin-top: 0.2rem;
    }

    .insight {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-left: 4px solid #2563eb;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        margin: 0.4rem 0 0.95rem;
        color: #1e3a8a;
        font-size: 0.91rem;
    }

    .action-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 13px;
        padding: 1rem 1.1rem;
        min-height: 132px;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.55rem;
    }

    .action-card h4 {
        color: #172554;
        margin: 0 0 0.4rem;
        font-size: 1rem;
        font-weight: 700;
    }

    .action-card p {
        color: #475569;
        margin: 0;
        font-size: 0.89rem;
        line-height: 1.45;
    }

    .risk-high {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 5px solid #dc2626;
        border-radius: 14px;
        padding: 1.15rem;
    }

    .risk-medium {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 5px solid #d97706;
        border-radius: 14px;
        padding: 1.15rem;
    }

    .risk-low {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 5px solid #16a34a;
        border-radius: 14px;
        padding: 1.15rem;
    }

    .risk-number {
        font-size: 2.35rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
        margin: 0.2rem 0 0.35rem;
    }

    .muted {
        color: #64748b;
        font-size: 0.86rem;
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: #ffffff;
        padding: 0.4rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        flex-wrap: wrap;
    }

    .stTabs [data-baseweb="tab"] {
        height: auto;
        padding: 0.45rem 0.8rem;
        border-radius: 9px;
        color: #475569;
        font-weight: 600;
        font-size: 0.87rem;
        background: transparent;
        border: none;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #172554 0%, #2563eb 100%) !important;
        color: #ffffff !important;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 0.75rem 0.9rem;
        border-radius: 11px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        padding-top: 1.5rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CACHED LOADERS & SCORING HELPERS
# ============================================================
def _read_pickles():
    with open("models/model.pkl", "rb") as f:
        best_model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/columns.pkl", "rb") as f:
        columns = pickle.load(f)

    bundle = None
    if os.path.exists("models/all_models.pkl"):
        with open("models/all_models.pkl", "rb") as f:
            bundle = pickle.load(f)

    return best_model, scaler, columns, bundle


@st.cache_resource
def load_artifacts():
    try:
        best_model, scaler, columns, bundle = _read_pickles()
        if bundle and bundle.get("sklearn_version") == sklearn.__version__:
            return best_model, scaler, columns, bundle
    except Exception:
        pass

    # Rebuild model pickles automatically if missing or running under a different scikit-learn version (e.g. Streamlit Cloud)
    from model import train_and_evaluate

    train_and_evaluate()
    return _read_pickles()


@st.cache_data(show_spinner=False)
def load_csv_from_path(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def parse_uploaded_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def build_sample_csv(path, include_churn=False, n_rows=25):
    sample = pd.read_csv(path).head(n_rows).copy()
    if not include_churn and "Churn" in sample.columns:
        sample = sample.drop(columns=["Churn"])
    return sample.to_csv(index=False)


@st.cache_data(show_spinner=False)
def score_telecom_dataset(_model, _scaler, feature_columns, model_name, dataset_key, raw_df):
    """Validate, preprocess, and score a telecom-schema DataFrame (cached by dataset + model)."""
    clean_df, X_ready, val_warnings = validate_and_prepare_bulk_data(
        raw_df, feature_columns, _scaler, model_name
    )
    preds = _model.predict(X_ready)
    probs = predict_probabilities(_model, X_ready)
    pred_labels = ["Yes" if int(v) == 1 else "No" for v in preds]
    risk_levels = [classify_risk(float(p)) for p in probs]
    prob_pct = np.round(probs * 100.0, 2)

    analytics_df = clean_df.copy()
    has_actual_churn = False
    if "Churn" in analytics_df.columns:
        cleaned_churn = analytics_df["Churn"].astype(str).str.strip()
        if cleaned_churn.isin(["Yes", "No"]).all():
            analytics_df["Churn"] = cleaned_churn
            has_actual_churn = True

    if not has_actual_churn:
        analytics_df["Churn"] = pred_labels

    analytics_df["Predicted Churn"] = pred_labels
    analytics_df["Churn Probability (%)"] = prob_pct
    analytics_df["Risk Category"] = risk_levels

    results_out = pd.DataFrame()
    if "customerID" in clean_df.columns:
        results_out["Customer ID"] = clean_df["customerID"]
    results_out["Predicted Churn"] = pred_labels
    results_out["Churn Probability (%)"] = prob_pct
    results_out["Risk Category"] = risk_levels
    if has_actual_churn:
        results_out["Actual Churn"] = clean_df["Churn"].astype(str).str.strip()

    for col in ("Contract", "tenure", "MonthlyCharges", "TotalCharges", "InternetService", "PaymentMethod"):
        if col in clean_df.columns:
            results_out[col] = clean_df[col]

    full_export_df = results_out.copy()
    for col in clean_df.columns:
        if col in ("customerID", "Churn") or col in full_export_df.columns:
            continue
        full_export_df[col] = clean_df[col]

    return analytics_df, results_out, full_export_df, has_actual_churn, val_warnings


@st.cache_data(show_spinner=False)
def evaluate_all_models_on_dataset(_models_dict, _scaler, feature_columns, dataset_key, raw_df):
    """Evaluate all 5 trained models on a labeled telecom dataset."""
    rows = []
    evals = {}
    for name, mdl in _models_dict.items():
        clean_df, X_ready, _ = validate_and_prepare_bulk_data(raw_df, feature_columns, _scaler, name)
        y_true = clean_df["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1})
        valid_mask = y_true.notna()
        y_true = y_true[valid_mask].astype(int).values
        X_eval = X_ready.loc[valid_mask]

        if len(np.unique(y_true)) < 2:
            return None, {}

        y_pred = mdl.predict(X_eval)
        y_prob = predict_probabilities(mdl, X_eval)

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, y_prob)
        fpr, tpr, _ = roc_curve(y_true, y_prob)

        rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "ROC AUC": round(auc, 4),
        })
        evals[name] = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "auc": float(auc),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
            "fpr": fpr,
            "tpr": tpr,
        }

    return pd.DataFrame(rows).sort_values("ROC AUC", ascending=False).reset_index(drop=True), evals


# ============================================================
# SHARED UI & CHART HELPERS
# ============================================================
DEFAULT_USD_TO_INR = 85.0


def format_inr(value, decimals=0):
    """Format an already-converted INR amount using Indian numbering (e.g. ₹1,23,456)."""
    sign = "-" if value < 0 else ""
    formatted = f"{abs(value):.{decimals}f}"
    if "." in formatted:
        int_part, dec_part = formatted.split(".")
        dec_suffix = f".{dec_part}"
    else:
        int_part = formatted
        dec_suffix = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        chunks = []
        while len(rest) > 2:
            chunks.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            chunks.append(rest)
        grouped = ",".join(reversed(chunks)) + "," + last3

    return f"{sign}₹{grouped}{dec_suffix}"


def money(usd_value, rate=DEFAULT_USD_TO_INR, decimals=0):
    return format_inr(float(usd_value) * float(rate), decimals=decimals)


def render_kpi_card(label, value, help_text, variant=""):
    variant_cls = f" {variant}" if variant else ""
    st.markdown(
        f"""
        <div class="kpi-card{variant_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig, title="", height=340):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=NAVY), x=0.01),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color=NAVY, size=12),
        height=height,
        margin=dict(l=20, r=20, t=44, b=22),
        xaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
        yaxis=dict(gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
    )
    return fig


def churn_summary(data, column):
    temp = (
        data.groupby(column, dropna=False, observed=False)
        .agg(
            Customers=("Churn", "count"),
            Churned=("Churn", lambda s: int((s == "Yes").sum())),
            ChurnRate=("Churn", lambda s: float((s == "Yes").mean() * 100)),
        )
        .reset_index()
        .sort_values("ChurnRate", ascending=False)
    )
    return temp.rename(columns={"ChurnRate": "Churn Rate"})


def draw_churn_chart(data, column, title, metric_label="Customers who churned (%)"):
    temp = churn_summary(data, column)
    ordered = temp.sort_values("Churn Rate", ascending=True)

    fig = px.bar(
        ordered,
        x="Churn Rate",
        y=column,
        orientation="h",
        text=ordered["Churn Rate"].map(lambda v: f"{v:.1f}%"),
        custom_data=["Customers", "Churned"],
        color="Churn Rate",
        color_continuous_scale=["#93c5fd", "#2563eb", "#172554"],
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Rate: %{x:.1f}%<br>"
            "Count: %{customdata[1]:,} / %{customdata[0]:,}<extra></extra>"
        ),
    )
    fig.update_coloraxes(showscale=False)
    max_rate = float(ordered["Churn Rate"].max()) if len(ordered) else 50.0
    fig.update_xaxes(title=metric_label, range=[0, max(55, max_rate + 12)])
    fig.update_yaxes(title="")
    style_plotly(fig, title=title, height=320)
    st.plotly_chart(fig, width="stretch")

    if len(temp) > 0:
        top = temp.iloc[0]
        bottom = temp.iloc[-1]
        st.markdown(
            f'<div class="insight"><b>Key signal:</b> '
            f'<b>{top[column]}</b> is highest at <b>{top["Churn Rate"]:.1f}%</b>, '
            f'while <b>{bottom[column]}</b> is lowest at <b>{bottom["Churn Rate"]:.1f}%</b>.</div>',
            unsafe_allow_html=True,
        )


def make_tenure_groups(data):
    out = data.copy()
    bins = [-1, 6, 12, 24, 48, np.inf]
    labels = ["0–6 months", "7–12 months", "13–24 months", "25–48 months", "49+ months"]
    out["TenureGroup"] = pd.cut(out["tenure"], bins=bins, labels=labels)
    return out


def make_charge_groups(data, rate=DEFAULT_USD_TO_INR):
    out = data.copy()
    bins = [-1, 40, 70, 100, np.inf]
    t1 = format_inr(40 * rate)
    t2 = format_inr(70 * rate)
    t3 = format_inr(100 * rate)
    labels = [f"<{t1}", f"{t1}–{t2}", f"{t2}–{t3}", f"{t3}+"]
    out["ChargeBand"] = pd.cut(out["MonthlyCharges"], bins=bins, labels=labels)
    return out


def render_generic_dataset_dashboard(raw_df, dataset_name):
    """Fast exploratory analytics fallback for custom CSVs with a non-telecom schema."""
    st.info(
        f"Custom CSV `{dataset_name}` loaded ({len(raw_df):,} rows × {len(raw_df.columns)} columns). "
        "Showing instant exploratory analytics for your dataset."
    )

    missing_total = int(raw_df.isna().sum().sum())
    dup_count = int(raw_df.duplicated().sum())
    num_cols = raw_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in raw_df.columns if c not in num_cols]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("📄 Rows", f"{len(raw_df):,}", "Total records", "")
    with k2:
        render_kpi_card("🧱 Columns", f"{len(raw_df.columns)}", f"{len(num_cols)} numeric • {len(cat_cols)} text", "")
    with k3:
        render_kpi_card("🕳️ Missing Cells", f"{missing_total:,}", "Across all columns", "warning" if missing_total else "success")
    with k4:
        render_kpi_card("🔁 Duplicate Rows", f"{dup_count:,}", "Exact row duplicates", "warning" if dup_count else "success")
    with k5:
        mem_kb = raw_df.memory_usage(deep=True).sum() / 1024
        render_kpi_card("💾 Memory", f"{mem_kb:,.1f} KB", "In-memory DataFrame", "")

    t1, t2, t3, t4 = st.tabs(["📊 Column Profile & Summary", "📈 Distributions & Correlations", "📥 Preview & Export", "💬 Ask Dataset"])
    with t1:
        profile_df = pd.DataFrame({
            "Column": raw_df.columns,
            "Type": [str(raw_df[c].dtype) for c in raw_df.columns],
            "Missing": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
            "Unique Values": [int(raw_df[c].nunique(dropna=True)) for c in raw_df.columns],
            "Sample Value": [str(raw_df[c].dropna().iloc[0]) if raw_df[c].notna().any() else "—" for c in raw_df.columns],
        })
        st.dataframe(profile_df, width="stretch", hide_index=True)
        if num_cols:
            st.markdown("#### Numeric Summary")
            st.dataframe(raw_df[num_cols].describe().round(2), width="stretch")

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            if num_cols:
                pick_num = st.selectbox("Numeric Column Distribution", num_cols)
                fig_hist = px.histogram(raw_df, x=pick_num, nbins=25, color_discrete_sequence=[PRIMARY_BLUE])
                style_plotly(fig_hist, title=f"Distribution of {pick_num}", height=350)
                st.plotly_chart(fig_hist, width="stretch")
            else:
                st.info("No numeric columns available.")
        with c2:
            if cat_cols:
                pick_cat = st.selectbox("Categorical Breakdown", cat_cols)
                top_cats = raw_df[pick_cat].astype(str).value_counts().head(12).reset_index()
                top_cats.columns = [pick_cat, "Count"]
                fig_bar = px.bar(top_cats, x="Count", y=pick_cat, orientation="h", color_discrete_sequence=["#1d4ed8"])
                style_plotly(fig_bar, title=f"Top Values in {pick_cat}", height=350)
                st.plotly_chart(fig_bar, width="stretch")
            elif len(num_cols) >= 2:
                corr = raw_df[num_cols].corr()
                fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r")
                style_plotly(fig_corr, title="Numeric Correlation Matrix", height=350)
                st.plotly_chart(fig_corr, width="stretch")

    with t3:
        st.dataframe(raw_df.head(100), width="stretch", hide_index=True)
        st.download_button(
            "📥 Download Clean Copy (CSV)",
            raw_df.to_csv(index=False),
            file_name=f"inspected_{dataset_name}",
            mime="text/csv",
        )

    with t4:
        render_dataset_chatbot(
            key_prefix=f"generic_{dataset_name}",
            active_name=dataset_name,
            dataset_signature=f"{dataset_name}:{len(raw_df)}:{len(raw_df.columns)}",
            answer_fn=lambda q: answer_generic_question(q, raw_df, dataset_name),
            quick_prompts=[
                "How many rows and columns?",
                "Are there any missing values?",
                "Give me a dataset summary",
                f"Tell me about {raw_df.columns[0]}" if len(raw_df.columns) else "List all columns",
            ],
        )


def _format_breakdown(data, col, max_rows=6):
    """Build a markdown bullet list showing churn rate & counts per category."""
    tbl = churn_summary(data, col).head(max_rows)
    lines = []
    for _, row in tbl.iterrows():
        lines.append(f"- **{row[col]}**: **{row['Churn Rate']:.1f}%** ({int(row['Churned']):,} / {int(row['Customers']):,})")
    return "\n".join(lines)


def answer_generic_question(question, raw_df, dataset_name, usd_to_inr=None):
    """Answer simple dataset structure, missing-value, and column-level questions."""
    q = question.strip().lower()
    num_cols = raw_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in raw_df.columns if c not in num_cols]

    if any(k in q for k in ("row", "record", "size", "shape", "how many customer", "how big", "count")):
        return (
            f"**{dataset_name}** has **{len(raw_df):,} rows** and **{len(raw_df.columns)} columns** "
            f"({len(num_cols)} numeric, {len(cat_cols)} categorical/text)."
        )

    if any(k in q for k in ("column", "field", "feature", "schema", "header")):
        col_list = ", ".join(f"`{c}`" for c in raw_df.columns)
        return f"**Columns ({len(raw_df.columns)}):** {col_list}"

    if any(k in q for k in ("missing", "null", "na", "blank", "empty", "duplicate")):
        missing_per_col = raw_df.isna().sum()
        missing_cols = missing_per_col[missing_per_col > 0]
        dup_cnt = int(raw_df.duplicated().sum())
        if len(missing_cols) == 0:
            miss_txt = "No missing (`NaN`) cells were found in any column."
        else:
            miss_txt = "Missing cells found: " + ", ".join(f"`{c}` ({int(v)})" for c, v in missing_cols.items())
        return f"{miss_txt}\n\nExact duplicate rows: **{dup_cnt:,}**."

    # Check if the user asked about a specific column name
    for col in raw_df.columns:
        col_l = str(col).lower()
        if col_l in q or col_l.replace("_", " ") in q:
            series = raw_df[col]
            if pd.api.types.is_numeric_dtype(series):
                s = series.dropna()
                if usd_to_inr and col in ("MonthlyCharges", "TotalCharges"):
                    s_inr = s * usd_to_inr
                    return (
                        f"**`{col}` (INR):** count **{len(s):,}**, mean **{format_inr(s_inr.mean(), 2)}**, "
                        f"median **{format_inr(s_inr.median(), 2)}**, min **{format_inr(s_inr.min(), 2)}**, "
                        f"max **{format_inr(s_inr.max(), 2)}**."
                    )
                return (
                    f"**`{col}` (Numeric):** count **{len(s):,}**, mean **{s.mean():,.2f}**, "
                    f"median **{s.median():,.2f}**, min **{s.min():,.2f}**, max **{s.max():,.2f}**."
                )
            vc = series.astype(str).value_counts().head(5)
            bullets = "\n".join(f"- **{k}**: {int(v):,} ({v / len(raw_df) * 100:.1f}%)" for k, v in vc.items())
            return f"**`{col}`** has **{series.nunique(dropna=True):,}** unique values. Top values:\n{bullets}"

    if any(k in q for k in ("summary", "overview", "describe", "about", "tell me")):
        missing_total = int(raw_df.isna().sum().sum())
        dup_cnt = int(raw_df.duplicated().sum())
        return (
            f"**Dataset Summary (`{dataset_name}`):**\n"
            f"- Rows: **{len(raw_df):,}** | Columns: **{len(raw_df.columns)}**\n"
            f"- Numeric columns ({len(num_cols)}): {', '.join(f'`{c}`' for c in num_cols[:8]) or 'None'}\n"
            f"- Categorical columns ({len(cat_cols)}): {', '.join(f'`{c}`' for c in cat_cols[:8]) or 'None'}\n"
            f"- Missing cells: **{missing_total:,}** | Duplicate rows: **{dup_cnt:,}**"
        )

    return None


def answer_telecom_question(
    question,
    filtered_df,
    scored_df,
    model_results,
    active_name,
    has_actual_churn,
    selected_model_name,
    usd_to_inr,
):
    """Answer simple questions about the active telecom dataset, revenue (INR), risks, and 5 ML models."""
    q = question.strip().lower()
    total = len(filtered_df)
    churned = int(filtered_df["Churn"].eq("Yes").sum())
    stayed = total - churned
    rate = (churned / total * 100.0) if total else 0.0
    churn_mode = "actual `Churn`" if has_actual_churn else f"predicted churn (`{selected_model_name}`)"

    # 1. ML model questions
    if any(k in q for k in ("model", "best", "accuracy", "roc", "auc", "precision", "recall", "f1", "logistic", "xgboost", "random forest", "decision tree", "svm")):
        if model_results is not None and len(model_results):
            sorted_res = model_results.sort_values("ROC AUC", ascending=False).reset_index(drop=True)
            for _, row in sorted_res.iterrows():
                m_lower = str(row["Model"]).lower()
                if m_lower in q or ("xgb" in q and "xgboost" in m_lower):
                    return (
                        f"**{row['Model']}** metrics:\n"
                        f"- Accuracy: **{float(row['Accuracy']):.4f}**\n"
                        f"- Precision: **{float(row['Precision']):.4f}**\n"
                        f"- Recall: **{float(row['Recall']):.4f}**\n"
                        f"- F1 Score: **{float(row['F1 Score']):.4f}**\n"
                        f"- ROC-AUC: **{float(row['ROC AUC']):.4f}**"
                    )
            best = sorted_res.iloc[0]
            lines = "\n".join(
                f"- **{r['Model']}**: ROC-AUC **{float(r['ROC AUC']):.4f}**, Accuracy **{float(r['Accuracy']):.4f}**, F1 **{float(r['F1 Score']):.4f}**"
                for _, r in sorted_res.iterrows()
            )
            return f"**Best ML Model:** **{best['Model']}** (ROC-AUC **{float(best['ROC AUC']):.4f}**, Accuracy **{float(best['Accuracy']):.4f}**).\n\nAll 5 models:\n{lines}"
        return f"The currently active scoring model is **{selected_model_name}**."

    # 1b. Top / high-risk / risk categories (check before generic "highest" keyword)
    if any(k in q for k in ("risk", "riskiest", "top 5", "top 10", "probability")):
        low_cnt = int((scored_df["Risk Category"] == "Low").sum())
        med_cnt = int((scored_df["Risk Category"] == "Medium").sum())
        high_cnt = int((scored_df["Risk Category"] == "High").sum())
        summary = (
            f"**Risk Breakdown (`{selected_model_name}` across {len(scored_df):,} rows):**\n"
            f"- 🟢 **Low (<40%):** {low_cnt:,} ({low_cnt / len(scored_df) * 100:.1f}%)\n"
            f"- 🟠 **Medium (40%–69%):** {med_cnt:,} ({med_cnt / len(scored_df) * 100:.1f}%)\n"
            f"- 🔴 **High (≥70%):** {high_cnt:,} ({high_cnt / len(scored_df) * 100:.1f}%)"
        )
        if any(k in q for k in ("top", "list", "show", "who", "highest risk", "riskiest")):
            top5 = scored_df.sort_values("Churn Probability (%)", ascending=False).head(5)
            rows_txt = []
            for idx, r in top5.iterrows():
                cid = r["Customer ID"] if "Customer ID" in top5.columns else f"Row {idx}"
                bill = format_inr(float(r["MonthlyCharges"]) * usd_to_inr, 2) if "MonthlyCharges" in top5.columns else "—"
                rows_txt.append(f"- **{cid}**: **{r['Churn Probability (%)']:.1f}%** risk | {r.get('Contract', '—')} | {bill}/mo")
            summary += "\n\n**Top 5 Highest-Risk Customers:**\n" + "\n".join(rows_txt)
        return summary

    # 2. Highest / lowest churn drivers
    if any(k in q for k in ("highest", "most", "top driver", "why", "worst", "lowest", "least", "best segment")):
        if "contract" in q:
            return f"**Churn by Contract ({churn_mode}):**\n{_format_breakdown(filtered_df, 'Contract')}"
        if "internet" in q or "fiber" in q or "dsl" in q:
            return f"**Churn by Internet Service ({churn_mode}):**\n{_format_breakdown(filtered_df, 'InternetService')}"
        if "payment" in q or "check" in q or "autopay" in q:
            return f"**Churn by Payment Method ({churn_mode}):**\n{_format_breakdown(filtered_df, 'PaymentMethod')}"
        if "support" in q:
            return f"**Churn by Technical Support ({churn_mode}):**\n{_format_breakdown(filtered_df, 'TechSupport')}"

        findings = []
        for col, label in [("Contract", "Contract"), ("InternetService", "Internet Service"), ("PaymentMethod", "Payment Method"), ("TechSupport", "Tech Support")]:
            tbl = churn_summary(filtered_df, col)
            if len(tbl):
                top = tbl.iloc[0]
                low = tbl.iloc[-1]
                findings.append(f"- **{label}:** Highest is **{top[col]}** (**{top['Churn Rate']:.1f}%**); lowest is **{low[col]}** (**{low['Churn Rate']:.1f}%**)")
        return f"**Key Churn Drivers in `{active_name}` ({churn_mode}):**\n" + "\n".join(findings)

    # 3. Specific dimension breakdowns
    for keywords, col, label in [
        (("contract", "month-to-month", "one year", "two year"), "Contract", "Contract Type"),
        (("internet", "fiber", "dsl"), "InternetService", "Internet Service"),
        (("payment", "electronic check", "mailed check", "bank transfer", "credit card"), "PaymentMethod", "Payment Method"),
        (("tech support", "support"), "TechSupport", "Technical Support"),
        (("gender", "male", "female"), "gender", "Gender"),
        (("partner",), "Partner", "Partner"),
        (("dependent",), "Dependents", "Dependents"),
    ]:
        if any(k in q for k in keywords):
            return f"**{label} Breakdown ({churn_mode}):**\n{_format_breakdown(filtered_df, col)}"

    if "senior" in q:
        temp = filtered_df.copy()
        temp["SeniorLabel"] = temp["SeniorCitizen"].map({1: "Senior Citizen (1)", 0: "Non-Senior (0)"})
        return f"**Senior Citizen Breakdown ({churn_mode}):**\n{_format_breakdown(temp, 'SeniorLabel')}"

    if any(k in q for k in ("tenure", "new customer", "loyal", "how long", "lifecycle")):
        avg_ten = float(filtered_df["tenure"].mean())
        new_cnt = int((filtered_df["tenure"] < 12).sum())
        loyal_cnt = int((filtered_df["tenure"] >= 48).sum())
        tg_df = make_tenure_groups(filtered_df)
        return (
            f"**Tenure Overview:** Average tenure is **{avg_ten:.1f} months** "
            f"(New `<12m`: **{new_cnt:,}** | Loyal `48m+`: **{loyal_cnt:,}**).\n\n"
            f"Churn rate by tenure group:\n{_format_breakdown(tg_df, 'TenureGroup')}"
        )

    # 5. Revenue & INR charges
    if any(k in q for k in ("revenue", "money", "rupee", "inr", "bill", "charge", "cost", "spend", "loss", "exposure")):
        m_rev = float(filtered_df["MonthlyCharges"].sum()) * usd_to_inr
        c_rev = float(filtered_df.loc[filtered_df["Churn"].eq("Yes"), "MonthlyCharges"].sum()) * usd_to_inr
        avg_bill = float(filtered_df["MonthlyCharges"].mean()) * usd_to_inr
        avg_churn_bill = (
            float(filtered_df.loc[filtered_df["Churn"].eq("Yes"), "MonthlyCharges"].mean()) * usd_to_inr
            if churned > 0
            else 0.0
        )
        exp_pct = (c_rev / m_rev * 100.0) if m_rev else 0.0
        return (
            f"**Revenue & Billing Summary (1 USD = ₹{usd_to_inr:.2f}):**\n"
            f"- **Total Monthly Revenue:** {format_inr(m_rev, 0)}\n"
            f"- **Monthly Revenue Exposed / Lost:** {format_inr(c_rev, 0)} (**{exp_pct:.1f}%**)\n"
            f"- **Annualized Revenue at Risk:** {format_inr(c_rev * 12, 0)}\n"
            f"- **Average Monthly Charge (All):** {format_inr(avg_bill, 2)}\n"
            f"- **Average Monthly Charge (Churned / At-Risk):** {format_inr(avg_churn_bill, 2)}"
        )

    # 6. Overall churn rate / counts
    if any(k in q for k in ("churn rate", "churned", "stay", "retained", "churn")):
        return (
            f"In the current view of **`{active_name}`** (**{total:,}** customers, based on {churn_mode}):\n"
            f"- **Churned / At-Risk:** **{churned:,}** (**{rate:.1f}%**)\n"
            f"- **Retained / Stayed:** **{stayed:,}** (**{100.0 - rate:.1f}%**)"
        )

    # 7. Fall back to column/row/missing/summary Q&A (exclude derived scoring columns for schema counts)
    base_cols = [c for c in filtered_df.columns if c not in ("Predicted Churn", "Churn Probability (%)", "Risk Category")]
    generic_ans = answer_generic_question(question, filtered_df[base_cols], active_name, usd_to_inr=usd_to_inr)
    if generic_ans:
        return generic_ans

    return (
        f"I can answer questions about **`{active_name}`** and the 5 ML models. Try asking things like:\n"
        "- *What is the churn rate?*\n"
        "- *Which contract or payment method has the highest churn?*\n"
        "- *What is the monthly revenue at risk in rupees?*\n"
        "- *Show top 5 highest risk customers*\n"
        "- *Which ML model performs best?*\n"
        "- *How many rows, columns, or missing values are in this dataset?*"
    )


def render_dataset_chatbot(key_prefix, active_name, dataset_signature, answer_fn, quick_prompts):
    """Render an interactive tab-scoped Q&A chatbot for the active dataset."""
    sig_key = f"{key_prefix}_sig"
    hist_key = f"{key_prefix}_history"

    if st.session_state.get(sig_key) != dataset_signature:
        st.session_state[sig_key] = dataset_signature
        st.session_state[hist_key] = [
            {
                "role": "assistant",
                "content": f"Hi! Ask me anything about **`{active_name}`** — churn rate, top drivers, revenue in `₹`, high-risk customers, or ML model scores.",
            }
        ]

    st.markdown("**Quick Questions:**")
    q_cols = st.columns(len(quick_prompts))
    for idx, (col, prompt_txt) in enumerate(zip(q_cols, quick_prompts)):
        with col:
            if st.button(prompt_txt, key=f"{key_prefix}_quick_{idx}", width="stretch"):
                st.session_state[hist_key].append({"role": "user", "content": prompt_txt})
                st.session_state[hist_key].append({"role": "assistant", "content": answer_fn(prompt_txt)})

    for msg in st.session_state[hist_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    with st.form(f"{key_prefix}_form", clear_on_submit=True):
        in_col, send_col, clr_col = st.columns([5.5, 1.0, 1.0])
        with in_col:
            user_query = st.text_input(
                "Ask a question about the dataset",
                placeholder="e.g., What is the churn rate by contract? or What is the monthly revenue in ₹?",
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button("Ask", type="primary", width="stretch")
        with clr_col:
            cleared = st.form_submit_button("Clear", width="stretch")

    if cleared:
        st.session_state[hist_key] = [
            {
                "role": "assistant",
                "content": f"Chat cleared. Ask anything about **`{active_name}`**!",
            }
        ]
        st.rerun()
    elif submitted and user_query.strip():
        q_clean = user_query.strip()
        st.session_state[hist_key].append({"role": "user", "content": q_clean})
        st.session_state[hist_key].append({"role": "assistant", "content": answer_fn(q_clean)})
        st.rerun()


# ============================================================
# LOAD TRAINED ML ARTIFACTS
# ============================================================
try:
    best_model, scaler, feature_columns, model_bundle = load_artifacts()
except Exception as exc:
    st.error("Trained model artifacts could not be loaded.")
    st.code(str(exc))
    st.info("Run `python model.py` first and verify `models/` and `outputs/` exist.")
    st.stop()

if model_bundle and "models" in model_bundle:
    available_models = model_bundle["models"]
    best_model_name = model_bundle.get("best_model_name", next(iter(available_models)))
    benchmark_results_df = model_bundle.get("results")
    benchmark_evaluations = model_bundle.get("evaluations", {})
else:
    fallback_name = type(best_model).__name__
    available_models = {fallback_name: best_model}
    best_model_name = fallback_name
    benchmark_results_df = (
        pd.read_csv("outputs/model_results.csv")
        if os.path.exists("outputs/model_results.csv")
        else None
    )
    benchmark_evaluations = {}

model_names_ordered = list(available_models.keys())
default_model_index = (
    model_names_ordered.index(best_model_name)
    if best_model_name in model_names_ordered
    else 0
)


# ============================================================
# HERO & TOP DATASET UPLOAD BAR (FIRST THING USER SEES)
# ============================================================
st.markdown("""
<div class="hero">
    <div class="hero-badge">UPLOAD DATASET • FAST EDA • 5 ML MODELS • BULK &amp; INDIVIDUAL SCORING</div>
    <h1>📊 Telecom Customer Churn Intelligence</h1>
    <p>Upload any customer CSV at the top to immediately explore KPIs, churn drivers, revenue impact, bulk ML predictions, and model comparisons.</p>
</div>
""", unsafe_allow_html=True)

built_in_options = {}
if os.path.exists("data/telecom_churn.csv"):
    built_in_options["Default Telecom Dataset (telecom_churn.csv — 7,043 rows)"] = "data/telecom_churn.csv"
if os.path.exists("data/telecom_full_test_dataset.csv"):
    built_in_options["Synthetic Test Dataset (telecom_full_test_dataset.csv — 1,000 rows)"] = "data/telecom_full_test_dataset.csv"
if os.path.exists("data/test_dataset_high_risk_500.csv"):
    built_in_options["High-Risk Cohort Dataset (test_dataset_high_risk_500.csv — 500 rows)"] = "data/test_dataset_high_risk_500.csv"
if os.path.exists("data/test_dataset_unlabeled_250.csv"):
    built_in_options["Unlabeled Scoring Dataset (test_dataset_unlabeled_250.csv — 250 rows)"] = "data/test_dataset_unlabeled_250.csv"
if os.path.exists("data/new_customers_test_with_churn.csv"):
    built_in_options["Quick Sample Test (new_customers_test_with_churn.csv — 100 rows)"] = "data/new_customers_test_with_churn.csv"

with st.container(border=True):
    st.markdown('<div class="upload-header">📁 Step 1: Upload Your Dataset or Choose a Built-in Sample</div>', unsafe_allow_html=True)
    up_col1, up_col2, up_col3 = st.columns([1.6, 1.3, 1.1])

    with up_col1:
        uploaded_file = st.file_uploader(
            "Upload CSV Dataset",
            type=["csv"],
            key="main_csv_uploader",
            help="Upload a customer CSV (with or without a Churn column) or any CSV for fast EDA.",
            label_visibility="collapsed",
        )

    with up_col2:
        selected_builtin_label = st.selectbox(
            "Or Use Built-in Dataset",
            list(built_in_options.keys()),
            index=0,
            disabled=uploaded_file is not None,
            help="Active whenever no custom CSV file is uploaded on the left.",
        )

    with up_col3:
        selected_model_name = st.selectbox(
            "Active ML Scoring Model",
            model_names_ordered,
            index=default_model_index,
            key="active_model_select",
            help="Used to score the active dataset and individual customer profiles.",
        )

    with st.expander("📋 Required Telecom Schema & Sample CSV Templates", expanded=False):
        st.markdown(
            "**Required columns (19) for ML Churn Scoring:** `"
            + "`, `".join(REQUIRED_FEATURE_COLUMNS)
            + "`\n\n"
            "**Optional columns:** `customerID` (shown in results), `Churn` (`Yes`/`No` — if absent, the active ML model predicts churn automatically)."
        )
        if os.path.exists("data/telecom_churn.csv"):
            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "⬇️ Sample CSV (Without Churn)",
                    build_sample_csv("data/telecom_churn.csv", include_churn=False, n_rows=25),
                    file_name="sample_customers_unlabeled.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "⬇️ Sample CSV (With Churn)",
                    build_sample_csv("data/telecom_churn.csv", include_churn=True, n_rows=25),
                    file_name="sample_customers_with_churn.csv",
                    mime="text/csv",
                    width="stretch",
                )

# Load active dataset from upload or selected built-in path
raw_active_df = None
active_dataset_name = ""
dataset_key = ""
is_custom_upload = uploaded_file is not None

if is_custom_upload:
    try:
        file_bytes = uploaded_file.getvalue()
        raw_active_df = parse_uploaded_csv(file_bytes)
        active_dataset_name = uploaded_file.name
        dataset_key = f"upload:{uploaded_file.name}:{hashlib.md5(file_bytes).hexdigest()}"
    except Exception as exc:
        st.error(f"Could not read uploaded CSV `{uploaded_file.name}`: {exc}")
        st.stop()
else:
    chosen_path = built_in_options.get(selected_builtin_label)
    if not chosen_path:
        st.warning("Upload a CSV dataset above to get started.")
        st.stop()
    raw_active_df = load_csv_from_path(chosen_path)
    active_dataset_name = os.path.basename(chosen_path)
    dataset_key = f"builtin:{chosen_path}:{os.path.getmtime(chosen_path)}"

# Check if active CSV matches the 19-column telecom schema
trimmed_headers = [str(c).strip() for c in raw_active_df.columns]
missing_telecom_cols = [c for c in REQUIRED_FEATURE_COLUMNS if c not in trimmed_headers]

if missing_telecom_cols:
    with st.expander(f"👀 Preview: {active_dataset_name} ({len(raw_active_df):,} rows × {len(raw_active_df.columns)} cols)", expanded=False):
        st.dataframe(raw_active_df.head(10), width="stretch", hide_index=True)
    render_generic_dataset_dashboard(raw_active_df, active_dataset_name)
    st.stop()

# Validate & score telecom dataset (cached for fast switching)
active_model = available_models[selected_model_name]
try:
    df, scored_results_df, full_export_df, has_actual_churn, val_warnings = score_telecom_dataset(
        active_model,
        scaler,
        feature_columns,
        selected_model_name,
        dataset_key,
        raw_active_df,
    )
except ValueError as val_err:
    st.error(f"Incompatible CSV Dataset `{active_dataset_name}`: {val_err}")
    with st.expander("See allowed schema and category values"):
        st.write("Required columns:", REQUIRED_FEATURE_COLUMNS)
        st.json(ALLOWED_CATEGORIES)
    st.stop()
except Exception as exc:
    st.error(f"Could not process `{active_dataset_name}`: {exc}")
    st.stop()

for warn_msg in val_warnings:
    st.warning(warn_msg)

status_label = (
    f"Labeled (<code>Churn</code> column detected — evaluating actual churn &amp; scoring with <b>{selected_model_name}</b>)"
    if has_actual_churn
    else f"Unlabeled (no <code>Churn</code> column — live risk predictions generated via <b>{selected_model_name}</b>)"
)

st.markdown(
    f'<div class="insight"><b>Active Dataset:</b> <code>{active_dataset_name}</code> • '
    f'<b>{len(df):,}</b> valid rows × <b>{len(raw_active_df.columns)}</b> columns • {status_label}</div>',
    unsafe_allow_html=True,
)

with st.expander("👀 Quick Data Preview (First 10 Rows)", expanded=False):
    st.dataframe(raw_active_df.head(10), width="stretch", hide_index=True)


# ============================================================
# SIDEBAR BUSINESS FILTERS
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <h3>📡 Churn Intelligence</h3>
        <p>Fast Upload, EDA &amp; ML Scoring</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🔎 Data Filters")
    st.caption("Slice the active dataset across all analytics tabs.")

    contract_options = ["All"] + sorted(df["Contract"].dropna().unique().tolist())
    internet_options = ["All"] + sorted(df["InternetService"].dropna().unique().tolist())
    payment_options = ["All"] + sorted(df["PaymentMethod"].dropna().unique().tolist())

    selected_contract = st.multiselect("Contract", contract_options, default=["All"])
    selected_internet = st.multiselect("Internet Service", internet_options, default=["All"])
    selected_payment = st.multiselect("Payment Method", payment_options, default=["All"])

    filtered = df.copy()
    if selected_contract and "All" not in selected_contract:
        filtered = filtered[filtered["Contract"].isin(selected_contract)]
    if selected_internet and "All" not in selected_internet:
        filtered = filtered[filtered["InternetService"].isin(selected_internet)]
    if selected_payment and "All" not in selected_payment:
        filtered = filtered[filtered["PaymentMethod"].isin(selected_payment)]

    st.divider()
    st.markdown("### 📊 Current Slice")
    st.metric("Customers in view", f"{len(filtered):,}")
    churn_metric_title = "Churn rate in view" if has_actual_churn else "Predicted churn rate"
    st.metric(
        churn_metric_title,
        f'{(filtered["Churn"].eq("Yes").mean() * 100):.1f}%' if len(filtered) else "0.0%",
    )

    st.divider()
    st.markdown("### 💱 Currency (INR)")
    usd_to_inr = st.number_input(
        "USD → INR Rate (₹)",
        min_value=1.0,
        max_value=200.0,
        value=DEFAULT_USD_TO_INR,
        step=0.5,
        key="usd_to_inr_rate",
        help="Dataset billing amounts are converted to Indian Rupees (₹) for display while ML inputs remain on training scale.",
    )

    st.divider()
    st.markdown("### 🏆 Champion Model")
    best_auc_display = (
        f"{benchmark_evaluations[best_model_name]['auc']:.4f}"
        if best_model_name in benchmark_evaluations
        else "Evaluated"
    )
    st.info(f"**{best_model_name}**\n\nBenchmark ROC-AUC: `{best_auc_display}`")

if len(filtered) == 0:
    st.warning("No customers match the selected sidebar filters. Please broaden your filter selections.")
    st.stop()


# ============================================================
# PRECOMPUTE FILTERED METRICS
# ============================================================
total_customers = len(filtered)
churned_customers = int(filtered["Churn"].eq("Yes").sum())
churn_rate = churned_customers / total_customers * 100.0
monthly_revenue = float(filtered["MonthlyCharges"].sum())
churned_revenue = float(filtered.loc[filtered["Churn"].eq("Yes"), "MonthlyCharges"].sum())

churn_noun = "Churned" if has_actual_churn else "Predicted Churn"
rate_noun = "Churn Rate" if has_actual_churn else "Predicted Churn Rate"


# ============================================================
# 8 STREAMLINED DASHBOARD TABS
# ============================================================
tabs = st.tabs([
    "1. Overview & KPIs",
    "2. Churn Analysis",
    "3. Segmentation & Revenue",
    "4. Scored Dataset & Export",
    "5. Individual Prediction",
    "6. ML Model Comparison",
    "7. Recommendations",
    "8. Ask Dataset (Chatbot)",
])


# ============================================================
# TAB 1 - OVERVIEW & KPIs
# ============================================================
with tabs[0]:
    st.markdown('<div class="section-title">📌 Overview &amp; Key Data Metrics</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Immediate snapshot of customer count, churn exposure, and recurring monthly revenue for the active dataset.</div>',
        unsafe_allow_html=True,
    )

    kpis = [
        ("👥 Total Customers", f"{total_customers:,}", "Filtered records", ""),
        (f"🚪 {churn_noun}", f"{churned_customers:,}", "High-risk / lost accounts", "danger"),
        (f"📉 {rate_noun}", f"{churn_rate:.1f}%", "Share of active view", "warning"),
        ("💰 Monthly Revenue", money(monthly_revenue, usd_to_inr), "Total monthly billing (INR)", ""),
        ("⚠️ Revenue Exposed", money(churned_revenue, usd_to_inr), "Monthly charges at risk (INR)", "danger"),
    ]

    cols = st.columns(5)
    for col, (label, val, help_txt, variant) in zip(cols, kpis):
        with col:
            render_kpi_card(label, val, help_txt, variant)

    c1, c2 = st.columns(2)
    with c1:
        draw_churn_chart(filtered, "Contract", f"{rate_noun} by Contract Type")
    with c2:
        lifecycle = make_tenure_groups(filtered)
        draw_churn_chart(lifecycle, "TenureGroup", f"{rate_noun} by Customer Tenure")

    with st.expander("📋 Dataset Statistics Summary (Numeric Features in INR)", expanded=False):
        summary_df = filtered[[c for c in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn Probability (%)"] if c in filtered.columns]].copy()
        if "MonthlyCharges" in summary_df.columns:
            summary_df["MonthlyCharges (₹)"] = summary_df.pop("MonthlyCharges") * usd_to_inr
        if "TotalCharges" in summary_df.columns:
            summary_df["TotalCharges (₹)"] = summary_df.pop("TotalCharges") * usd_to_inr
        st.dataframe(summary_df.describe().round(2), width="stretch")


# ============================================================
# TAB 2 - CHURN ANALYSIS
# ============================================================
with tabs[1]:
    st.markdown('<div class="section-title">🔍 Churn Driver Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Pinpoint which contracts, services, billing methods, and support tiers carry the highest churn risk.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        draw_churn_chart(filtered, "Contract", f"{rate_noun} by Contract")
    with c2:
        draw_churn_chart(filtered, "InternetService", f"{rate_noun} by Internet Service")

    c3, c4 = st.columns(2)
    with c3:
        draw_churn_chart(filtered, "PaymentMethod", f"{rate_noun} by Payment Method")
    with c4:
        draw_churn_chart(filtered, "TechSupport", f"{rate_noun} by Technical Support")


# ============================================================
# TAB 3 - CUSTOMER SEGMENTATION & REVENUE IMPACT
# ============================================================
with tabs[2]:
    st.markdown('<div class="section-title">👥 Segmentation &amp; Revenue Impact</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Lifecycle tiers, monthly spend bands, and recurring revenue exposure across the active dataset.</div>',
        unsafe_allow_html=True,
    )

    segment_df = make_tenure_groups(filtered)
    charge_df = make_charge_groups(filtered, usd_to_inr)

    s1, s2 = st.columns(2)
    with s1:
        draw_churn_chart(segment_df, "TenureGroup", f"{rate_noun} by Tenure Group")
    with s2:
        draw_churn_chart(charge_df, "ChargeBand", f"{rate_noun} by Monthly Charge Band (₹)")

    exposure = churned_revenue / monthly_revenue * 100 if monthly_revenue else 0.0
    avg_churned_bill = (
        float(filtered.loc[filtered["Churn"].eq("Yes"), "MonthlyCharges"].mean())
        if churned_customers > 0
        else 0.0
    )

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card("🆕 New (<12m)", f"{int((filtered['tenure'] < 12).sum()):,}", "Early lifecycle", "warning")
    with r2:
        render_kpi_card("⭐ Loyal (48m+)", f"{int((filtered['tenure'] >= 48).sum()):,}", "Established accounts", "success")
    with r3:
        render_kpi_card("📊 Revenue Exposure", f"{exposure:.1f}%", f"{money(churned_revenue * 12, usd_to_inr)}/yr annualized", "danger")
    with r4:
        render_kpi_card("💳 Avg At-Risk Bill", money(avg_churned_bill, usd_to_inr, decimals=2), "Per churned/at-risk account", "")

    rev_col1, rev_col2 = st.columns(2)
    with rev_col1:
        revenue_status = (
            filtered.groupby("Churn", as_index=False)["MonthlyCharges"]
            .sum()
            .rename(columns={"MonthlyCharges": "Monthly Revenue USD"})
        )
        revenue_status["Monthly Revenue (₹)"] = revenue_status["Monthly Revenue USD"] * usd_to_inr
        revenue_status["Status"] = revenue_status["Churn"].map({"No": "Retained", "Yes": churn_noun})
        fig_rev1 = px.bar(
            revenue_status,
            x="Status",
            y="Monthly Revenue (₹)",
            color="Status",
            text=revenue_status["Monthly Revenue USD"].map(lambda v: money(v, usd_to_inr)),
            color_discrete_map={"Retained": "#1d4ed8", churn_noun: "#dc2626"},
        )
        fig_rev1.update_traces(textposition="outside", hovertemplate="<b>%{x}</b><br>Monthly Revenue: %{text}<extra></extra>")
        fig_rev1.update_layout(showlegend=False)
        fig_rev1.update_yaxes(title="Monthly Charges (₹)", range=[0, max(1000, float(revenue_status["Monthly Revenue (₹)"].max()) * 1.18)])
        fig_rev1.update_xaxes(title="")
        style_plotly(fig_rev1, title=f"Monthly Revenue (₹): Retained vs {churn_noun}", height=340)
        st.plotly_chart(fig_rev1, width="stretch")

    with rev_col2:
        contract_rev = (
            filtered.groupby(["Contract", "Churn"], as_index=False)["MonthlyCharges"]
            .sum()
            .rename(columns={"MonthlyCharges": "Monthly Revenue USD"})
        )
        contract_rev["Monthly Revenue (₹)"] = contract_rev["Monthly Revenue USD"] * usd_to_inr
        contract_rev["Status"] = contract_rev["Churn"].map({"No": "Retained", "Yes": churn_noun})
        fig_rev2 = px.bar(
            contract_rev,
            x="Contract",
            y="Monthly Revenue (₹)",
            color="Status",
            barmode="group",
            text=contract_rev["Monthly Revenue USD"].map(lambda v: money(v, usd_to_inr)),
            color_discrete_map={"Retained": "#172554", churn_noun: "#ef4444"},
        )
        fig_rev2.update_traces(textposition="outside", hovertemplate="<b>%{x} (%{fullData.name})</b><br>Monthly Revenue: %{text}<extra></extra>")
        fig_rev2.update_yaxes(title="Monthly Charges (₹)", range=[0, max(1000, float(contract_rev["Monthly Revenue (₹)"].max()) * 1.2)])
        fig_rev2.update_xaxes(title="")
        style_plotly(fig_rev2, title="Monthly Revenue Breakdown by Contract (₹)", height=340)
        st.plotly_chart(fig_rev2, width="stretch")


# ============================================================
# TAB 4 - SCORED DATASET & BULK EXPORT
# ============================================================
with tabs[3]:
    st.markdown('<div class="section-title">📂 Scored Dataset &amp; Risk Distribution</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-subtitle">Full predictions for <code>{active_dataset_name}</code> using <b>{selected_model_name}</b>. Switch models at the top anytime.</div>',
        unsafe_allow_html=True,
    )

    total_scored = len(scored_results_df)
    pred_yes = int((scored_results_df["Predicted Churn"] == "Yes").sum())
    low_cnt = int((scored_results_df["Risk Category"] == "Low").sum())
    med_cnt = int((scored_results_df["Risk Category"] == "Medium").sum())
    high_cnt = int((scored_results_df["Risk Category"] == "High").sum())

    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        render_kpi_card("👥 Scored Rows", f"{total_scored:,}", active_dataset_name, "")
    with b2:
        render_kpi_card("🚪 Predicted Churn", f"{pred_yes:,}", f"{(pred_yes / total_scored * 100):.1f}% of dataset", "danger")
    with b3:
        render_kpi_card("🟢 Low Risk", f"{low_cnt:,}", "Probability < 40%", "success")
    with b4:
        render_kpi_card("🟠 Medium Risk", f"{med_cnt:,}", "Probability 40%–69%", "warning")
    with b5:
        render_kpi_card("🔴 High Risk", f"{high_cnt:,}", "Probability ≥ 70%", "danger")

    ch1, ch2 = st.columns(2)
    with ch1:
        risk_counts = pd.DataFrame({
            "Risk Category": ["Low", "Medium", "High"],
            "Customers": [low_cnt, med_cnt, high_cnt],
        })
        risk_counts["Share (%)"] = risk_counts["Customers"] / total_scored * 100 if total_scored else 0.0
        fig_risk_bar = px.bar(
            risk_counts,
            x="Risk Category",
            y="Customers",
            color="Risk Category",
            text=risk_counts.apply(lambda r: f"{int(r['Customers']):,} ({r['Share (%)']:.1f}%)", axis=1),
            color_discrete_map={"Low": "#16a34a", "Medium": "#f59e0b", "High": "#dc2626"},
        )
        fig_risk_bar.update_traces(textposition="outside")
        fig_risk_bar.update_layout(showlegend=False)
        fig_risk_bar.update_yaxes(title="Customers", range=[0, max(5, int(risk_counts["Customers"].max() * 1.22))])
        style_plotly(fig_risk_bar, title="Customer Count by Risk Category", height=340)
        st.plotly_chart(fig_risk_bar, width="stretch")

    with ch2:
        fig_prob_hist = px.histogram(
            scored_results_df,
            x="Churn Probability (%)",
            nbins=20,
            color="Risk Category",
            color_discrete_map={"Low": "#16a34a", "Medium": "#f59e0b", "High": "#dc2626"},
        )
        fig_prob_hist.add_vline(x=40, line_dash="dash", line_color="#d97706")
        fig_prob_hist.add_vline(x=70, line_dash="dash", line_color="#dc2626")
        fig_prob_hist.update_xaxes(title="Churn Probability (%)", range=[0, 100])
        fig_prob_hist.update_yaxes(title="Customers")
        style_plotly(fig_prob_hist, title="Churn Probability Distribution", height=340)
        st.plotly_chart(fig_prob_hist, width="stretch")

    filter_risk = st.multiselect(
        "Filter displayed rows by Risk Category",
        ["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key="bulk_risk_filter",
    )
    scored_display_df = scored_results_df.copy()
    if "MonthlyCharges" in scored_display_df.columns:
        scored_display_df["MonthlyCharges (₹)"] = (scored_display_df["MonthlyCharges"] * usd_to_inr).round(2)
        scored_display_df = scored_display_df.drop(columns=["MonthlyCharges"])
    if "TotalCharges" in scored_display_df.columns:
        scored_display_df["TotalCharges (₹)"] = (scored_display_df["TotalCharges"] * usd_to_inr).round(2)
        scored_display_df = scored_display_df.drop(columns=["TotalCharges"])

    inr_export_df = full_export_df.copy()
    if "MonthlyCharges" in inr_export_df.columns:
        inr_export_df["MonthlyCharges_INR"] = (inr_export_df["MonthlyCharges"] * usd_to_inr).round(2)
    if "TotalCharges" in inr_export_df.columns:
        inr_export_df["TotalCharges_INR"] = (inr_export_df["TotalCharges"] * usd_to_inr).round(2)

    display_df = (
        scored_display_df[scored_display_df["Risk Category"].isin(filter_risk)]
        if filter_risk
        else scored_display_df
    )
    st.dataframe(display_df.sort_values("Churn Probability (%)", ascending=False), width="stretch", hide_index=True)

    st.download_button(
        "📥 Download Complete Scored Results (CSV)",
        inr_export_df.to_csv(index=False),
        file_name=f"scored_{active_dataset_name}",
        mime="text/csv",
        type="primary",
    )


# ============================================================
# TAB 5 - INDIVIDUAL CUSTOMER PREDICTION
# ============================================================
with tabs[4]:
    st.markdown('<div class="section-title">🎯 Individual Customer Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Test any single customer profile across any of the five trained models.</div>',
        unsafe_allow_html=True,
    )

    ind_model_name = st.selectbox(
        "Select ML Model for Individual Prediction",
        model_names_ordered,
        index=default_model_index,
        key="individual_model_select",
    )
    ind_model = available_models[ind_model_name]

    with st.expander("👤 Customer Profile", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with c2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        with c3:
            device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with st.expander("💳 Contract & Billing", expanded=True):
        b1, b2, b3 = st.columns(3)
        with b1:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        with b2:
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
        with b3:
            default_monthly_inr = round(70.0 * usd_to_inr, 2)
            monthly_inr = st.number_input(
                "Monthly Charges (₹)",
                min_value=0.0,
                max_value=100000.0,
                value=default_monthly_inr,
                step=1.0,
            )
            total_inr = st.number_input(
                "Total Charges (₹)",
                min_value=0.0,
                max_value=10000000.0,
                value=round(float(max(monthly_inr * max(tenure, 1), monthly_inr)), 2),
                step=1.0,
            )
            monthly = monthly_inr / usd_to_inr
            total = total_inr / usd_to_inr
            st.caption(f"Scored in model scale using 1 USD = ₹{usd_to_inr:.2f}.")

    if st.button("🚀 Predict Churn Risk", type="primary", width="stretch"):
        values = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        X_input = prepare_single_input(values, feature_columns, scaler, ind_model_name)
        pred_val = int(ind_model.predict(X_input)[0])
        predicted_status = "Yes" if pred_val == 1 else "No"
        probability = float(predict_probabilities(ind_model, X_input)[0])
        risk = classify_risk(probability)

        if risk == "High":
            risk_class, action = "risk-high", "Immediate personalized retention outreach"
        elif risk == "Medium":
            risk_class, action = "risk-medium", "Proactive retention campaign & plan check"
        else:
            risk_class, action = "risk-low", "Normal engagement & loyalty benefits"

        revenue_at_risk_inr = monthly_inr * probability
        res_col, exp_col = st.columns(2)
        with res_col:
            st.markdown(
                f"""
                <div class="{risk_class}">
                    <div class="muted">Estimated Churn Probability ({ind_model_name})</div>
                    <div class="risk-number">{probability:.1%}</div>
                    <p><b>Predicted Churn:</b> {predicted_status} &nbsp;|&nbsp; <b>Risk:</b> {risk}</p>
                    <p><b>Recommended action:</b> {action}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with exp_col:
            st.metric("Estimated Monthly Revenue at Risk", format_inr(revenue_at_risk_inr, decimals=2))
            signals = []
            if contract == "Month-to-month":
                signals.append("Month-to-month contract")
            if tenure < 12:
                signals.append("Short tenure (<12 months)")
            if internet_service == "Fiber optic":
                signals.append("Fiber optic internet")
            if tech_support == "No":
                signals.append("No Tech Support add-on")
            if online_security == "No":
                signals.append("No Online Security add-on")
            if payment == "Electronic check":
                signals.append("Electronic check payment")
            st.markdown("**Detected Signals:** " + (", ".join(signals) if signals else "No major risk signals."))


# ============================================================
# TAB 6 - ML MODEL COMPARISON
# ============================================================
with tabs[5]:
    st.markdown('<div class="section-title">🤖 ML Model Comparison (5 Models)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Compare all five classifiers on the active labeled dataset (if uploaded) and the benchmark 80/20 test split.</div>',
        unsafe_allow_html=True,
    )

    live_results_df, live_evals = (None, {})
    if has_actual_churn:
        live_results_df, live_evals = evaluate_all_models_on_dataset(
            available_models, scaler, feature_columns, dataset_key, raw_active_df
        )

    use_live = (
        live_results_df is not None
        and len(live_results_df) > 0
        and active_dataset_name != "telecom_churn.csv"
    )
    active_results = live_results_df if use_live else benchmark_results_df
    active_evals = live_evals if use_live else benchmark_evaluations
    eval_label = f"Uploaded / Active Dataset ({active_dataset_name})" if use_live else "Benchmark 80/20 Stratified Test Split"

    if active_results is not None and len(active_results):
        sorted_results = active_results.sort_values("ROC AUC", ascending=False).reset_index(drop=True)
        best_row = sorted_results.iloc[0]
        st.success(
            f"🏆 Best Model on **{eval_label}**: **{best_row['Model']}** | "
            f"ROC-AUC: **{float(best_row['ROC AUC']):.4f}** | "
            f"Accuracy: **{float(best_row['Accuracy']):.4f}** | "
            f"F1 Score: **{float(best_row['F1 Score']):.4f}**"
        )

        st.dataframe(
            sorted_results.style.format({
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1 Score": "{:.4f}",
                "ROC AUC": "{:.4f}",
            }).highlight_max(subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"], color="#dbeafe"),
            width="stretch",
            hide_index=True,
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            melted = sorted_results.melt(
                id_vars="Model",
                value_vars=["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cmp = px.bar(
                melted,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                color_discrete_sequence=["#0f172a", "#1d4ed8", "#3b82f6", "#0ea5e9", "#16a34a"],
            )
            fig_cmp.update_yaxes(range=[0, 1.0], title="Score")
            fig_cmp.update_xaxes(title="")
            style_plotly(fig_cmp, title="All 5 Models: Metric Comparison", height=370)
            st.plotly_chart(fig_cmp, width="stretch")

        with m_col2:
            if active_evals:
                fig_roc = go.Figure()
                roc_colors = ["#1d4ed8", "#059669", "#0ea5e9", "#7c3aed", "#f59e0b"]
                for idx, m_name in enumerate(sorted_results["Model"]):
                    ev = active_evals.get(m_name)
                    if ev is None:
                        continue
                    fig_roc.add_trace(go.Scatter(
                        x=ev["fpr"],
                        y=ev["tpr"],
                        mode="lines",
                        name=f"{m_name} (AUC = {ev['auc']:.3f})",
                        line=dict(width=3 if idx == 0 else 1.8, color=roc_colors[idx % len(roc_colors)]),
                    ))
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline",
                    line=dict(dash="dash", color="#94a3b8", width=1.5),
                ))
                fig_roc.update_xaxes(title="False Positive Rate", range=[0, 1])
                fig_roc.update_yaxes(title="True Positive Rate", range=[0, 1.02])
                style_plotly(fig_roc, title="ROC Curve Comparison (All 5 Models)", height=370)
                st.plotly_chart(fig_roc, width="stretch")

    inspect_model_name = st.selectbox(
        "Inspect Diagnostics for Model",
        model_names_ordered,
        index=default_model_index,
        key="eval_model_select",
    )

    if inspect_model_name in active_evals:
        ev = active_evals[inspect_model_name]
        diag_left, diag_right = st.columns(2)
        with diag_left:
            fig_cm = px.imshow(
                ev["confusion_matrix"],
                text_auto=True,
                x=["Predicted: No", "Predicted: Yes"],
                y=["Actual: No", "Actual: Yes"],
                color_continuous_scale="Blues",
                aspect="auto",
            )
            fig_cm.update_coloraxes(showscale=False)
            style_plotly(fig_cm, title=f"Confusion Matrix — {inspect_model_name}", height=350)
            st.plotly_chart(fig_cm, width="stretch")

        with diag_right:
            bench_ev = benchmark_evaluations.get(inspect_model_name, {})
            feat_imp = bench_ev.get("feature_importance")
            if feat_imp is not None and len(feat_imp):
                top_imp = feat_imp.head(12).iloc[::-1]
                if "Direction" in top_imp.columns and inspect_model_name == "Logistic Regression":
                    fig_fi = px.bar(
                        top_imp,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={"Increases Churn": "#dc2626", "Reduces Churn": "#16a34a"},
                    )
                    fig_fi.update_xaxes(title="|Model Coefficient|")
                else:
                    fig_fi = px.bar(
                        top_imp,
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        color="Importance",
                        color_continuous_scale=["#93c5fd", "#2563eb", "#172554"],
                    )
                    fig_fi.update_coloraxes(showscale=False)
                    fig_fi.update_xaxes(title="Feature Importance")
                fig_fi.update_yaxes(title="")
                style_plotly(fig_fi, title=f"Top Churn Drivers — {inspect_model_name}", height=350)
                st.plotly_chart(fig_fi, width="stretch")
            else:
                st.info(f"Feature importance is not exposed natively for {inspect_model_name} (RBF kernel).")


# ============================================================
# TAB 7 - BUSINESS RECOMMENDATIONS & EXPORT
# ============================================================
with tabs[6]:
    st.markdown('<div class="section-title">💡 Retention Strategy &amp; Data Export</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Actionable retention recommendations derived directly from the active dataset.</div>',
        unsafe_allow_html=True,
    )

    drivers = []
    for col_name, label in [
        ("Contract", "contract"),
        ("InternetService", "internet service"),
        ("PaymentMethod", "payment method"),
        ("TechSupport", "tech support"),
    ]:
        temp = churn_summary(filtered, col_name)
        if len(temp):
            top_row = temp.iloc[0]
            drivers.append((label, str(top_row[col_name]), float(top_row["Churn Rate"])))

    rc1, rc2 = st.columns(2)
    if drivers:
        label, segment, rate = drivers[0]
        with rc1:
            st.markdown(
                f"""
                <div class="action-card">
                    <h4>📄 Contract Migration Strategy</h4>
                    <p>Top {label} risk segment: <b>{segment}</b> at <b>{rate:.1f}%</b>.
                    Offer annual-plan incentives or locked-rate discounts to migrate month-to-month accounts.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    if len(drivers) > 1:
        label, segment, rate = drivers[1]
        with rc2:
            st.markdown(
                f"""
                <div class="action-card">
                    <h4>🌐 Service &amp; Support Quality</h4>
                    <p><b>{segment}</b> shows the highest risk in {label} at <b>{rate:.1f}%</b>.
                    Bundle proactive Tech Support and Online Security onboarding for high-speed subscribers.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    rc3, rc4 = st.columns(2)
    if len(drivers) > 2:
        label, segment, rate = drivers[2]
        with rc3:
            st.markdown(
                f"""
                <div class="action-card">
                    <h4>💳 Billing &amp; Autopay Optimization</h4>
                    <p><b>{segment}</b> carries <b>{rate:.1f}%</b> risk in {label}.
                    Incentivize automatic bank-transfer or credit-card autopay enrollment.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with rc4:
        st.markdown(
            """
            <div class="action-card">
                <h4>🎯 Prioritized High-Risk Outreach</h4>
                <p>Export the scored dataset in Tab 4 and prioritize High-Risk (≥70%) accounts with the highest Monthly Charges first.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.download_button(
        "📥 Download Filtered Active Dataset (CSV)",
        filtered.to_csv(index=False),
        file_name=f"filtered_{active_dataset_name}",
        mime="text/csv",
    )


# ============================================================
# TAB 8 - DATASET Q&A CHATBOT
# ============================================================
with tabs[7]:
    st.markdown('<div class="section-title">💬 Ask Dataset Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-subtitle">Ask simple questions about <code>{active_dataset_name}</code>, churn drivers, revenue in ₹, top risk accounts, or ML models.</div>',
        unsafe_allow_html=True,
    )

    chat_live_results, _ = (
        evaluate_all_models_on_dataset(available_models, scaler, feature_columns, dataset_key, raw_active_df)
        if has_actual_churn
        else (None, {})
    )
    chat_use_live = (
        chat_live_results is not None
        and len(chat_live_results) > 0
        and active_dataset_name != "telecom_churn.csv"
    )
    chat_model_results = chat_live_results if chat_use_live else benchmark_results_df

    render_dataset_chatbot(
        key_prefix="telecom_chat",
        active_name=active_dataset_name,
        dataset_signature=f"{dataset_key}:{len(filtered)}:{selected_model_name}:{usd_to_inr}",
        answer_fn=lambda q: answer_telecom_question(
            question=q,
            filtered_df=filtered,
            scored_df=scored_results_df,
            model_results=chat_model_results,
            active_name=active_dataset_name,
            has_actual_churn=has_actual_churn,
            selected_model_name=selected_model_name,
            usd_to_inr=usd_to_inr,
        ),
        quick_prompts=[
            "What is the churn rate?",
            "Which contract has highest churn?",
            "What is the monthly revenue in ₹?",
            "Show top 5 highest risk customers",
            "Which ML model is best?",
        ],
    )

st.markdown(
    '<div class="footer">Telecom Customer Churn Intelligence • Fast Upload, Analytics &amp; 5-Model ML Scoring</div>',
    unsafe_allow_html=True,
)
