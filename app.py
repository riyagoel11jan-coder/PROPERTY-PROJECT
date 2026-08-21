from pathlib import Path
import math

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Property Price Intelligence",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

def fmt(
    value,
    digits=3,
    suffix="",
    comma=False,
    currency=False
):
    try:
        number = float(value)
    except Exception:
        return "N/A"

    if not math.isfinite(number):
        return "N/A"

    if currency:
        return f"${number:,.{digits}f}{suffix}"

    if comma:
        return f"{number:,.{digits}f}{suffix}"

    return f"{number:.{digits}f}{suffix}"




ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "property_price_model.joblib"
TEST_FILE = ROOT / "property_price_test_predictions.csv"

DARK = "#3E2723"
BROWN = "#5D4037"
MID = "#795548"
TAUPE = "#8D6E63"
TAN = "#A9826F"
GOLD = "#C7A17A"
BEIGE = "#D7CCC8"
CREAM = "#F3E8E1"
LIGHT = "#FCF9F7"
WHITE = "#FFFFFF"
CHART_COLORS = [
    DARK,
    BROWN,
    MID,
    TAUPE,
    TAN,
    GOLD,
    BEIGE,
    CREAM
]

px.defaults.color_discrete_sequence = CHART_COLORS
px.defaults.color_continuous_scale = [
    BEIGE,
    GOLD,
    TAUPE,
    MID,
    BROWN,
    DARK
]

# ─────────────────────────────────────────────────────────────
# VISUAL SYSTEM
# ─────────────────────────────────────────────────────────────

st.markdown(
    f"""
    <style>
    .stApp {{
        background:
            radial-gradient(circle at 92% 5%, rgba(199,161,122,.12), transparent 24%),
            {LIGHT};
        color:{DARK};
    }}

    .block-container {{
        max-width:1460px;
        padding-top:1.1rem;
        padding-bottom:2.2rem;
    }}

    [data-testid="stSidebar"] {{
        background:linear-gradient(180deg,{DARK} 0%,{BROWN} 62%,{MID} 100%);
        border-right:1px solid rgba(255,255,255,.10);
    }}

    [data-testid="stSidebar"] * {{
        color:white;
    }}

    .hero {{
        background:linear-gradient(118deg,{DARK} 0%,{BROWN} 58%,{MID} 100%);
        border-radius:23px;
        padding:29px 32px;
        color:white;
        margin-bottom:17px;
        box-shadow:0 10px 28px rgba(62,39,35,.16);
    }}

    .hero-grid {{
        display:grid;
        grid-template-columns:1.7fr .7fr;
        align-items:center;
        gap:18px;
    }}

    .hero h1 {{
        margin:4px 0 0;
        color:white;
        font:700 38px Georgia,serif;
        line-height:1.05;
    }}

    .hero p {{
        margin:9px 0 0;
        color:{CREAM};
        font-size:11px;
        letter-spacing:1.15px;
        line-height:1.55;
    }}

    .hero-status {{
        background:rgba(255,255,255,.08);
        border:1px solid rgba(255,255,255,.15);
        border-radius:15px;
        padding:14px 15px;
        text-align:center;
    }}

    .page-heading {{
        border-left:5px solid {GOLD};
        padding:3px 0 3px 13px;
        margin:4px 0 16px;
    }}

    .page-heading h2 {{
        margin:0;
        color:{DARK};
        font:700 24px Georgia,serif;
    }}

    .page-heading p {{
        margin:5px 0 0;
        color:{TAUPE};
        font-size:11px;
        line-height:1.5;
    }}

    .sub-heading {{
        color:{DARK};
        font:700 18px Georgia,serif;
        margin:17px 0 9px;
    }}

    .kpi {{
        height:116px;
        box-sizing:border-box;
        background:white;
        border:1px solid {BEIGE};
        border-top:4px solid {GOLD};
        border-radius:15px;
        padding:13px 9px;
        text-align:center;
        box-shadow:0 4px 12px rgba(62,39,35,.055);
        display:flex;
        flex-direction:column;
        justify-content:center;
    }}

    .kpi-label {{
        color:{TAUPE};
        font-size:9px;
        font-weight:800;
        letter-spacing:.9px;
    }}

    .kpi-value {{
        color:{DARK};
        font-size:22px;
        font-weight:800;
        line-height:1.12;
        margin:8px 0 5px;
        word-break:break-word;
    }}

    .kpi-note {{
        color:{MID};
        font-size:9px;
        line-height:1.25;
    }}

    .panel {{
        background:white;
        border:1px solid {BEIGE};
        border-radius:15px;
        padding:17px;
        box-shadow:0 4px 13px rgba(62,39,35,.05);
        margin-bottom:12px;
    }}

    .insight {{
        background:#FFFDFC;
        border:1px solid {BEIGE};
        border-left:5px solid {GOLD};
        border-radius:12px;
        padding:14px 16px;
        color:{BROWN};
        line-height:1.62;
        margin:9px 0 12px;
    }}

    .info {{
        background:{CREAM};
        border-left:5px solid {MID};
        border-radius:12px;
        padding:14px 17px;
        color:{BROWN};
        line-height:1.62;
        margin:9px 0 12px;
    }}

    .result {{
        background:linear-gradient(135deg,#FFFFFF,#FCF8F5);
        border:1px solid {BEIGE};
        border-left:6px solid {MID};
        border-radius:17px;
        padding:22px;
        text-align:center;
        box-shadow:0 6px 17px rgba(62,39,35,.07);
        margin:11px 0;
    }}

    .result-price {{
        color:{DARK};
        font:700 42px Georgia,serif;
        margin:7px 0;
    }}

    .pill {{
        display:inline-block;
        background:{CREAM};
        color:{BROWN};
        border:1px solid {BEIGE};
        border-radius:999px;
        padding:5px 9px;
        margin:3px;
        font-size:10px;
        font-weight:700;
    }}

    .score-wrap {{
        background:white;
        border:1px solid {BEIGE};
        border-radius:15px;
        padding:16px;
        text-align:center;
    }}

    .score-number {{
        font:700 33px Georgia,serif;
        color:{DARK};
    }}

    .score-label {{
        color:{TAUPE};
        font-size:10px;
        font-weight:800;
        letter-spacing:.8px;
    }}

    .metric-strip {{
        background:white;
        border:1px solid {BEIGE};
        border-radius:14px;
        padding:13px 15px;
        margin:8px 0 12px;
        box-shadow:0 3px 10px rgba(62,39,35,.045);
    }}

    .soft-card {{
        background:linear-gradient(135deg,#FFFFFF,#FCF8F5);
        border:1px solid {BEIGE};
        border-radius:14px;
        padding:15px;
        min-height:98px;
    }}

    .tiny-label {{
        font-size:9px;
        color:{TAUPE};
        font-weight:800;
        letter-spacing:.8px;
    }}

    .tiny-value {{
        font-size:18px;
        color:{DARK};
        font-weight:800;
        margin-top:5px;
    }}

    .stButton>button,
    .stDownloadButton>button {{
        background:linear-gradient(110deg,{BROWN},{MID});
        color:white;
        border:none;
        border-radius:9px;
        min-height:41px;
        font-weight:700;
        box-shadow:0 3px 8px rgba(62,39,35,.10);
    }}

    .stButton>button:hover,
    .stDownloadButton>button:hover {{
        background:{DARK};
        color:white;
        border:none;
    }}

    div[data-testid="stDataFrame"] {{
        border:1px solid {BEIGE};
        border-radius:13px;
        overflow:hidden;
        box-shadow:0 4px 12px rgba(62,39,35,.045);
    }}

    div[data-testid="stDataFrame"] [role="columnheader"] {{
        background:{DARK};
        color:white;
        font-weight:700;
    }}

    div[data-testid="stDataFrame"] [role="gridcell"] {{
        color:{DARK};
    }}

    .viz-note {{
        background:#FFFDFC;
        border:1px solid {BEIGE};
        border-radius:12px;
        padding:11px 14px;
        color:{MID};
        font-size:10px;
        line-height:1.55;
        margin:7px 0 11px;
    }}
    .section-note {{
        background:{CREAM};
        border:1px solid {BEIGE};
        border-left:5px solid {MID};
        border-radius:12px;
        padding:12px 14px;
        color:{BROWN};
        line-height:1.58;
        margin:8px 0 13px;
        font-size:10px;
    }}

    .section-note b {{
        color:{DARK};
    }}

    div[data-testid="stForm"] {{
        background:white;
        border:1px solid {BEIGE};
        border-radius:16px;
        padding:16px 16px 8px;
        box-shadow:0 4px 12px rgba(62,39,35,.045);
    }}

    div[data-testid="stExpander"] {{
        border:1px solid {BEIGE};
        border-radius:12px;
        background:#FFFDFC;
    }}

    div[data-testid="stMetric"] {{
        background:white;
        border:1px solid {BEIGE};
        border-radius:12px;
        padding:8px;
    }}

    @media (max-width: 900px) {{
        .hero-grid {{
            grid-template-columns:1fr;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────────────────────
# MODEL / DATA LOADING
# ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_package():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "property_price_model.joblib is missing beside app.py. "
            "Run the notebook through Point 20 before opening the portal."
        )

    package = joblib.load(MODEL_FILE)

    required = [
        "pipeline",
        "model_name",
        "representation",
        "input_columns",
        "input_metadata",
        "test_metrics"
    ]

    missing = [key for key in required if key not in package]

    if missing:
        raise KeyError(
            "Deployment package is incomplete. Missing keys: "
            + ", ".join(missing)
        )

    return package


@st.cache_data
def load_test_predictions():
    if not TEST_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(TEST_FILE)
    except Exception:
        return pd.DataFrame()


try:
    package = load_package()
except Exception as exc:
    st.error("The deployment package could not be loaded.")
    st.code(str(exc))
    st.stop()


PIPELINE = package["pipeline"]
MODEL_NAME = str(package.get("model_name", "Property Price Model"))
SPACE = str(package.get("representation", "Encoded Features"))
TARGET = package.get("target", "PropPrice")
ID_COL = package.get("id_col", "PropertyID")
CURRENCY = package.get("currency_symbol", "$")

INPUT_COLUMNS = list(package["input_columns"])
RAW_COLUMNS = list(package.get("raw_input_columns", INPUT_COLUMNS))
CORE_COLUMNS = list(package.get("core_input_columns", RAW_COLUMNS[:18]))

META = package.get("input_metadata", {})
NONE_COLS = package.get("none_cols", [])
ZERO_COLS = package.get("zero_cols", [])
FRONTAGE_MEDIANS = package.get("frontage_medians", {})
FRONTAGE_GLOBAL = package.get("frontage_global", 0)
ELECTRICAL_MODE = package.get("electrical_mode")
MODEL_CARD = package.get("model_card", {})
BEST_PARAMS = package.get("best_parameters", {}) or {}

TEST_PREDICTIONS = load_test_predictions()
RAW_TEST = package.get("test_metrics", {}) or {}


def finite_float(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except Exception:
        return None


TEST = {
    "r2": finite_float(RAW_TEST.get("r2", package.get("test_r2"))),
    "mae": finite_float(RAW_TEST.get("mae", package.get("mae"))),
    "rmse": finite_float(RAW_TEST.get("rmse", package.get("rmse"))),
    "mape": finite_float(RAW_TEST.get("mape", package.get("mape"))),
    "within_10": finite_float(RAW_TEST.get("within_10", package.get("within10"))),
    "within_20": finite_float(RAW_TEST.get("within_20", package.get("within20"))),
    "gap": finite_float(
        RAW_TEST.get(
            "generalisation_gap",
            package.get("generalisation_gap")
        )
    ),
    "bias": finite_float(RAW_TEST.get("bias")),
    "records": int(
        RAW_TEST.get(
            "records",
            package.get("test_records", 0)
        ) or 0
    )
}

CV_R2 = finite_float(package.get("cv_r2"))
CV_STD = finite_float(package.get("cv_std"))
VALID_R2 = finite_float(package.get("validation_r2"))
TRAINING_RECORDS = int(package.get("training_records", 0) or 0)

required_metrics = ["r2", "mae", "rmse", "mape", "within_20"]
invalid_metrics = [name for name in required_metrics if TEST.get(name) is None]

if invalid_metrics:
    st.error(
        "Independent-test metrics are incomplete: "
        + ", ".join(invalid_metrics)
        + ". Re-run Points 16–20."
    )
    st.stop()

# ─────────────────────────────────────────────────────────────
# URL STATE / DEMO MODE
# ─────────────────────────────────────────────────────────────

def get_query_value(name, default=None):
    try:
        value = st.query_params.get(name, default)
    except Exception:
        return default

    if isinstance(value, list):
        return value[0] if value else default

    return value if value is not None else default


def set_query_value(name, value):
    try:
        current = st.query_params.get(name)

        if isinstance(current, list):
            current = current[0] if current else None

        if str(current) != str(value):
            st.query_params[name] = value

    except Exception:
        pass


DEMO_MODE = str(
    get_query_value("demo", "0")
).strip().lower() in {"1", "true", "yes", "y"}

PAGE_OPTIONS = [
    "Executive Dashboard",
    "Property Valuation",
    "What-If Analysis",
    "Batch Scoring",
    "Model Information"
]

requested_page = str(
    get_query_value(
        "page",
        PAGE_OPTIONS[0]
    )
).strip()

if requested_page not in PAGE_OPTIONS:
    requested_page = PAGE_OPTIONS[0]


PAGE_INFO = {
    "Executive Dashboard": (
        "Validate final-model performance on unseen properties.",
        "R², MAE, RMSE, percentage-error reliability, residuals and transfer stability."
    ),
    "Property Valuation": (
        "Estimate one property's value from a guided property profile.",
        "Predicted value, practical MAE reference range, input quality and sensitivity."
    ),
    "What-If Analysis": (
        "Compare a reference property with controlled alternative inputs.",
        "Reference value, scenario value, estimated change and model sensitivity."
    ),
    "Batch Scoring": (
        "Score many properties from one CSV file.",
        "Portfolio predictions, filters, value tiers, charts and downloadable results."
    ),
    "Model Information": (
        "Review methodology, model evidence, inputs, limitations and governance.",
        "Performance stages, hyperparameters, data dictionary and appropriate-use guidance."
    )
}

METRIC_HELP = {
    "R²": "Variation in actual prices explained by the model. Higher is better.",
    "MAE": "Average absolute difference between actual and predicted price.",
    "RMSE": "Error measure that gives more weight to large prediction misses.",
    "MAPE": "Average absolute prediction error expressed as a percentage.",
    "Within ±10%": "Share of predictions within 10% of actual price.",
    "Within ±20%": "Share of predictions within 20% of actual price.",
    "Residual": "Actual price minus predicted price. Positive = underprediction.",
    "Generalisation Gap": "Difference between development and independent-test R²; smaller is usually better."
}


def page_intro(page):
    purpose, output = PAGE_INFO[page]

    st.markdown(
        f"""
        <div class="section-note">
            <b>Purpose</b> — {purpose}<br>
            <b>What you get</b> — {output}
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_note(*terms):
    text = " • ".join(
        f"<b>{term}</b>: {METRIC_HELP[term]}"
        for term in terms
        if term in METRIC_HELP
    )

    if text:
        st.markdown(
            f'<div class="viz-note">{text}</div>',
            unsafe_allow_html=True
        )


def explain(title, text):
    st.markdown(
        f"""
        <div class="viz-note">
            <b>{title}</b><br>{text}
        </div>
        """,
        unsafe_allow_html=True
    )



def page_heading(title, subtitle):
    st.markdown(
        f"""
        <div class="page-heading">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def sub_heading(title):
    st.markdown(
        f'<div class="sub-heading">{title}</div>',
        unsafe_allow_html=True
    )


def kpi(label, value, note):
    st.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def insight_box(title, text):
    st.markdown(
        f"""
        <div class="insight">
            <b>{title}</b><br>
            {text}
        </div>
        """,
        unsafe_allow_html=True
    )










FIELD_LABELS = {
    "Neighborhood": "Neighborhood",
    "OverallQual": "Overall Quality",
    "OverallCond": "Overall Condition",
    "YearBuilt": "Year Built",
    "YearRemodAdd": "Year Remodeled",
    "SaleYr": "Sale Year",
    "PropertySize": "Lot Area (sq ft)",
    "PropertyFrontage": "Street Frontage (ft)",
    "1stFlrSF": "First Floor Area (sq ft)",
    "2ndFlrSF": "Second Floor Area (sq ft)",
    "BsmntSqFtage": "Basement Area (sq ft)",
    "Bath1": "Full Bathrooms",
    "Bath2": "Half Bathrooms",
    "BsmtFullBath": "Basement Full Baths",
    "BsmtHalfBath": "Basement Half Baths",
    "BedroomUpLev": "Bedrooms Above Ground",
    "KitchenUpLev": "Kitchens Above Ground",
    "CntRmsUpLev": "Total Rooms Above Ground",
    "BasementCars": "Garage Capacity (cars)",
    "BasementSqFootage": "Garage Area (sq ft)",
    "CntFireplaces": "Fireplaces",
    "PoolArea": "Pool Area (sq ft)",
    "WoodDeckSF": "Wood Deck Area (sq ft)",
    "OpenPorchSF": "Open Porch Area (sq ft)",
    "EnclosedPorch": "Enclosed Porch Area (sq ft)",
    "ScreenPorch": "Screen Porch Area (sq ft)"
}

FIELD_HELP = {
    "BasementSqFootage": "Garage floor area in square feet.",
    "CntRmsUpLev": "Total rooms above basement level.",
    "KitchenUpLev": "Number of kitchens above basement level.",
    "Neighborhood": "Choose the neighborhood/location category.",
    "OverallQual": "Overall material and finish quality. Higher values indicate better quality.",
    "OverallCond": "Overall condition of the property at the time of sale.",
    "YearBuilt": "Original construction year.",
    "YearRemodAdd": "Most recent remodel or major renovation year.",
    "SaleYr": "Year of sale or valuation.",
    "PropertySize": "Total lot size.",
    "PropertyFrontage": "Linear feet of street connected to the property.",
    "1stFlrSF": "Finished first-floor living area.",
    "2ndFlrSF": "Finished second-floor living area.",
    "BsmntSqFtage": "Total basement area.",
    "Bath1": "Number of full bathrooms above ground.",
    "Bath2": "Number of half bathrooms above ground.",
    "BedroomUpLev": "Bedrooms above basement level.",
    "BasementCars": "Number of cars the garage can accommodate.",
    "CntFireplaces": "Number of fireplaces.",
    "PoolArea": "Swimming-pool area."
}


def clean_label(name):
    if name in FIELD_LABELS:
        return FIELD_LABELS[name]

    text = str(name).replace("_", " ")
    output = []

    for i, ch in enumerate(text):
        if (
            i
            and ch.isupper()
            and text[i - 1].islower()
        ):
            output.append(" ")

        output.append(ch)

    return "".join(output)


def field_help(name):
    specific = FIELD_HELP.get(
        name
    )

    meta = META.get(
        name,
        {}
    )

    if meta.get("type") == "categorical":
        options = list(
            meta.get(
                "options",
                []
            )
        )

        option_note = (
            f" {len(options)} trained categories are available."
            if options
            else ""
        )

        base = (
            specific
            or "Choose the category that best describes this property characteristic."
        )

        return (
            base
            + option_note
            + " The selected category is passed to the same preprocessing pipeline used during model training."
        )

    q01 = finite_float(
        meta.get("q01")
    )

    q99 = finite_float(
        meta.get("q99")
    )

    range_note = ""

    if (
        q01 is not None
        and q99 is not None
        and q99 > q01
    ):
        range_note = (
            f" Central training range: approximately "
            f"{q01:,.2f} to {q99:,.2f}."
        )

    base = (
        specific
        or "Enter the numerical property characteristic used by the trained model."
    )

    return (
        base
        + range_note
        + " Values far outside the training range may be less reliable."
    )

def default_row():
    return {
        column: META.get(column, {}).get("default", np.nan)
        for column in RAW_COLUMNS
    }


def generate_demo_portfolio(n=30):
    rng = np.random.default_rng(42)
    rows = []

    numeric_cols = [
        c for c in RAW_COLUMNS
        if META.get(c, {}).get("type") == "numeric"
    ]

    categorical_cols = [
        c for c in RAW_COLUMNS
        if META.get(c, {}).get("type") == "categorical"
    ]

    for i in range(n):
        row = default_row()

        for col in numeric_cols:
            meta = META.get(col, {})
            default = finite_float(meta.get("default", 0))
            q01 = finite_float(meta.get("q01"))
            q99 = finite_float(meta.get("q99"))

            if default is None:
                default = 0.0

            if q01 is not None and q99 is not None and q99 > q01:
                value = float(rng.uniform(q01, q99))
            else:
                scale = max(abs(default) * 0.15, 1)
                value = float(default + rng.normal(0, scale))

            if meta.get("integer"):
                value = int(round(value))

            row[col] = value

        for col in categorical_cols:
            meta = META.get(col, {})
            options = list(meta.get("options", []))
            default = meta.get("default", "None")

            if options:
                row[col] = rng.choice(options)
            else:
                row[col] = default

        row[ID_COL] = i + 1
        rows.append(row)

    data = pd.DataFrame(rows)

    if ID_COL not in data.columns:
        data.insert(0, ID_COL, range(1, len(data) + 1))

    return data


def prepare_frame(data):
    z = data.copy()

    for column in RAW_COLUMNS:
        if column not in z.columns:
            z[column] = META.get(column, {}).get("default", np.nan)

    for column in RAW_COLUMNS:
        meta = META.get(column, {})

        if meta.get("type") == "numeric":
            z[column] = pd.to_numeric(z[column], errors="coerce")
            z[column] = z[column].fillna(meta.get("default", 0))
        else:
            z[column] = z[column].fillna(meta.get("default", "None"))

    for column in NONE_COLS:
        if column in z.columns:
            z[column] = z[column].fillna("None")

    for column in ZERO_COLS:
        if column in z.columns:
            z[column] = pd.to_numeric(z[column], errors="coerce").fillna(0)

    if "PropertyFrontage" in z.columns:
        z["PropertyFrontage"] = pd.to_numeric(
            z["PropertyFrontage"],
            errors="coerce"
        )

        if "Neighborhood" in z.columns:
            z["PropertyFrontage"] = (
                z["PropertyFrontage"]
                .fillna(
                    z["Neighborhood"].map(FRONTAGE_MEDIANS)
                )
            )

        z["PropertyFrontage"] = z["PropertyFrontage"].fillna(
            FRONTAGE_GLOBAL
        )

    if "Electrical" in z.columns and ELECTRICAL_MODE is not None:
        z["Electrical"] = z["Electrical"].fillna(ELECTRICAL_MODE)

    numeric_required = [
        "SaleYr", "YearBuilt", "YearRemodAdd",
        "BsmntSqFtage", "1stFlrSF", "2ndFlrSF",
        "Bath1", "Bath2", "BsmtFullBath", "BsmtHalfBath",
        "WoodDeckSF", "OpenPorchSF", "EnclosedPorch",
        "3SsnPorch", "ScreenPorch",
        "BasementCars", "CntFireplaces", "PoolArea"
    ]

    for column in numeric_required:
        if column not in z.columns:
            z[column] = 0
        z[column] = pd.to_numeric(
            z[column], errors="coerce"
        ).fillna(0)

    z["PropertyAge"] = z["SaleYr"] - z["YearBuilt"]
    z["RemodelAge"] = z["SaleYr"] - z["YearRemodAdd"]

    z["TotalSF"] = (
        z["BsmntSqFtage"]
        + z["1stFlrSF"]
        + z["2ndFlrSF"]
    )

    z["TotalBathrooms"] = (
        z["Bath1"]
        + .5 * z["Bath2"]
        + z["BsmtFullBath"]
        + .5 * z["BsmtHalfBath"]
    )

    z["TotalPorchSF"] = (
        z["WoodDeckSF"]
        + z["OpenPorchSF"]
        + z["EnclosedPorch"]
        + z["3SsnPorch"]
        + z["ScreenPorch"]
    )

    z["HasGarage"] = (z["BasementCars"] > 0).astype(int)
    z["HasBasement"] = (z["BsmntSqFtage"] > 0).astype(int)
    z["HasFireplace"] = (z["CntFireplaces"] > 0).astype(int)
    z["HasPool"] = (z["PoolArea"] > 0).astype(int)

    return z.reindex(columns=INPUT_COLUMNS)


def predict(data):
    prepared = prepare_frame(data)
    predictions = PIPELINE.predict(prepared)

    return np.maximum(
        np.asarray(predictions, dtype=float),
        0
    )


def quality_checks(values):
    issues = []
    unusual = []

    sale_year = finite_float(values.get("SaleYr"))
    built_year = finite_float(values.get("YearBuilt"))
    remodel_year = finite_float(values.get("YearRemodAdd"))

    if sale_year is not None and built_year is not None and sale_year < built_year:
        issues.append("Sale year cannot be earlier than year built.")

    if remodel_year is not None and built_year is not None and remodel_year < built_year:
        issues.append("Remodel year cannot be earlier than year built.")

    if sale_year is not None and remodel_year is not None and remodel_year > sale_year:
        issues.append("Remodel year cannot be later than sale year.")

    for column, value in values.items():
        meta = META.get(column, {})

        if meta.get("type") != "numeric":
            continue

        number = finite_float(value)
        lo = finite_float(meta.get("q01"))
        hi = finite_float(meta.get("q99"))

        if (
            number is not None
            and lo is not None
            and hi is not None
            and (number < lo or number > hi)
        ):
            unusual.append(clean_label(column))

    return issues, unusual


def input_quality_score(values):
    numeric_checked = 0
    within_range = 0

    for column, value in values.items():
        meta = META.get(column, {})

        if meta.get("type") != "numeric":
            continue

        number = finite_float(value)
        lo = finite_float(meta.get("q01"))
        hi = finite_float(meta.get("q99"))

        if number is None or lo is None or hi is None:
            continue

        numeric_checked += 1

        if lo <= number <= hi:
            within_range += 1

    if numeric_checked == 0:
        return 100.0

    return within_range / numeric_checked * 100


def input_widget(feature, prefix):
    meta = META.get(feature, {})
    label = clean_label(feature)
    help_text = field_help(feature)
    key = f"{prefix}_{feature}"

    if meta.get("type") == "categorical":
        options = list(
            meta.get(
                "options",
                [meta.get("default", "None")]
            )
        )

        if not options:
            options = ["None"]

        default = meta.get(
            "default",
            options[0]
        )

        if default not in options:
            options = [default] + options

        return st.selectbox(
            label,
            options,
            index=options.index(default),
            key=key,
            help=help_text
        )

    default = finite_float(
        meta.get(
            "default",
            0
        )
    )

    default = (
        0.0
        if default is None
        else default
    )

    q01 = finite_float(
        meta.get("q01")
    )

    q99 = finite_float(
        meta.get("q99")
    )

    lower = None
    upper = None

    if (
        q01 is not None
        and q99 is not None
        and q99 > q01
    ):
        spread = q99 - q01

        lower = q01 - .15 * spread
        upper = q99 + .15 * spread

        default = min(
            max(
                default,
                lower
            ),
            upper
        )

    if meta.get("integer"):
        kwargs = {
            "label": label,
            "value": int(round(default)),
            "step": 1,
            "key": key,
            "help": help_text
        }

        if lower is not None:
            kwargs["min_value"] = int(
                math.floor(lower)
            )

        if upper is not None:
            kwargs["max_value"] = int(
                math.ceil(upper)
            )

        return st.number_input(
            **kwargs
        )

    kwargs = {
        "label": label,
        "value": float(default),
        "format": "%.2f",
        "key": key,
        "help": help_text
    }

    if lower is not None:
        kwargs["min_value"] = float(lower)

    if upper is not None:
        kwargs["max_value"] = float(upper)

    return st.number_input(
        **kwargs
    )


def streamlit_table(
    data,
    use_container_width=True,
    hide_index=True,
    height=None,
    **kwargs
):
    """
    Uniform Streamlit table renderer.
    Height is included only when it is valid.
    """
    if isinstance(
        data,
        pd.Series
    ):
        frame = data.to_frame()

    elif isinstance(
        data,
        pd.DataFrame
    ):
        frame = data.copy()

    else:
        frame = getattr(
            data,
            "data",
            None
        )

        if not isinstance(
            frame,
            pd.DataFrame
        ):
            call_kwargs = dict(
                use_container_width=(
                    use_container_width
                ),
                hide_index=(
                    hide_index
                ),
                **kwargs
            )

            if height is not None:
                call_kwargs[
                    "height"
                ] = height

            return st.dataframe(
                data,
                **call_kwargs
            )

    styler = (
        frame.style
        .format(
            precision=2,
            thousands=",",
            na_rep="—"
        )
        .set_properties(**{
            "background-color": LIGHT,
            "color": DARK,
            "border-color": BEIGE
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    (
                        "background-color",
                        DARK
                    ),
                    ("color", "white"),
                    (
                        "font-weight",
                        "700"
                    )
                ]
            },
            {
                "selector":
                "tbody tr:nth-child(even) td",
                "props": [
                    (
                        "background-color",
                        CREAM
                    )
                ]
            }
        ])
    )

    call_kwargs = dict(
        use_container_width=(
            use_container_width
        ),
        hide_index=(
            hide_index
        ),
        **kwargs
    )

    if height is not None:
        call_kwargs[
            "height"
        ] = height

    return st.dataframe(
        styler,
        **call_kwargs
    )


def show_chart(
    fig,
    use_container_width=True,
    key=None,
    **kwargs
):
    """
    Render interactive charts with a clean toolbar and high-resolution PNG export.
    """
    config = {
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": False,
        "modeBarButtonsToRemove": [
            "lasso2d",
            "select2d"
        ],
        "toImageButtonOptions": {
            "format": "png",
            "filename": "property_price_visual",
            "scale": 2
        }
    }

    return st.plotly_chart(
        fig,
        use_container_width=use_container_width,
        key=key,
        config=config,
        **kwargs
    )


def apply_chart_style(fig, height=390):
    fig.update_layout(
        paper_bgcolor=WHITE,
        plot_bgcolor="#FFFDFC",
        font=dict(
            color=DARK,
            family="Arial"
        ),
        height=height,
        margin=dict(l=42, r=24, t=62, b=42),
        title=dict(
            font=dict(
                size=17,
                color=DARK,
                family="Georgia"
            ),
            x=.02,
            xanchor="left"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0)"
        ),
        legend_title_text="",
        colorway=CHART_COLORS,
        hoverlabel=dict(
            bgcolor=WHITE,
            bordercolor=BEIGE,
            font=dict(color=DARK)
        ),
        hovermode="closest"
    )

    fig.update_xaxes(
        gridcolor="#EFE7E2",
        linecolor=BEIGE,
        zerolinecolor=BEIGE,
        tickfont=dict(color=MID),
        title_font=dict(color=BROWN)
    )

    fig.update_yaxes(
        gridcolor="#EFE7E2",
        linecolor=BEIGE,
        zerolinecolor=BEIGE,
        tickfont=dict(color=MID),
        title_font=dict(color=BROWN)
    )

    return fig


def reliability_status():
    if (
        TEST["r2"] >= .85
        and TEST["within_20"] >= 80
        and (TEST["gap"] is None or TEST["gap"] <= .15)
    ):
        return "Production Ready"

    return "Review Recommended"


# ─────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────

status = reliability_status()

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-grid">
            <div>
                <div style="font-size:10px;letter-spacing:1.5px;color:#D7CCC8;font-weight:800;">
                    PRODUCTION MACHINE-LEARNING VALUATION PORTAL
                </div>
                <h1>🏠 Property Price Intelligence</h1>
                <p>
                    A single decision-support portal for model performance, one-property valuation,
                    scenario testing, portfolio scoring, and model governance.
                    Every page explains what the metrics, inputs, controls, and outputs mean.
                </p>
            </div>
            <div class="hero-status">
                <div style="font-size:9px;color:#D7CCC8;letter-spacing:1px;font-weight:800;">
                    DEPLOYMENT STATUS
                </div>
                <div style="font-size:20px;font-weight:800;margin:7px 0 3px;">
                    {status}
                </div>
                <div style="font-size:10px;color:#F3E8E1;">
                    Test R² {fmt(TEST["r2"])} • ±20% {fmt(TEST["within_20"],1,"%")}
                </div>
                <div style="font-size:9px;color:#D7CCC8;margin-top:6px;line-height:1.4;">
                    Model estimate • not a formal appraisal
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Property Price Intelligence")

    page = st.radio(
        "Navigation",
        PAGE_OPTIONS,
        index=PAGE_OPTIONS.index(requested_page),
        label_visibility="collapsed"
    )

    set_query_value("page", page)

    if DEMO_MODE:
        set_query_value("demo", "1")

    purpose, _ = PAGE_INFO[page]

    st.caption(purpose)

    with st.expander("Portal guide"):
        st.markdown(
            """
            **Executive Dashboard** — model accuracy and error behaviour  
            **Property Valuation** — one-property estimate  
            **What-If Analysis** — controlled scenario comparison  
            **Batch Scoring** — portfolio prediction and export  
            **Model Information** — methodology, limitations and inputs
            """
        )

    with st.expander("Metric definitions"):
        for term, definition in METRIC_HELP.items():
            st.markdown(
                f"**{term}**  \n{definition}"
            )

    st.divider()

    st.markdown("### Current Model")
    st.write(f"**{MODEL_NAME}**")
    st.caption(f"Representation: {SPACE}")

    st.markdown("### Independent Test")
    st.write(f"R²: **{fmt(TEST['r2'])}**")
    st.write(
        f"MAE: **{fmt(TEST['mae'],0,comma=True,currency=True)}**"
    )
    st.write(
        f"Within ±20%: **{fmt(TEST['within_20'],1,'%')}**"
    )

    st.caption(
        "Decision-support estimate only; not a certified appraisal."
    )

# ─────────────────────────────────────────────────────────────
# 1 — EXECUTIVE DASHBOARD
# ─────────────────────────────────────────────────────────────

if page == "Executive Dashboard":

    page_heading(
        "Executive Dashboard",
        "Explore independent-test performance, prediction reliability, and model transfer interactively."
    )

    page_intro("Executive Dashboard")
    metric_note("R²", "MAE", "RMSE", "Within ±20%")


    top = st.columns(4)

    with top[0]:
        kpi(
            "TEST R²",
            fmt(TEST["r2"]),
            "Independent predictive strength"
        )

    with top[1]:
        kpi(
            "TEST MAE",
            fmt(TEST["mae"], 0, comma=True, currency=True),
            "Typical absolute error"
        )

    with top[2]:
        kpi(
            "TEST RMSE",
            fmt(TEST["rmse"], 0, comma=True, currency=True),
            "Large-error sensitivity"
        )

    with top[3]:
        kpi(
            "WITHIN ±20%",
            fmt(TEST["within_20"], 1, "%"),
            "Practical valuation reliability"
        )

    sub_heading("Interactive Test Diagnostics")

    explain(
        "How to read these diagnostics",
        "Actual vs Predicted: closer to the diagonal is better. "
        "APE = percentage error. Residual > 0 means underprediction; residual < 0 means overprediction."
    )


    if not TEST_PREDICTIONS.empty and {
        "ActualPropPrice",
        "PredictedPropPrice"
    }.issubset(TEST_PREDICTIONS.columns):

        test_df = TEST_PREDICTIONS.copy()

        if "APE %" not in test_df.columns:
            test_df["APE %"] = (
                np.abs(
                    test_df["ActualPropPrice"]
                    - test_df["PredictedPropPrice"]
                )
                / np.maximum(
                    np.abs(test_df["ActualPropPrice"]),
                    1
                )
                * 100
            )

        control_1, control_2, control_3 = st.columns([1, 1, 1])

        with control_1:
            threshold = st.slider(
                "Error threshold (%)",
                min_value=5,
                max_value=50,
                value=20,
                step=5,
                help=(
                    "Classifies each test prediction as inside or outside the selected "
                    "absolute-percentage-error threshold."
                )
            )

        with control_2:
            price_view = st.selectbox(
                "Price segment",
                [
                    "All Properties",
                    "Lower 50%",
                    "Upper 50%",
                    "Top 25%"
                ],
                help=(
                    "Filters the independent-test properties by actual price so you can "
                    "see whether performance changes across lower- and higher-value homes."
                )
            )

        with control_3:
            point_size = st.slider(
                "Point size",
                min_value=5,
                max_value=14,
                value=8,
                step=1,
                help="Changes only the visual marker size; it does not change any model result."
            )

        if price_view != "All Properties":
            median_price = test_df["ActualPropPrice"].median()
            q75_price = test_df["ActualPropPrice"].quantile(.75)

            if price_view == "Lower 50%":
                test_df = test_df[
                    test_df["ActualPropPrice"] <= median_price
                ].copy()

            elif price_view == "Upper 50%":
                test_df = test_df[
                    test_df["ActualPropPrice"] > median_price
                ].copy()

            elif price_view == "Top 25%":
                test_df = test_df[
                    test_df["ActualPropPrice"] >= q75_price
                ].copy()

        test_df["Error Status"] = np.where(
            test_df["APE %"] > threshold,
            f">{threshold}% error",
            f"≤{threshold}% error"
        )

        c1, c2 = st.columns(2)

        with c1:
            fig = px.scatter(
                test_df,
                x="ActualPropPrice",
                y="PredictedPropPrice",
                color="Error Status",
                hover_data=[
                    column
                    for column in [
                        ID_COL,
                        "APE %",
                        "AbsoluteError"
                    ]
                    if column in test_df.columns
                ],
                title="Actual vs Predicted — Interactive Error View"
            )

            lo = min(
                test_df["ActualPropPrice"].min(),
                test_df["PredictedPropPrice"].min()
            )

            hi = max(
                test_df["ActualPropPrice"].max(),
                test_df["PredictedPropPrice"].max()
            )

            fig.update_traces(
                marker=dict(size=point_size, opacity=.72),
                selector=dict(mode="markers")
            )

            fig.add_trace(
                go.Scatter(
                    x=[lo, hi],
                    y=[lo, hi],
                    mode="lines",
                    name="Ideal prediction",
                    line=dict(
                        color=TAUPE,
                        dash="dash"
                    )
                )
            )

            show_chart(
                apply_chart_style(fig),
                use_container_width=True
            )

        with c2:
            fig = px.histogram(
                test_df,
                x="APE %",
                nbins=24,
                color="Error Status",
                title="Percentage Error Distribution"
            )

            fig.add_vline(
                x=threshold,
                line_dash="dash",
                line_color=MID,
                annotation_text=f"{threshold}% threshold"
            )

            show_chart(
                apply_chart_style(fig),
                use_container_width=True
            )

        sub_heading("Residual & Price-Band Diagnostics")

        test_df["Residual"] = (
            test_df["ActualPropPrice"]
            - test_df["PredictedPropPrice"]
        )

        try:
            test_df["Price Band"] = pd.qcut(
                test_df["ActualPropPrice"],
                q=4,
                labels=[
                    "Lower",
                    "Lower-Mid",
                    "Upper-Mid",
                    "Upper"
                ],
                duplicates="drop"
            )
        except Exception:
            test_df["Price Band"] = "All Properties"

        diag_left, diag_right = st.columns(2)

        with diag_left:
            fig = px.scatter(
                test_df,
                x="PredictedPropPrice",
                y="Residual",
                color="Error Status",
                title="Residuals vs Predicted Price",
                hover_data=[
                    column
                    for column in [ID_COL, "APE %"]
                    if column in test_df.columns
                ]
            )

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color=BROWN
            )

            show_chart(
                apply_chart_style(fig),
                use_container_width=True
            )

        with diag_right:
            band_summary = (
                test_df
                .groupby("Price Band", observed=False)
                .agg(
                    Median_APE=("APE %", "median"),
                    Mean_APE=("APE %", "mean"),
                    Properties=("APE %", "size")
                )
                .reset_index()
            )

            fig = px.bar(
                band_summary,
                x="Price Band",
                y=["Median_APE", "Mean_APE"],
                barmode="group",
                title="Error by Property Price Band",
                labels={"value": "Percentage Error", "variable": "Metric"}
            )

            show_chart(
                apply_chart_style(fig),
                use_container_width=True
            )

        diagnostic_cols = st.columns(3)

        within_dynamic = (
            (test_df["APE %"] <= threshold)
            .mean()
            * 100
        )

        with diagnostic_cols[0]:
            kpi(
                f"WITHIN ±{threshold}%",
                f"{within_dynamic:.1f}%",
                "Selected reliability threshold"
            )

        with diagnostic_cols[1]:
            kpi(
                "MEDIAN APE",
                f"{test_df['APE %'].median():.1f}%",
                "Typical percentage error"
            )

        with diagnostic_cols[2]:
            p90 = test_df["APE %"].quantile(.90)

            kpi(
                "90TH PCT APE",
                f"{p90:.1f}%",
                "Upper-tail percentage error"
            )

        sub_heading("Reliability Curve")

        reliability_rows = []

        for tolerance in range(5, 55, 5):
            reliability_rows.append({
                "Tolerance": tolerance,
                "Properties Within Tolerance": (
                    (test_df["APE %"] <= tolerance)
                    .mean()
                    * 100
                )
            })

        reliability_df = pd.DataFrame(
            reliability_rows
        )

        fig = px.line(
            reliability_df,
            x="Tolerance",
            y="Properties Within Tolerance",
            markers=True,
            title="Prediction Reliability Across Error Tolerances",
            labels={
                "Tolerance": "Error tolerance (%)",
                "Properties Within Tolerance": "Properties within tolerance (%)"
            }
        )

        fig.update_traces(
            line_color=BROWN,
            marker_color=GOLD,
            marker_size=9,
            line_width=3
        )

        fig.add_vline(
            x=20,
            line_dash="dot",
            line_color=TAUPE,
            annotation_text="±20%"
        )

        show_chart(
            apply_chart_style(fig, height=350),
            use_container_width=True
        )

        sub_heading("Model Readiness Gauges")

        gauge_left, gauge_right = st.columns(2)

        with gauge_left:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=float(TEST["r2"]) * 100,
                    number={"suffix": "%"},
                    title={"text": "Independent Test R²"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": BROWN},
                        "bgcolor": CREAM,
                        "bordercolor": BEIGE,
                        "steps": [
                            {"range": [0, 70], "color": "#F3E8E1"},
                            {"range": [70, 85], "color": "#D7CCC8"},
                            {"range": [85, 100], "color": "#C7A17A"}
                        ]
                    }
                )
            )

            fig.update_layout(
                paper_bgcolor=WHITE,
                height=300,
                margin=dict(l=25, r=25, t=55, b=20),
                font=dict(color=DARK)
            )

            show_chart(
                fig,
                use_container_width=True
            )

        with gauge_right:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=float(TEST["within_20"]),
                    number={"suffix": "%"},
                    title={"text": "Predictions Within ±20%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": MID},
                        "bgcolor": CREAM,
                        "bordercolor": BEIGE,
                        "steps": [
                            {"range": [0, 60], "color": "#F3E8E1"},
                            {"range": [60, 80], "color": "#D7CCC8"},
                            {"range": [80, 100], "color": "#C7A17A"}
                        ]
                    }
                )
            )

            fig.update_layout(
                paper_bgcolor=WHITE,
                height=300,
                margin=dict(l=25, r=25, t=55, b=20),
                font=dict(color=DARK)
            )

            show_chart(
                fig,
                use_container_width=True
            )

    else:
        st.info(
            "Independent-test prediction details are unavailable. "
            "Run the deployment export cell again."
        )

    sub_heading("Model Reliability Interpretation")

    insight_box(
        "How to read these results",
        (
            f"The model explains <b>{fmt(TEST['r2'])}</b> of the independent-test "
            f"price variation. Its typical absolute error is approximately "
            f"<b>{fmt(TEST['mae'],0,comma=True,currency=True)}</b>, while "
            f"<b>{fmt(TEST['within_20'],1,'%')}</b> of predictions fall within ±20% "
            "of the observed property value. Use the threshold slider above to inspect "
            "how reliability changes under stricter or looser error tolerances."
        )
    )

    summary = pd.DataFrame({
        "Evidence": [
            "Cross-Validation Mean R²",
            "Cross-Validation Std",
            "Validation R²",
            "Independent Test R²",
            "Generalisation Gap",
            "Test Records",
            "Production Training Records"
        ],
        "Value": [
            fmt(CV_R2),
            fmt(CV_STD),
            fmt(VALID_R2),
            fmt(TEST["r2"]),
            fmt(TEST["gap"]),
            f"{TEST['records']:,}",
            f"{TRAINING_RECORDS:,}"
        ],
        "Why It Matters": [
            "Average development stability",
            "Variation across CV folds",
            "Model-selection performance",
            "Unseen-data performance",
            "Development-to-test transfer",
            "Size of untouched evaluation evidence",
            "Records used for production refit"
        ]
    })

    streamlit_table(
        summary,
        use_container_width=True,
        hide_index=True
    )

# ─────────────────────────────────────────────────────────────
# 2 — PROPERTY VALUATION
# ─────────────────────────────────────────────────────────────

elif page == "Property Valuation":

    page_heading(
        "Property Valuation",
        "Build a realistic property profile with guided inputs, then inspect the estimate, reference range, input quality and model sensitivity."
    )

    page_intro("Property Valuation")
    explain(
        "Key definitions",
        "Essential Inputs = focused property fields; Complete Profile = all raw fields; "
        "Reference Band = prediction ± test MAE; Input Quality = share of checked inputs within the central training range."
    )


    input_mode = st.radio(
        "Property input mode",
        [
            "Essential Inputs",
            "Complete Property Profile"
        ],
        horizontal=True,
        help=(
            "Essential Inputs keeps the form focused on the most useful property characteristics. "
            "Complete Property Profile exposes every raw deployment field."
        )
    )

    values = default_row()

    st.markdown(
        """
        <div class="viz-note">
        <b>Input guide:</b> Every field includes a tooltip explaining what it represents.
        Start with <b>Essential Inputs</b> for a quick valuation. Fields you do not change retain
        the training-reference default stored in the deployment package. Use
        <b>Complete Property Profile</b> when detailed property information is available.
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("property_form"):

        if input_mode == "Essential Inputs":
            essential_groups = {
                "Location & Classification": [
                    "Neighborhood",
                    "PropertyClass",
                    "PropertyZone"
                ],
                "Quality & Condition": [
                    "OverallQual",
                    "OverallCond",
                    "ExterQual",
                    "KitchenQual"
                ],
                "Size & Living Space": [
                    "PropertySize",
                    "PropertyFrontage",
                    "1stFlrSF",
                    "2ndFlrSF",
                    "GrLivArea",
                    "BsmntSqFtage"
                ],
                "Age & Renovation": [
                    "YearBuilt",
                    "YearRemodAdd",
                    "SaleYr"
                ],
                "Rooms & Bathrooms": [
                    "Bath1",
                    "Bath2",
                    "BsmtFullBath",
                    "BedroomUpLev",
                    "CntRmsUpLev"
                ],
                "Garage & Amenities": [
                    "BasementCars",
                    "BasementSqFootage",
                    "CntFireplaces",
                    "PoolArea"
                ]
            }

            for section_name, requested_fields in essential_groups.items():
                fields = [
                    feature
                    for feature in requested_fields
                    if feature in RAW_COLUMNS
                ]

                if not fields:
                    continue

                st.markdown(
                    f"#### {section_name}"
                )

                column_count = min(
                    3,
                    len(fields)
                )

                cols = st.columns(
                    column_count
                )

                for i, feature in enumerate(fields):
                    with cols[i % column_count]:
                        values[feature] = input_widget(
                            feature,
                            "essential"
                        )

                st.markdown(
                    "<div style='height:4px'></div>",
                    unsafe_allow_html=True
                )

        else:
            grouped_features = {}

            for feature in RAW_COLUMNS:
                group = META.get(
                    feature,
                    {}
                ).get(
                    "group",
                    "Other"
                )

                grouped_features.setdefault(
                    group,
                    []
                ).append(feature)

            preferred_order = [
                "Location & Classification",
                "Construction & Exterior",
                "Basement",
                "Interior & Utilities",
                "Rooms & Bathrooms",
                "Garage",
                "Amenities & Outdoor",
                "Sale",
                "Other"
            ]

            ordered_groups = sorted(
                grouped_features,
                key=lambda group: (
                    preferred_order.index(group)
                    if group in preferred_order
                    else len(preferred_order),
                    group
                )
            )

            st.caption(
                f"Complete profile: {len(RAW_COLUMNS)} raw model inputs. "
                "Open only the sections you need."
            )

            for group in ordered_groups:
                group_fields = grouped_features[
                    group
                ]

                with st.expander(
                    f"{group} · {len(group_fields)} fields",
                    expanded=(
                        group in {
                            "Location & Classification",
                            "Construction & Exterior",
                            "Rooms & Bathrooms"
                        }
                    )
                ):
                    cols = st.columns(3)

                    for i, feature in enumerate(group_fields):
                        with cols[i % 3]:
                            values[feature] = input_widget(
                                feature,
                                "complete"
                            )

        st.markdown(
            "<div style='height:8px'></div>",
            unsafe_allow_html=True
        )

        submitted = st.form_submit_button(
            "Calculate Property Valuation",
            use_container_width=True
        )

    run_estimate = submitted or DEMO_MODE

    if run_estimate:
        if DEMO_MODE and not submitted:
            st.info(
                "Demo mode is active. This page is automatically rendering a sample valuation output for screenshot generation."
            )

        issues, unusual = quality_checks(values)

        if issues:
            for issue in issues:
                st.error(issue)

        else:
            estimate = float(
                predict(
                    pd.DataFrame([values])
                )[0]
            )

            mae_value = float(TEST["mae"])
            lower = max(0, estimate - mae_value)
            upper = estimate + mae_value
            quality_score = input_quality_score(values)

            sub_heading("Prediction Result")

            explain(
                "What the valuation means",
                "Prediction = estimated sale value. Test MAE = average absolute error on unseen properties. "
                "Reference Low/High = prediction ± MAE; it is practical context, not a confidence interval."
            )


            st.markdown(
                f"""
                <div class="result">
                    <div style="font-size:10px;letter-spacing:1px;color:{TAUPE};font-weight:800;">
                        ESTIMATED PROPERTY VALUE
                    </div>
                    <div class="result-price">
                        {CURRENCY}{estimate:,.0f}
                    </div>
                    <div style="color:{TAUPE};font-size:11px;">
                        Production-model estimate
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            result_cols = st.columns(4)

            with result_cols[0]:
                kpi(
                    "PREDICTION",
                    f"{CURRENCY}{estimate:,.0f}",
                    "Estimated property value"
                )

            with result_cols[1]:
                kpi(
                    "TEST MAE",
                    f"{CURRENCY}{mae_value:,.0f}",
                    "Typical independent-test error"
                )

            with result_cols[2]:
                kpi(
                    "REFERENCE LOW",
                    f"{CURRENCY}{lower:,.0f}",
                    "Prediction − MAE"
                )

            with result_cols[3]:
                kpi(
                    "REFERENCE HIGH",
                    f"{CURRENCY}{upper:,.0f}",
                    "Prediction + MAE"
                )

            sub_heading("Valuation Reference Band")

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=[upper - lower],
                    y=["Reference Range"],
                    base=[lower],
                    orientation="h",
                    marker=dict(
                        color=CREAM,
                        line=dict(
                            color=GOLD,
                            width=2
                        )
                    ),
                    hovertemplate=(
                        f"Low: {CURRENCY}{lower:,.0f}<br>"
                        f"High: {CURRENCY}{upper:,.0f}"
                        "<extra></extra>"
                    ),
                    name="MAE reference range"
                )
            )

            fig.add_vline(
                x=estimate,
                line_width=4,
                line_color=BROWN,
                annotation_text=f"Estimate {CURRENCY}{estimate:,.0f}",
                annotation_position="top"
            )

            fig.update_layout(
                showlegend=False
            )

            show_chart(
                apply_chart_style(fig, height=260),
                use_container_width=True
            )

            st.markdown(
                '<div class="viz-note">'
                'The shaded bar represents the estimate ± independent-test MAE. '
                'It is a practical model-error reference, not a statistical confidence interval.'
                '</div>',
                unsafe_allow_html=True
            )

            sub_heading("Input Quality & Property Context")

            left, right = st.columns([.35, .65])

            with left:
                st.markdown(
                    f"""
                    <div class="score-wrap">
                        <div class="score-label">INPUT QUALITY SCORE</div>
                        <div class="score-number">{quality_score:.0f}/100</div>
                        <div style="font-size:10px;color:{TAUPE};margin-top:5px;">
                            Share of checked numeric inputs inside central training ranges
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with right:
                context_items = []

                for feature in [
                    "Neighborhood",
                    "OverallQual",
                    "YearBuilt",
                    "PropertySize",
                    "1stFlrSF",
                    "2ndFlrSF",
                    "BsmntSqFtage",
                    "BasementCars"
                ]:
                    if feature in values:
                        context_items.append(
                            f"<span class='pill'>{clean_label(feature)}: "
                            f"<b>{values.get(feature)}</b></span>"
                        )

                st.markdown(
                    "<div class='panel'><b>Property Snapshot</b><br><br>"
                    + "".join(context_items)
                    + "</div>",
                    unsafe_allow_html=True
                )

            if unusual:
                st.warning(
                    "Outside the central training range: "
                    + ", ".join(unusual)
                )
            else:
                st.success(
                    "Checked numeric inputs are within the central training ranges."
                )

            sub_heading("Local Model Sensitivity")

            sens_control_1, sens_control_2 = st.columns(2)

            with sens_control_1:
                sensitivity_pct = st.slider(
                    "Sensitivity change (%)",
                    min_value=5,
                    max_value=25,
                    value=10,
                    step=5,
                    help=(
                        "Tests a local decrease/increase in selected numeric inputs. "
                        "This measures model sensitivity, not causal renovation return."
                    )
                )

            candidate_features = [
                feature
                for feature in [
                    "OverallQual",
                    "PropertySize",
                    "1stFlrSF",
                    "2ndFlrSF",
                    "BsmntSqFtage",
                    "YearBuilt",
                    "BasementCars",
                    "Bath1",
                    "PropertyFrontage"
                ]
                if feature in values
                and META.get(feature, {}).get("type") == "numeric"
            ]

            with sens_control_2:
                selected_sensitivity_features = st.multiselect(
                    "Features to test",
                    candidate_features,
                    default=candidate_features[:5],
                    max_selections=6,
                    format_func=clean_label
                )

            baseline_value = float(
                predict(
                    pd.DataFrame([values])
                )[0]
            )

            sensitivity_rows = []

            for feature in selected_sensitivity_features:
                meta = META.get(feature, {})
                current = finite_float(values.get(feature))
                lo = finite_float(meta.get("q01"))
                hi = finite_float(meta.get("q99"))

                if current is None or lo is None or hi is None or hi <= lo:
                    continue

                lower_case = dict(values)
                upper_case = dict(values)

                lower_case[feature] = max(
                    lo,
                    current * (1 - sensitivity_pct / 100)
                )

                upper_case[feature] = min(
                    hi,
                    current * (1 + sensitivity_pct / 100)
                )

                lower_pred = float(
                    predict(
                        pd.DataFrame([lower_case])
                    )[0]
                )

                upper_pred = float(
                    predict(
                        pd.DataFrame([upper_case])
                    )[0]
                )

                sensitivity_rows.append({
                    "Feature": clean_label(feature),
                    f"-{sensitivity_pct}% Scenario": lower_pred - baseline_value,
                    f"+{sensitivity_pct}% Scenario": upper_pred - baseline_value
                })

            sensitivity = pd.DataFrame(
                sensitivity_rows
            )

            if not sensitivity.empty:
                sensitivity_long = sensitivity.melt(
                    id_vars="Feature",
                    var_name="Scenario",
                    value_name="Price Change"
                )

                fig = px.bar(
                    sensitivity_long,
                    x="Price Change",
                    y="Feature",
                    color="Scenario",
                    barmode="group",
                    orientation="h",
                    title=f"Estimated Price Sensitivity to ±{sensitivity_pct}% Input Changes"
                )

                show_chart(
                    apply_chart_style(fig, height=390),
                    use_container_width=True
                )

                st.caption(
                    "Sensitivity shows how the fitted model reacts to small local input changes. "
                    "It is not a causal estimate of renovation or investment return."
                )

            sub_heading("Position Within Training Range")

            range_rows = []

            for feature in candidate_features[:7]:
                meta = META.get(feature, {})
                value = finite_float(values.get(feature))
                lo = finite_float(meta.get("q01"))
                hi = finite_float(meta.get("q99"))

                if (
                    value is None
                    or lo is None
                    or hi is None
                    or hi <= lo
                ):
                    continue

                position = np.clip(
                    (value - lo) / (hi - lo) * 100,
                    0,
                    100
                )

                range_rows.append({
                    "Feature": clean_label(feature),
                    "Training Range Position": position,
                    "Entered Value": value
                })

            range_df = pd.DataFrame(range_rows)

            if not range_df.empty:
                fig = px.bar(
                    range_df.sort_values("Training Range Position"),
                    x="Training Range Position",
                    y="Feature",
                    orientation="h",
                    title="Where the Property Sits Within the Central Training Range",
                    hover_data=["Entered Value"]
                )

                fig.update_traces(marker_color=MID)
                fig.add_vline(
                    x=50,
                    line_dash="dot",
                    line_color=GOLD
                )

                fig.update_xaxes(
                    range=[0, 100],
                    title="Position from 1st to 99th percentile (%)"
                )

                show_chart(
                    apply_chart_style(fig, height=390),
                    use_container_width=True
                )

                radar_df = range_df.copy()

                if len(radar_df) >= 3:
                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatterpolar(
                            r=radar_df["Training Range Position"].tolist()
                              + [radar_df["Training Range Position"].iloc[0]],
                            theta=radar_df["Feature"].tolist()
                                  + [radar_df["Feature"].iloc[0]],
                            fill="toself",
                            line=dict(color=BROWN),
                            fillcolor="rgba(199,161,122,0.28)",
                            name="Property profile"
                        )
                    )

                    fig.update_layout(
                        polar=dict(
                            radialaxis=dict(
                                visible=True,
                                range=[0, 100]
                            )
                        ),
                        paper_bgcolor=WHITE,
                        height=410,
                        margin=dict(l=35, r=35, t=60, b=35),
                        font=dict(color=DARK),
                        title="Property Profile Across Training Percentile Positions",
                        showlegend=False
                    )

                    show_chart(
                        fig,
                        use_container_width=True
                    )

            insight_box(
                "How to use this valuation",
                (
                    f"The model estimate is <b>{CURRENCY}{estimate:,.0f}</b>. "
                    f"The MAE-based reference band is approximately "
                    f"<b>{CURRENCY}{lower:,.0f}–{CURRENCY}{upper:,.0f}</b>. "
                    "Use this as structured pricing guidance together with current local-market "
                    "evidence; it is not a formal appraisal or confidence interval."
                )
            )

# ─────────────────────────────────────────────────────────────
# 3 — WHAT-IF ANALYSIS
# ─────────────────────────────────────────────────────────────

elif page == "What-If Analysis":

    page_heading(
        "What-If Analysis",
        "Build controlled scenarios, compare them with the training-reference baseline, and inspect model-driven value changes."
    )

    page_intro("What-If Analysis")
    explain(
        "Scenario definition",
        "Reference = baseline property profile; Scenario = selected input changes; "
        "Estimated Change = scenario prediction minus reference prediction. This is model sensitivity, not causal ROI."
    )


    base_values = default_row()

    numeric_features = [
        column
        for column in RAW_COLUMNS
        if META.get(column, {}).get("type") == "numeric"
    ]

    preferred = [
        "OverallQual",
        "1stFlrSF",
        "2ndFlrSF",
        "BsmntSqFtage",
        "YearBuilt",
        "BasementCars",
        "Bath1",
        "PropertyFrontage",
        "PropertySize"
    ]

    default_selected = [
        column
        for column in preferred
        if column in numeric_features
    ][:4]

    sub_heading("Scenario Controls")

    preset = st.selectbox(
        "Scenario preset",
        [
            "Custom",
            "Space Upgrade",
            "Quality Upgrade",
            "Garage & Bath Upgrade"
        ],
        help=(
            "Presets simply preselect a useful set of variables. "
            "You can still change the selected variables and their values."
        )
    )

    if preset == "Space Upgrade":
        default_selected = [
            feature
            for feature in [
                "1stFlrSF",
                "2ndFlrSF",
                "BsmntSqFtage",
                "PropertySize"
            ]
            if feature in numeric_features
        ]

    elif preset == "Quality Upgrade":
        default_selected = [
            feature
            for feature in [
                "OverallQual",
                "YearBuilt",
                "YearRemodAdd"
            ]
            if feature in numeric_features
        ]

    elif preset == "Garage & Bath Upgrade":
        default_selected = [
            feature
            for feature in [
                "BasementCars",
                "Bath1",
                "BsmtFullBath"
            ]
            if feature in numeric_features
        ]

    selected = st.multiselect(
        "Choose variables to adjust",
        numeric_features,
        default=default_selected,
        max_selections=5,
        format_func=clean_label,
        help=(
            "Select up to five numeric characteristics. All unselected inputs stay at "
            "their reference values so the comparison remains controlled."
        )
    )

    scenario = dict(base_values)
    control_cols = st.columns(2)

    for i, feature in enumerate(selected):
        meta = META.get(feature, {})

        default = finite_float(
            meta.get("default", 0)
        )
        lo = finite_float(meta.get("q01"))
        hi = finite_float(meta.get("q99"))

        default = 0.0 if default is None else default
        lo = min(0, default) if lo is None else lo
        hi = max(default * 2, default + 1) if hi is None else hi

        if hi <= lo:
            hi = lo + 1

        with control_cols[i % 2]:
            if meta.get("integer"):
                scenario[feature] = st.slider(
                    clean_label(feature),
                    int(math.floor(lo)),
                    int(math.ceil(hi)),
                    int(
                        min(
                            max(round(default), math.floor(lo)),
                            math.ceil(hi)
                        )
                    ),
                    key=f"scenario_{feature}"
                )

            else:
                scenario[feature] = st.slider(
                    clean_label(feature),
                    float(lo),
                    float(hi),
                    float(min(max(default, lo), hi)),
                    key=f"scenario_{feature}"
                )

    base_pred = float(
        predict(
            pd.DataFrame([base_values])
        )[0]
    )

    scenario_pred = float(
        predict(
            pd.DataFrame([scenario])
        )[0]
    )

    delta = scenario_pred - base_pred
    delta_pct = (
        delta / base_pred * 100
        if base_pred
        else 0
    )

    sub_heading("Scenario Result")

    result_cols = st.columns(3)

    with result_cols[0]:
        kpi(
            "REFERENCE",
            f"{CURRENCY}{base_pred:,.0f}",
            "Training-reference baseline"
        )

    with result_cols[1]:
        kpi(
            "SCENARIO",
            f"{CURRENCY}{scenario_pred:,.0f}",
            "Adjusted property scenario"
        )

    with result_cols[2]:
        kpi(
            "CHANGE",
            f"{CURRENCY}{delta:+,.0f}",
            f"{delta_pct:+.1f}% vs reference"
        )

    c1, c2 = st.columns(2)

    with c1:
        compare = pd.DataFrame({
            "Scenario": [
                "Reference",
                "Adjusted Scenario"
            ],
            "Predicted Price": [
                base_pred,
                scenario_pred
            ]
        })

        fig = px.bar(
            compare,
            x="Scenario",
            y="Predicted Price",
            title="Scenario Price Comparison"
        )

        fig.update_traces(
            marker_color=[GOLD, BROWN]
        )

        show_chart(
            apply_chart_style(fig, height=345),
            use_container_width=True
        )

    with c2:
        changes = []

        for feature in selected:
            reference = finite_float(base_values.get(feature))
            adjusted = finite_float(scenario.get(feature))

            changes.append({
                "Feature": clean_label(feature),
                "Reference": reference,
                "Scenario": adjusted,
                "Change": (
                    adjusted - reference
                    if adjusted is not None and reference is not None
                    else np.nan
                )
            })

        change_df = pd.DataFrame(changes)

        streamlit_table(
            change_df,
            use_container_width=True,
            hide_index=True
        )

    sub_heading("Contribution View")

    contribution_rows = []

    for feature in selected:
        one_change = dict(base_values)
        one_change[feature] = scenario[feature]

        one_prediction = float(
            predict(
                pd.DataFrame([one_change])
            )[0]
        )

        contribution_rows.append({
            "Feature": clean_label(feature),
            "Single-Change Impact": one_prediction - base_pred
        })

    contribution_df = pd.DataFrame(contribution_rows)

    if not contribution_df.empty:
        contribution_df = contribution_df.sort_values(
            "Single-Change Impact"
        )

        fig = px.bar(
            contribution_df,
            x="Single-Change Impact",
            y="Feature",
            orientation="h",
            title="One-at-a-Time Model Sensitivity"
        )

        fig.update_traces(
            marker_color=[
                MID if value >= 0 else TAN
                for value in contribution_df["Single-Change Impact"]
            ]
        )

        show_chart(
            apply_chart_style(fig, height=360),
            use_container_width=True
        )

        waterfall_values = contribution_df["Single-Change Impact"].tolist()
        waterfall_labels = contribution_df["Feature"].tolist()

        fig = go.Figure(
            go.Waterfall(
                name="Scenario",
                orientation="v",
                measure=["relative"] * len(waterfall_values) + ["total"],
                x=waterfall_labels + ["Combined Scenario"],
                y=waterfall_values + [delta],
                connector={"line": {"color": TAUPE}},
                increasing={"marker": {"color": MID}},
                decreasing={"marker": {"color": TAN}},
                totals={"marker": {"color": BROWN}}
            )
        )

        fig.update_layout(
            title="Scenario Impact Waterfall",
            paper_bgcolor=WHITE,
            plot_bgcolor=WHITE,
            height=380,
            margin=dict(l=35, r=20, t=55, b=35),
            font=dict(color=DARK)
        )

        show_chart(
            fig,
            use_container_width=True
        )

    sub_heading("Scenario Build-Up")

    cumulative_values = [base_pred]
    cumulative_labels = ["Reference"]
    running_scenario = dict(base_values)

    for feature in selected:
        running_scenario[feature] = scenario[feature]

        running_value = float(
            predict(
                pd.DataFrame([running_scenario])
            )[0]
        )

        cumulative_labels.append(clean_label(feature))
        cumulative_values.append(running_value)

    cumulative_df = pd.DataFrame({
        "Step": cumulative_labels,
        "Predicted Price": cumulative_values
    })

    fig = px.line(
        cumulative_df,
        x="Step",
        y="Predicted Price",
        markers=True,
        title="Cumulative Scenario Price Path"
    )

    fig.update_traces(
        line_color=BROWN,
        marker_color=GOLD,
        marker_size=9
    )

    show_chart(
        apply_chart_style(fig, height=350),
        use_container_width=True
    )

    direction = "higher" if delta >= 0 else "lower"

    insight_box(
        "Scenario interpretation",
        (
            f"The combined scenario produces a <b>{direction}</b> estimated value by "
            f"<b>{CURRENCY}{abs(delta):,.0f}</b> ({abs(delta_pct):.1f}%) versus the "
            "training-reference baseline. The contribution view above isolates each "
            "selected change one at a time to show model sensitivity, not causal impact."
        )
    )

# ─────────────────────────────────────────────────────────────
# 4 — BATCH SCORING
# ─────────────────────────────────────────────────────────────

elif page == "Batch Scoring":

    page_heading(
        "Batch Scoring",
        "Score a property portfolio, inspect value concentration, filter results, and export the final prediction file."
    )

    page_intro("Batch Scoring")
    explain(
        "CSV rule",
        "One row = one property. Use the template for exact field names. Missing model fields use stored reference defaults; "
        "extra columns are retained in the exported result."
    )


    sub_heading("Input File")

    explain(
        "Batch input rule",
        "Each row is one property. PropertyID is retained only as an identifier and is not used as a predictor."
    )


    template = pd.DataFrame([default_row()])
    template.insert(0, ID_COL, 1)

    st.download_button(
        "Download CSV Template",
        template.to_csv(index=False).encode("utf-8"),
        "sample_property_input.csv",
        "text/csv",
        use_container_width=True
    )

    upload = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        help=(
            "Upload one row per property. Use the downloadable template for exact field names. "
            "Extra columns are retained in the output; missing model fields use reference defaults."
        )
    )

    if upload is not None or DEMO_MODE:
        try:
            if upload is not None:
                data = pd.read_csv(upload)
            else:
                data = generate_demo_portfolio(36)
                st.info(
                    "Demo mode is active. A sample portfolio has been generated automatically for screenshot capture."
                )

            missing = [
                column
                for column in RAW_COLUMNS
                if column not in data.columns
            ]

            if missing:
                st.warning(
                    f"{len(missing)} fields are missing and will use training-reference defaults."
                )
            else:
                st.success(
                    "Uploaded file contains all expected raw input fields."
                )

            streamlit_table(
                data.head(10),
                use_container_width=True,
                hide_index=True
            )

            score_now = st.button(
                "Score Uploaded Properties",
                use_container_width=True
            ) or DEMO_MODE

            if score_now:
                predictions = predict(data)

                result = data.copy()
                result["PredictedPropPrice"] = np.round(
                    predictions,
                    2
                )

                sub_heading("Portfolio Summary")

                batch_cols = st.columns(4)

                with batch_cols[0]:
                    kpi(
                        "PROPERTIES",
                        f"{len(result):,}",
                        "Rows scored"
                    )

                with batch_cols[1]:
                    kpi(
                        "AVERAGE",
                        f"{CURRENCY}{result['PredictedPropPrice'].mean():,.0f}",
                        "Mean predicted value"
                    )

                with batch_cols[2]:
                    kpi(
                        "MEDIAN",
                        f"{CURRENCY}{result['PredictedPropPrice'].median():,.0f}",
                        "Median predicted value"
                    )

                with batch_cols[3]:
                    kpi(
                        "HIGHEST",
                        f"{CURRENCY}{result['PredictedPropPrice'].max():,.0f}",
                        "Highest estimate"
                    )

                q25 = result["PredictedPropPrice"].quantile(.25)
                q75 = result["PredictedPropPrice"].quantile(.75)

                chart_left, chart_right = st.columns(2)

                with chart_left:
                    fig = px.histogram(
                        result,
                        x="PredictedPropPrice",
                        nbins=20,
                        title="Portfolio Predicted-Value Distribution"
                    )

                    fig.update_traces(
                        marker_color=GOLD
                    )

                    fig.add_vline(
                        x=q25,
                        line_dash="dot",
                        line_color=TAUPE
                    )

                    fig.add_vline(
                        x=q75,
                        line_dash="dot",
                        line_color=MID
                    )

                    show_chart(
                        apply_chart_style(fig),
                        use_container_width=True
                    )

                with chart_right:
                    top = (
                        result
                        .nlargest(
                            min(10, len(result)),
                            "PredictedPropPrice"
                        )
                        .copy()
                    )

                    top["Display"] = (
                        top[ID_COL].astype(str)
                        if ID_COL in top.columns
                        else [
                            f"Property {i + 1}"
                            for i in range(len(top))
                        ]
                    )

                    fig = px.bar(
                        top.sort_values("PredictedPropPrice"),
                        x="PredictedPropPrice",
                        y="Display",
                        orientation="h",
                        title="Highest Predicted Property Values"
                    )

                    fig.update_traces(
                        marker_color=MID
                    )

                    show_chart(
                        apply_chart_style(fig),
                        use_container_width=True
                    )

                sub_heading("Portfolio Structure")

                struct_left, struct_right = st.columns(2)

                with struct_left:
                    fig = px.box(
                        result,
                        y="PredictedPropPrice",
                        points="outliers",
                        title="Predicted Value Spread & Outliers"
                    )

                    fig.update_traces(
                        marker_color=MID,
                        line_color=BROWN,
                        fillcolor=CREAM
                    )

                    show_chart(
                        apply_chart_style(fig),
                        use_container_width=True
                    )

                with struct_right:
                    result["Value Tier"] = pd.cut(
                        result["PredictedPropPrice"],
                        bins=[
                            -np.inf,
                            q25,
                            q75,
                            np.inf
                        ],
                        labels=[
                            "Lower Value",
                            "Core Value",
                            "Higher Value"
                        ],
                        include_lowest=True
                    )

                    tier_counts = (
                        result["Value Tier"]
                        .value_counts(sort=False)
                        .rename_axis("Value Tier")
                        .reset_index(name="Properties")
                    )

                    fig = px.pie(
                        tier_counts,
                        names="Value Tier",
                        values="Properties",
                        hole=.58,
                        title="Portfolio Value-Tier Mix"
                    )

                    fig.update_traces(
                        textposition="inside",
                        textinfo="percent+label"
                    )

                    fig.update_layout(
                        paper_bgcolor=WHITE,
                        height=390,
                        margin=dict(l=20, r=20, t=55, b=25),
                        font=dict(color=DARK),
                        colorway=CHART_COLORS,
                        showlegend=False
                    )

                    show_chart(
                        fig,
                        use_container_width=True
                    )

                sub_heading("Interactive Portfolio Filter")

                filter_left, filter_mid, filter_right = st.columns(3)

                min_price = float(
                    result["PredictedPropPrice"].min()
                )

                max_price = float(
                    result["PredictedPropPrice"].max()
                )

                with filter_left:
                    if max_price > min_price:
                        selected_range = st.slider(
                            "Predicted price range",
                            min_value=min_price,
                            max_value=max_price,
                            value=(min_price, max_price)
                        )
                    else:
                        selected_range = (
                            min_price,
                            max_price
                        )

                with filter_mid:
                    tier_options = [
                        "All Tiers",
                        "Lower Value",
                        "Core Value",
                        "Higher Value"
                    ]

                    selected_tier = st.selectbox(
                        "Value tier",
                        tier_options
                    )

                with filter_right:
                    sort_order = st.selectbox(
                        "Sort predictions",
                        [
                            "Highest First",
                            "Lowest First"
                        ]
                    )

                filtered_result = result[
                    result["PredictedPropPrice"].between(
                        selected_range[0],
                        selected_range[1]
                    )
                ].copy()

                if (
                    selected_tier != "All Tiers"
                    and "Value Tier" in filtered_result.columns
                ):
                    filtered_result = filtered_result[
                        filtered_result["Value Tier"].astype(str)
                        == selected_tier
                    ].copy()

                filtered_result = filtered_result.sort_values(
                    "PredictedPropPrice",
                    ascending=(sort_order == "Lowest First")
                )

                st.write(
                    f"Showing **{len(filtered_result):,}** of **{len(result):,}** scored properties."
                )

                streamlit_table(
                    filtered_result,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download Filtered Portfolio",
                    filtered_result.to_csv(index=False).encode("utf-8"),
                    "filtered_property_price_predictions.csv",
                    "text/csv",
                    use_container_width=True
                )

                portfolio_stats = pd.DataFrame({
                    "Indicator": [
                        "Lower Quartile",
                        "Median",
                        "Upper Quartile",
                        "Interquartile Spread",
                        "Average",
                        "Highest"
                    ],
                    "Value": [
                        f"{CURRENCY}{q25:,.0f}",
                        f"{CURRENCY}{result['PredictedPropPrice'].median():,.0f}",
                        f"{CURRENCY}{q75:,.0f}",
                        f"{CURRENCY}{(q75-q25):,.0f}",
                        f"{CURRENCY}{result['PredictedPropPrice'].mean():,.0f}",
                        f"{CURRENCY}{result['PredictedPropPrice'].max():,.0f}"
                    ]
                })

                streamlit_table(
                    portfolio_stats,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download All Predictions",
                    result.to_csv(index=False).encode("utf-8"),
                    "property_price_predictions.csv",
                    "text/csv",
                    use_container_width=True
                )

                sub_heading("Portfolio Value Concentration")

                concentration = (
                    result["PredictedPropPrice"]
                    .sort_values(ascending=False)
                    .reset_index(drop=True)
                )

                concentration_df = pd.DataFrame({
                    "Portfolio Share (%)": (
                        (np.arange(len(concentration)) + 1)
                        / len(concentration)
                        * 100
                    ),
                    "Cumulative Predicted Value (%)": (
                        concentration.cumsum()
                        / concentration.sum()
                        * 100
                    )
                })

                fig = px.line(
                    concentration_df,
                    x="Portfolio Share (%)",
                    y="Cumulative Predicted Value (%)",
                    markers=True,
                    title="Cumulative Portfolio Value Concentration"
                )

                fig.update_traces(
                    line_color=BROWN,
                    marker_color=GOLD
                )

                show_chart(
                    apply_chart_style(fig, height=360),
                    use_container_width=True
                )

                insight_box(
                    "Portfolio interpretation",
                    (
                        "Use the quartile range to understand the central value spread, "
                        "the top-value chart to identify records for manual review, and "
                        "the interactive range filter to focus on specific property-value bands."
                    )
                )

        except Exception as exc:
            st.error(
                "The uploaded file could not be scored."
            )
            st.code(str(exc))

# ─────────────────────────────────────────────────────────────
# 5 — MODEL INFORMATION
# ─────────────────────────────────────────────────────────────

elif page == "Model Information":

    page_heading(
        "Model Information",
        "Review model selection evidence, validation controls, limitations, hyperparameters, and deployment input coverage."
    )

    page_intro("Model Information")
    explain(
        "Evaluation stages",
        "CV = development stability; Validation = pre-test model selection evidence; Independent Test = final generalisation evidence; "
        "Production Model = frozen winner refitted after test evidence was recorded."
    )


    model_cols = st.columns(4)

    with model_cols[0]:
        kpi(
            "MODEL",
            MODEL_NAME,
            "Production estimator"
        )

    with model_cols[1]:
        kpi(
            "FEATURE SPACE",
            SPACE,
            "Selected representation"
        )

    with model_cols[2]:
        kpi(
            "CV R²",
            fmt(CV_R2),
            "Development stability"
        )

    with model_cols[3]:
        kpi(
            "TEST R²",
            fmt(TEST["r2"]),
            "Independent performance"
        )

    tabs = st.tabs([
        "Performance",
        "Hyperparameters",
        "Governance",
        "Limitations",
        "Data Dictionary"
    ])

    with tabs[0]:
        sub_heading("Performance Evidence")

        explain(
            "Evaluation-stage definitions",
            "Cross-validation and validation belong to model development. "
            "The independent test is final evidence. Production refit happens only after that evidence is frozen."
        )


        performance = pd.DataFrame({
            "Metric": [
                "CV Mean R²",
                "CV Std",
                "Validation R²",
                "Independent Test R²",
                "Generalisation Gap",
                "Test MAE",
                "Test RMSE",
                "Test MAPE",
                "Within ±10%",
                "Within ±20%"
            ],
            "Value": [
                fmt(CV_R2),
                fmt(CV_STD),
                fmt(VALID_R2),
                fmt(TEST["r2"]),
                fmt(TEST["gap"]),
                fmt(TEST["mae"], 0, comma=True, currency=True),
                fmt(TEST["rmse"], 0, comma=True, currency=True),
                fmt(TEST["mape"], 1, "%"),
                fmt(TEST["within_10"], 1, "%"),
                fmt(TEST["within_20"], 1, "%")
            ],
            "Interpretation": [
                "Average CV predictive strength",
                "Fold-to-fold variability",
                "Development selection score",
                "Unseen-data score",
                "Transfer from development to test",
                "Typical absolute valuation error",
                "Sensitivity to large errors",
                "Average percentage error",
                "Strict practical accuracy",
                "Broader practical accuracy"
            ]
        })

        streamlit_table(
            performance,
            use_container_width=True,
            hide_index=True
        )

        score_rows = []

        for label, value in [
            ("CV Mean R²", CV_R2),
            ("Validation R²", VALID_R2),
            ("Independent Test R²", TEST["r2"])
        ]:
            if value is not None:
                score_rows.append({
                    "Stage": label,
                    "R²": value
                })

        score_df = pd.DataFrame(score_rows)

        if not score_df.empty:
            metric_chart_type = st.radio(
                "Performance chart",
                ["Bar", "Line"],
                horizontal=True
            )

            if metric_chart_type == "Bar":
                fig = px.bar(
                    score_df,
                    x="Stage",
                    y="R²",
                    title="Model Performance Across Evaluation Stages"
                )

                fig.update_traces(
                    marker_color=[GOLD, TAUPE, BROWN][:len(score_df)]
                )

            else:
                fig = px.line(
                    score_df,
                    x="Stage",
                    y="R²",
                    markers=True,
                    title="Model Performance Across Evaluation Stages"
                )

                fig.update_traces(
                    line_color=BROWN,
                    marker_color=GOLD,
                    marker_size=10
                )

            fig.update_yaxes(
                range=[
                    max(0, score_df["R²"].min() - .10),
                    min(1.0, score_df["R²"].max() + .06)
                ]
            )

            show_chart(
                apply_chart_style(fig, height=340),
                use_container_width=True
            )

            radar_metrics = pd.DataFrame({
                "Metric": [
                    "Test R²",
                    "Within ±20%",
                    "CV Stability",
                    "Validation R²"
                ],
                "Score": [
                    TEST["r2"] * 100,
                    TEST["within_20"],
                    max(
                        0,
                        100 - (
                            (CV_STD or 0)
                            * 1000
                        )
                    ),
                    (VALID_R2 or 0) * 100
                ]
            })

            fig = go.Figure()

            fig.add_trace(
                go.Scatterpolar(
                    r=radar_metrics["Score"].tolist()
                      + [radar_metrics["Score"].iloc[0]],
                    theta=radar_metrics["Metric"].tolist()
                          + [radar_metrics["Metric"].iloc[0]],
                    fill="toself",
                    line=dict(color=BROWN),
                    fillcolor="rgba(199,161,122,0.30)",
                    name="Model profile"
                )
            )

            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )
                ),
                paper_bgcolor=WHITE,
                height=390,
                margin=dict(l=35, r=35, t=55, b=35),
                font=dict(color=DARK),
                title="Model Quality Profile",
                showlegend=False
            )

            show_chart(
                fig,
                use_container_width=True
            )

        sub_heading("Error Metric Overview")

        error_df = pd.DataFrame({
            "Metric": [
                "MAE",
                "RMSE"
            ],
            "Value": [
                TEST["mae"],
                TEST["rmse"]
            ]
        })

        fig = px.bar(
            error_df,
            x="Metric",
            y="Value",
            title="Independent-Test Error Metrics",
            text_auto=".2s"
        )

        fig.update_traces(
            marker_color=[GOLD, BROWN]
        )

        show_chart(
            apply_chart_style(fig, height=320),
            use_container_width=True
        )

    with tabs[1]:
        sub_heading("Selected Hyperparameters")

        if BEST_PARAMS:
            streamlit_table(
                pd.DataFrame({
                    "Parameter": list(BEST_PARAMS.keys()),
                    "Selected Value": [
                        str(value)
                        for value in BEST_PARAMS.values()
                    ]
                }),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info(
                "No additional hyperparameters are stored for the selected estimator."
            )

    with tabs[2]:
        sub_heading("Model Governance")

        governance = pd.DataFrame({
            "Control": [
                "Independent test used during model selection",
                "Hyperparameters frozen before test evaluation",
                "Production refit performed after final testing",
                "Input metadata stored with model",
                "Unknown categories supported",
                "Independent-test audit retained"
            ],
            "Status": [
                "No",
                "Yes",
                "Yes",
                "Yes",
                "Yes",
                "Yes"
            ],
            "Purpose": [
                "Protects final evaluation evidence",
                "Prevents test-driven tuning",
                "Uses all labelled data only after evaluation",
                "Supports repeatable deployment inputs",
                "Reduces category-related scoring failures",
                "Preserves model-performance auditability"
            ]
        })

        streamlit_table(
            governance,
            use_container_width=True,
            hide_index=True
        )

        insight_box(
            "Selection principle",
            MODEL_CARD.get(
                "selection_rule",
                "The final model is selected using development-stage evidence before the independent test set is opened."
            )
        )

    with tabs[3]:
        sub_heading("Model Limitations")

        limitations = MODEL_CARD.get(
            "limitations",
            [
                "Predictions are statistical estimates and not formal appraisals.",
                "Unusual or premium properties may produce larger errors.",
                "Inputs materially outside the training range should be reviewed manually.",
                "MAE-based ranges are reference bands, not confidence intervals."
            ]
        )

        for item in limitations:
            st.write("• " + str(item))

        insight_box(
            "Appropriate use",
            (
                "Use the system for pricing guidance, analytics support, portfolio screening, "
                "scenario exploration, and triage. Combine predictions with local-market evidence "
                "or professional appraisal for legal, lending, tax, or other high-stakes decisions."
            )
        )

    with tabs[4]:
        sub_heading("Deployment Data Dictionary")

        dictionary_rows = []

        for feature in RAW_COLUMNS:
            meta = META.get(feature, {})

            dictionary_rows.append({
                "Feature": feature,
                "Group": meta.get("group", "Other"),
                "Type": meta.get("type", "unknown"),
                "Default": meta.get("default", ""),
                "1st Percentile": meta.get("q01", ""),
                "99th Percentile": meta.get("q99", "")
            })

        dictionary = pd.DataFrame(dictionary_rows)

        coverage = st.columns(3)

        with coverage[0]:
            kpi(
                "RAW INPUTS",
                f"{len(RAW_COLUMNS):,}",
                "Deployment input fields"
            )

        with coverage[1]:
            kpi(
                "NUMERIC",
                f"{sum(META.get(c, {}).get('type') == 'numeric' for c in RAW_COLUMNS):,}",
                "Numeric property attributes"
            )

        with coverage[2]:
            kpi(
                "CATEGORICAL",
                f"{sum(META.get(c, {}).get('type') == 'categorical' for c in RAW_COLUMNS):,}",
                "Categorical property attributes"
            )

        type_counts = pd.DataFrame({
            "Feature Type": ["Numeric", "Categorical"],
            "Count": [
                sum(
                    META.get(c, {}).get("type") == "numeric"
                    for c in RAW_COLUMNS
                ),
                sum(
                    META.get(c, {}).get("type") == "categorical"
                    for c in RAW_COLUMNS
                )
            ]
        })

        fig = px.pie(
            type_counts,
            names="Feature Type",
            values="Count",
            hole=.55,
            title="Deployment Input-Type Mix"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        fig.update_layout(
            paper_bgcolor=WHITE,
            height=330,
            margin=dict(l=20, r=20, t=55, b=25),
            font=dict(color=DARK),
            colorway=CHART_COLORS,
            showlegend=False
        )

        show_chart(
            fig,
            use_container_width=True
        )

        search = st.text_input(
            "Search feature or group",
            placeholder="e.g. garage, quality, basement, location"
        )

        filtered = dictionary.copy()

        if search:
            mask = (
                filtered["Feature"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
                )
                | filtered["Group"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
                )
            )

            filtered = filtered[mask]

        streamlit_table(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Data Dictionary",
            dictionary.to_csv(index=False).encode("utf-8"),
            "property_price_data_dictionary.csv",
            "text/csv",
            use_container_width=True
        )

st.divider()

st.caption(
    "Property Price Intelligence is a machine-learning decision-support tool. "
    "Predictions and scenario outputs are model estimates based on the training data and supplied inputs; "
    "they are not a certified appraisal, legal valuation, lending decision, or guarantee of market price."
)
