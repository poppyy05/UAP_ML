import json
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

st.set_page_config(
    page_title="NYC Airbnb Price Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #11151C;
            color: #E6ECF2;
        }
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.8rem;
            max-width: 1320px;
        }
        section[data-testid="stSidebar"] {
            background-color: #161B24;
            border-right: 1px solid #283141;
        }
        .top-strip {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            background: #171D28;
            border: 1px solid #2A3446;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .top-strip h1 {
            margin: 0.15rem 0 0 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #F3F6FA;
            letter-spacing: -0.02em;
        }
        .top-strip .kicker {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #F28B66;
            font-weight: 700;
        }
        .top-strip .sub {
            margin: 0.25rem 0 0 0;
            color: #9AA7B8;
            font-size: 0.9rem;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 1.25rem;
        }
        .kpi-box {
            background: #171D28;
            border: 1px solid #2A3446;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
        }
        .kpi-box .label {
            font-size: 0.75rem;
            color: #8F9DB0;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .kpi-box .val {
            font-size: 1.35rem;
            font-weight: 700;
            color: #F3F6FA;
            margin-top: 0.2rem;
        }
        .panel {
            background: #171D28;
            border: 1px solid #2A3446;
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
        }
        .panel-accent {
            border-left: 4px solid #E06D53;
        }
        .panel-navy {
            border-left: 4px solid #5B8DEF;
        }
        .badge {
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 6px;
            font-size: 0.82rem;
            font-weight: 700;
            margin: 0.35rem 0 0.55rem 0;
        }
        .b-budget { background: rgba(34, 197, 94, 0.16); color: #6EE7B7; border: 1px solid rgba(34, 197, 94, 0.35); }
        .b-mid { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.35); }
        .b-premium { background: rgba(224, 109, 83, 0.2); color: #FCA5A5; border: 1px solid rgba(224, 109, 83, 0.45); }
        .stButton > button[kind="primary"] {
            background-color: #E06D53;
            border-color: #E06D53;
            color: #11151C;
            font-weight: 700;
            border-radius: 10px;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #EC826A;
            border-color: #EC826A;
        }
        .stButton > button[kind="secondary"] {
            background-color: #1F2735;
            border: 1px solid #354156;
            color: #E6ECF2;
            border-radius: 10px;
        }
        @media (max-width: 900px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ART_DIR = ROOT_DIR / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)

NUM_FEATURES = [
    "lat",
    "long",
    "Construction year",
    "service fee",
    "minimum nights",
    "number of reviews",
    "reviews per month",
    "review rate number",
    "calculated host listings count",
    "availability 365",
]

CAT_FEATURES = [
    "neighbourhood group",
    "room type",
    "instant_bookable",
    "cancellation_policy",
    "host_identity_verified",
]

FEATURE_LABELS = {
    "neighbourhood group": ("Wilayah (Borough)", "Kawasan utama di New York City."),
    "room type": ("Tipe Kamar", "Jenis unit yang disewakan."),
    "instant_bookable": ("Booking Instan", "Pemesanan langsung tanpa persetujuan host."),
    "cancellation_policy": ("Kebijakan Pembatalan", "Tingkat fleksibilitas pembatalan."),
    "host_identity_verified": ("Verifikasi Host", "Status verifikasi identitas pemilik."),
    "lat": ("Latitude", "Koordinat lintang lokasi."),
    "long": ("Longitude", "Koordinat bujur lokasi."),
    "Construction year": ("Tahun Bangunan", "Tahun properti dibangun."),
    "service fee": ("Biaya Layanan (USD)", "Biaya layanan platform dalam USD."),
    "minimum nights": ("Minimal Malam", "Minimum malam menginap."),
    "number of reviews": ("Jumlah Ulasan", "Total ulasan diterima."),
    "reviews per month": ("Ulasan / Bulan", "Rata-rata ulasan bulanan."),
    "review rate number": ("Rating (1-5)", "Skor rata-rata tamu."),
    "calculated host listings count": ("Jumlah Unit Host", "Total listing milik host."),
    "availability 365": ("Ketersediaan / Tahun", "Jumlah hari tersedia per tahun."),
}


def load_raw_dataset() -> pd.DataFrame:
    for p in [DATA_DIR / "Airbnb_Open_Data.csv", Path.cwd() / "Airbnb_Open_Data.csv"]:
        if p.exists():
            return pd.read_csv(p, low_memory=False)
    for p in [DATA_DIR / "Airbnb_Open_Data.csv.zip", Path.cwd() / "Airbnb_Open_Data.csv.zip"]:
        if p.exists():
            with zipfile.ZipFile(p, "r") as zf:
                with zf.open("Airbnb_Open_Data.csv") as f:
                    return pd.read_csv(f, low_memory=False)
    raise FileNotFoundError(
        "File Airbnb_Open_Data.csv atau Airbnb_Open_Data.csv.zip belum ditemukan di folder data/."
    )


def clean_currency(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce",
    )


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    data = df.copy()
    data["price"] = clean_currency(data["price"])
    data["service fee"] = clean_currency(data["service fee"])
    data = data.dropna(subset=["price"]).copy()
    data = data[(data["price"] > 0) & (data["price"] <= 2000)].copy()

    borough_fix = {"brookln": "Brooklyn", "manhatan": "Manhattan"}
    data["neighbourhood group"] = (
        data["neighbourhood group"].astype(str).str.strip().replace(borough_fix)
    )
    data.loc[data["neighbourhood group"].isin(["nan", "None", ""]), "neighbourhood group"] = np.nan

    for col in ["instant_bookable", "cancellation_policy", "host_identity_verified", "room type"]:
        data[col] = data[col].astype(str).str.strip()
        data.loc[data[col].isin(["nan", "None", ""]), col] = np.nan

    for col in NUM_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    q1, q2 = data["price"].quantile([0.333, 0.666]).tolist()
    data["price_category"] = pd.cut(
        data["price"],
        bins=[0, q1, q2, float("inf")],
        labels=["Budget", "Mid-Range", "Premium"],
        include_lowest=True,
    )
    data = data.dropna(subset=["price_category"]).copy()
    return data, [round(q1, 2), round(q2, 2)]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        ),
    }


def train_and_save_artifacts():
    import tensorflow as tf

    keras_mod = tf.keras
    raw_df = load_raw_dataset()
    raw_shape = {"rows": int(raw_df.shape[0]), "cols": int(raw_df.shape[1])}

    df, price_thresholds = preprocess_dataframe(raw_df)
    clean_shape = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}

    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    le = LabelEncoder()
    y = le.fit_transform(df["price_category"].astype(str))
    class_names = le.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUM_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CAT_FEATURES,
            ),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test).astype(np.float32)
    feature_names = preprocessor.get_feature_names_out().tolist()

    fnn_model = keras_mod.Sequential(
        [
            keras_mod.layers.Input(shape=(X_train_proc.shape[1],)),
            keras_mod.layers.Dense(128, activation="relu"),
            keras_mod.layers.BatchNormalization(),
            keras_mod.layers.Dropout(0.3),
            keras_mod.layers.Dense(64, activation="relu"),
            keras_mod.layers.BatchNormalization(),
            keras_mod.layers.Dropout(0.2),
            keras_mod.layers.Dense(32, activation="relu"),
            keras_mod.layers.Dense(len(class_names), activation="softmax"),
        ]
    )
    fnn_model.compile(
        optimizer=keras_mod.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    early_stop = keras_mod.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )
    history = fnn_model.fit(
        X_train_proc,
        y_train,
        validation_split=0.15,
        epochs=25,
        batch_size=256,
        callbacks=[early_stop],
        verbose=0,
    )
    fnn_preds = np.argmax(fnn_model.predict(X_test_proc, verbose=0), axis=1)
    fnn_metrics = evaluate_predictions(y_test, fnn_preds, class_names)

    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=len(class_names),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_proc, y_train)
    xgb_preds = xgb_model.predict(X_test_proc)
    xgb_metrics = evaluate_predictions(y_test, xgb_preds, class_names)

    fnn_model.save(ART_DIR / "fnn_model.keras")
    joblib.dump(xgb_model, ART_DIR / "xgb_model.joblib")
    joblib.dump(preprocessor, ART_DIR / "preprocessor.joblib")
    joblib.dump(le, ART_DIR / "label_encoder.joblib")

    sample_idx = np.random.RandomState(42).choice(
        len(X_test_proc), size=min(400, len(X_test_proc)), replace=False
    )
    joblib.dump(
        {"X_sample": X_test_proc[sample_idx], "feature_names": feature_names},
        ART_DIR / "shap_sample.joblib",
    )
    df[NUM_FEATURES + CAT_FEATURES + ["price", "price_category"]].sample(
        n=min(1000, len(df)), random_state=42
    ).to_csv(ART_DIR / "eda_sample.csv", index=False)

    num_stats = {
        col: {
            "min": round(float(df[col].dropna().quantile(0.01)), 4),
            "max": round(float(df[col].dropna().quantile(0.99)), 4),
            "median": round(float(df[col].dropna().median()), 4),
        }
        for col in NUM_FEATURES
    }
    cat_options = {
        col: sorted(df[col].dropna().astype(str).unique().tolist()) for col in CAT_FEATURES
    }

    summary = {
        "raw_shape": raw_shape,
        "clean_shape": clean_shape,
        "price_thresholds_usd": price_thresholds,
        "class_names": class_names,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "feature_names_encoded": feature_names,
        "num_stats": num_stats,
        "cat_options": cat_options,
        "fnn_metrics": fnn_metrics,
        "xgb_metrics": xgb_metrics,
        "fnn_history": {
            "accuracy": [round(float(x), 4) for x in history.history.get("accuracy", [])],
            "val_accuracy": [round(float(x), 4) for x in history.history.get("val_accuracy", [])],
        },
    }
    (ART_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


@st.cache_resource(show_spinner="Menyiapkan model FNN, XGBoost, dan SHAP...")
def load_or_train_artifacts():
    import tensorflow as tf

    required = [
        ART_DIR / "metrics_summary.json",
        ART_DIR / "fnn_model.keras",
        ART_DIR / "xgb_model.joblib",
        ART_DIR / "preprocessor.joblib",
        ART_DIR / "label_encoder.joblib",
        ART_DIR / "shap_sample.joblib",
        ART_DIR / "eda_sample.csv",
    ]
    if not all(p.exists() for p in required):
        train_and_save_artifacts()

    return {
        "summary": json.loads((ART_DIR / "metrics_summary.json").read_text(encoding="utf-8")),
        "fnn": tf.keras.models.load_model(ART_DIR / "fnn_model.keras"),
        "xgb": joblib.load(ART_DIR / "xgb_model.joblib"),
        "preprocessor": joblib.load(ART_DIR / "preprocessor.joblib"),
        "le": joblib.load(ART_DIR / "label_encoder.joblib"),
        "shap_sample": joblib.load(ART_DIR / "shap_sample.joblib"),
        "eda_df": pd.read_csv(ART_DIR / "eda_sample.csv"),
        "explainer": shap.TreeExplainer(joblib.load(ART_DIR / "xgb_model.joblib")),
    }


def render_badge(label: str):
    low = label.lower()
    cls = "b-budget" if "budget" in low else ("b-mid" if "mid" in low else "b-premium")
    st.markdown(f'<span class="badge {cls}">{label}</span>', unsafe_allow_html=True)


def render_prob_bars(classes: list[str], probs: np.ndarray):
    for idx in np.argsort(probs)[::-1]:
        val = float(min(max(probs[idx], 0.0), 1.0))
        st.caption(f"{classes[idx]} — {val * 100:.1f}%")
        st.progress(val)


def extract_local_shap(explainer, X_row: np.ndarray, class_idx: int) -> np.ndarray:
    sv = explainer.shap_values(X_row)
    if isinstance(sv, list):
        return np.asarray(sv[class_idx])[0]
    arr = np.asarray(sv)
    return arr[0, :, class_idx] if arr.ndim == 3 else arr[0]


def clean_feature_name(raw_name: str) -> str:
    return raw_name.replace("num__", "").replace("cat__", "").replace("_", " ")


def style_dark_ax(fig, ax):
    fig.patch.set_facecolor("#171D28")
    ax.set_facecolor("#171D28")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#354156")
    ax.spines["bottom"].set_color("#354156")
    ax.tick_params(colors="#C9D3DF")
    ax.xaxis.label.set_color("#C9D3DF")
    ax.title.set_color("#F3F6FA")


try:
    artifacts = load_or_train_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

summary = artifacts["summary"]
class_names = summary["class_names"]
q1, q2 = summary["price_thresholds_usd"]

with st.sidebar:
    st.markdown("## NYC Airbnb Studio")
    st.caption("Klasifikasi Kategori Harga • FNN & XGBoost + SHAP")
    st.divider()
    nav = st.radio(
        "Workspace",
        [
            "Prediksi & Penjelasan SHAP",
            "Benchmark & Matriks",
            "Peta & Sebaran Data",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Ambang Kelas Harga (USD/malam)**")
    st.caption(f"Budget: ≤ ${q1:.0f}")
    st.caption(f"Mid-Range: ${q1:.0f} – ${q2:.0f}")
    st.caption(f"Premium: > ${q2:.0f}")
    st.divider()
    st.caption(f"Dataset: {summary['clean_shape']['rows']:,} baris bersih")
    if st.button("Latih Ulang Artefak", use_container_width=True):
        for f in ART_DIR.glob("*"):
            f.unlink(missing_ok=True)
        st.cache_resource.clear()
        st.rerun()

st.markdown(
    f"""
    <div class="top-strip">
        <div>
            <div class="kicker">Workspace · {nav}</div>
            <h1>Klasifikasi Kategori Harga Penginapan Airbnb New York</h1>
            <p class="sub">Memprediksi kelas <b>Budget</b>, <b>Mid-Range</b>, dan <b>Premium</b> dengan Feedforward Neural Network, XGBoost, dan SHAP.</p>
        </div>
    </div>
    <div class="kpi-grid">
        <div class="kpi-box"><div class="label">FNN Accuracy</div><div class="val">{summary['fnn_metrics']['accuracy']*100:.2f}%</div></div>
        <div class="kpi-box"><div class="label">XGBoost Accuracy</div><div class="val">{summary['xgb_metrics']['accuracy']*100:.2f}%</div></div>
        <div class="kpi-box"><div class="label">XGB Macro F1</div><div class="val">{summary['xgb_metrics']['f1_macro']:.3f}</div></div>
        <div class="kpi-box"><div class="label">Fitur Aktif</div><div class="val">{len(summary['num_features'])+len(summary['cat_features'])}</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# MODE 1: SPLIT WORKSPACE (KONTROL KIRI, HASIL + SHAP KANAN)
# ==========================================================
if nav == "Prediksi & Penjelasan SHAP":
    left_ctrl, right_out = st.columns([1.05, 1.35], gap="large")

    with left_ctrl:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Parameter Input")
        p1, p2, p3 = st.columns(3)
        if p1.button("Manhattan", use_container_width=True):
            st.session_state["preset_row"] = {
                "neighbourhood group": "Manhattan",
                "room type": "Entire home/apt",
                "instant_bookable": "True",
                "cancellation_policy": "moderate",
                "host_identity_verified": "verified",
                "lat": 40.7580,
                "long": -73.9855,
                "Construction year": 2016.0,
                "service fee": 195.0,
                "minimum nights": 2.0,
                "number of reviews": 45.0,
                "reviews per month": 2.1,
                "review rate number": 5.0,
                "calculated host listings count": 2.0,
                "availability 365": 210.0,
                "_true_label": None,
            }
        if p2.button("Brooklyn", use_container_width=True):
            st.session_state["preset_row"] = {
                "neighbourhood group": "Brooklyn",
                "room type": "Private room",
                "instant_bookable": "False",
                "cancellation_policy": "flexible",
                "host_identity_verified": "verified",
                "lat": 40.6782,
                "long": -73.9442,
                "Construction year": 2008.0,
                "service fee": 45.0,
                "minimum nights": 3.0,
                "number of reviews": 18.0,
                "reviews per month": 0.9,
                "review rate number": 4.0,
                "calculated host listings count": 1.0,
                "availability 365": 90.0,
                "_true_label": None,
            }
        if p3.button("Acak CSV", use_container_width=True):
            row = artifacts["eda_df"].sample(1).iloc[0]
            preset = {c: row[c] for c in summary["num_features"] + summary["cat_features"]}
            preset["_true_label"] = f"{row['price_category']} (${row['price']:.0f}/malam)"
            st.session_state["preset_row"] = preset

        preset_row = st.session_state.get("preset_row", {})
        input_data = {}

        for col in summary["cat_features"]:
            label, help_txt = FEATURE_LABELS.get(col, (col, ""))
            opts = summary["cat_options"][col]
            cur = str(preset_row.get(col, opts[0]))
            if cur not in opts:
                cur = opts[0]
            input_data[col] = st.selectbox(label, opts, index=opts.index(cur), help=help_txt)

        num_grid = st.columns(2)
        for idx, col in enumerate(summary["num_features"]):
            label, help_txt = FEATURE_LABELS.get(col, (col, ""))
            med = summary["num_stats"][col]["median"]
            raw = preset_row.get(col, med)
            val = float(med if pd.isna(raw) else raw)
            with num_grid[idx % 2]:
                input_data[col] = st.number_input(
                    label,
                    value=val,
                    help=help_txt,
                    format="%.4f" if col in ("lat", "long") else "%.2f",
                )

        run_pred = st.button("Hitung Prediksi & SHAP", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_out:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Lokasi Koordinat")
        st.map(
            pd.DataFrame({"lat": [input_data["lat"]], "lon": [input_data["long"]]}),
            zoom=11,
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if run_pred or "last_pred_input" in st.session_state:
            if run_pred:
                st.session_state["last_pred_input"] = input_data
                st.session_state["last_true_label"] = preset_row.get("_true_label")

            active_input = st.session_state["last_pred_input"]
            X_proc = artifacts["preprocessor"].transform(pd.DataFrame([active_input])).astype(np.float32)

            fnn_probs = artifacts["fnn"].predict(X_proc, verbose=0)[0]
            fnn_idx = int(np.argmax(fnn_probs))
            fnn_label = class_names[fnn_idx]

            xgb_probs = artifacts["xgb"].predict_proba(X_proc)[0]
            xgb_idx = int(np.argmax(xgb_probs))
            xgb_label = class_names[xgb_idx]

            if st.session_state.get("last_true_label"):
                st.info(f"Label asli sampel: **{st.session_state['last_true_label']}**")

            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.markdown('<div class="panel panel-navy">', unsafe_allow_html=True)
                st.caption("Feedforward Neural Network")
                render_badge(fnn_label)
                render_prob_bars(class_names, fnn_probs)
                st.markdown("</div>", unsafe_allow_html=True)

            with m_col2:
                st.markdown('<div class="panel panel-accent">', unsafe_allow_html=True)
                st.caption("XGBoost Classifier")
                render_badge(xgb_label)
                render_prob_bars(class_names, xgb_probs)
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"#### Kontribusi Fitur SHAP ({xgb_label})")
            shap_vals = extract_local_shap(artifacts["explainer"], X_proc, xgb_idx)
            feat_names = [clean_feature_name(f) for f in summary["feature_names_encoded"]]
            top_idx = np.argsort(np.abs(shap_vals))[::-1][:10]

            fig, ax = plt.subplots(figsize=(8.2, 3.8))
            style_dark_ax(fig, ax)
            vals_p = shap_vals[top_idx][::-1]
            names_p = [feat_names[i] for i in top_idx][::-1]
            colors = ["#E06D53" if v >= 0 else "#5B8DEF" for v in vals_p]
            ax.barh(names_p, vals_p, color=colors, height=0.62)
            ax.axvline(0, color="#6B7A90", linewidth=1)
            ax.set_xlabel("SHAP Value (Coral = naikkan kelas, Biru = turunkan)")
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)

# ==========================================================
# MODE 2: BENCHMARK & MATRIKS
# ==========================================================
elif nav == "Benchmark & Matriks":
    fnn_m = summary["fnn_metrics"]
    xgb_m = summary["xgb_metrics"]

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### Ringkasan Metrik Evaluasi")
    comp_df = pd.DataFrame(
        [
            {"Model": "FNN", "Accuracy": fnn_m["accuracy"], "Macro F1": fnn_m["f1_macro"], "Precision": fnn_m["precision_macro"], "Recall": fnn_m["recall_macro"]},
            {"Model": "XGBoost", "Accuracy": xgb_m["accuracy"], "Macro F1": xgb_m["f1_macro"], "Precision": xgb_m["precision_macro"], "Recall": xgb_m["recall_macro"]},
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    for col_ui, title, cm, cmap_name in [
        (c1, "Confusion Matrix · FNN", fnn_m["confusion_matrix"], "Blues"),
        (c2, "Confusion Matrix · XGBoost", xgb_m["confusion_matrix"], "OrRd"),
    ]:
        with col_ui:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"#### {title}")
            fig, ax = plt.subplots(figsize=(5, 3.8))
            style_dark_ax(fig, ax)
            sns.heatmap(cm, annot=True, fmt="d", cmap=cmap_name, xticklabels=class_names, yticklabels=class_names, cbar=False, ax=ax)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)

    hist = summary["fnn_history"]
    if hist["accuracy"]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Kurva Akurasi FNN")
        st.line_chart(pd.DataFrame({"Train": hist["accuracy"], "Validation": hist["val_accuracy"]}), color=["#5B8DEF", "#E06D53"])
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### Global SHAP Importance")
    X_shap = artifacts["shap_sample"]["X_sample"]
    sv_g = artifacts["explainer"].shap_values(X_shap)
    if isinstance(sv_g, list):
        mean_abs = np.mean([np.mean(np.abs(s), axis=0) for s in sv_g], axis=0)
    else:
        arr_g = np.asarray(sv_g)
        mean_abs = np.mean(np.abs(arr_g), axis=(0, 2)) if arr_g.ndim == 3 else np.mean(np.abs(arr_g), axis=0)
    feat_g = [clean_feature_name(f) for f in artifacts["shap_sample"]["feature_names"]]
    top_g = np.argsort(mean_abs)[::-1][:12]
    fig_g, ax_g = plt.subplots(figsize=(8.6, 4.0))
    style_dark_ax(fig_g, ax_g)
    ax_g.barh([feat_g[i] for i in top_g][::-1], mean_abs[top_g][::-1], color="#E06D53", height=0.62)
    ax_g.set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    st.pyplot(fig_g)
    st.markdown("</div>", unsafe_allow_html=True)

# ==========================================================
# MODE 3: PETA & SEBARAN DATA
# ==========================================================
else:
    eda_df = artifacts["eda_df"].copy()
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    boroughs = sorted(eda_df["neighbourhood group"].dropna().unique().tolist())
    rooms = sorted(eda_df["room type"].dropna().unique().tolist())
    sel_b = f1.multiselect("Wilayah", boroughs, default=boroughs)
    sel_r = f2.multiselect("Tipe Kamar", rooms, default=rooms)
    p_min, p_max = int(eda_df["price"].min()), int(eda_df["price"].max())
    rng = f3.slider("Rentang Harga (USD)", p_min, p_max, (p_min, p_max))

    filtered = eda_df[
        eda_df["neighbourhood group"].isin(sel_b)
        & eda_df["room type"].isin(sel_r)
        & (eda_df["price"].between(rng[0], rng[1]))
    ]
    st.map(filtered[["lat", "long"]].dropna().rename(columns={"long": "lon"}), zoom=10, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Distribusi Kategori")
        st.bar_chart(filtered["price_category"].value_counts(), color="#5B8DEF")
        st.markdown("</div>", unsafe_allow_html=True)
    with g2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Rata-rata Harga per Wilayah")
        st.bar_chart(filtered.groupby("neighbourhood group")["price"].mean().sort_values(ascending=False), color="#E06D53")
        st.markdown("</div>", unsafe_allow_html=True)