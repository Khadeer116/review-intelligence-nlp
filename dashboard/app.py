import os
import sys
import time
import socket
import subprocess
import requests
import streamlit as st
import pandas as pd
import numpy as np
import streamlit.components.v1 as components
from src.features.nlp_pipeline import pipeline

API_URL = "http://127.0.0.1:8000"
PROMETHEUS_URL = "http://127.0.0.1:9090"
GRAFANA_URL = "http://127.0.0.1:3000"
MLFLOW_URL = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT_URL = f"{MLFLOW_URL}/#/experiments/1"
MLFLOW_MODELS_URL = f"{MLFLOW_URL}/#/models"
MAX_BATCH_SIZE = 500

st.set_page_config(
    page_title="ReviewIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #f5f7fc 0%, #edf2fb 100%); }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1350px; }
[data-testid="stSidebar"] { background: #111827; }
[data-testid="stSidebar"] * { color: #f3f4f6; }
[data-testid="stSidebar"] a {
    color: #60a5fa !important;
    text-decoration: underline !important;
    font-size: 14px;
    font-weight: 500;
    line-height: 1.8;
}
[data-testid="stSidebar"] a:hover {
    color: #93c5fd !important;
    text-decoration: none !important;
}
.hero { background: linear-gradient(120deg, #172554, #3730a3, #4f46e5); padding: 32px; border-radius: 22px; color: white; margin-bottom: 25px; }
.hero h1 { color: white; font-size: 36px; margin-bottom: 8px; }
.hero p { color: #e0e7ff; font-size: 16px; margin-bottom: 0; }
.metric-card { background: white; padding: 20px; border-radius: 16px; border: 1px solid #e2e8f0; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04); }
.metric-label { color: #64748b; font-size: 14px; font-weight: 600; }
.metric-value { font-size: 28px; font-weight: 750; margin-top: 7px; }
.positive { color: #059669; }
.negative { color: #dc2626; }
.neutral { color: #d97706; }
.small-note { color: #64748b; font-size: 13px; }
.stButton > button, .stDownloadButton > button, .stLinkButton > a { border-radius: 10px; min-height: 44px; font-weight: 650; }
div[data-testid="stTextArea"] textarea { border-radius: 12px; }
.section-anchor { scroll-margin-top: 2rem; }
.status-pill { display: inline-block; padding: 4px 12px; border-radius: 16px; font-size: 13px; font-weight: 600; }
.status-online { background: #dcfce7; color: #15803d; }
.status-offline { background: #fee2e2; color: #b91c1c; }
.status-warning { background: #fef3c7; color: #b45309; }
</style>
""", unsafe_allow_html=True)


def check_port_open(host, port, timeout=0.5):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            return sock.connect_ex((host, port)) == 0
    except Exception:
        return False


def check_url(url, timeout=2):
    try:
        response = requests.get(url, timeout=timeout)
        return response.status_code < 500
    except requests.RequestException:
        return False


def ensure_mlflow_running():
    if check_port_open("127.0.0.1", 5000):
        return True
    try:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        py_exec = sys.executable
        conda_py = r"C:\Users\khade\.conda\envs\review-mlops\python.exe"
        if os.path.exists(conda_py):
            py_exec = conda_py
        cmd = [
            py_exec, "-m", "mlflow", "ui",
            "--backend-store-uri", "sqlite:///mlflow.db",
            "--port", "5000",
            "--host", "127.0.0.1"
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.Popen(
            cmd,
            cwd=base_dir,
            creationflags=flags,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        return True
    except Exception:
        return False


# Automatically launch MLflow in background if not already running
ensure_mlflow_running()


def check_api_health():
    try:
        start_t = time.time()
        response = requests.get(f"{API_URL}/health", timeout=2)
        latency = round((time.time() - start_t) * 1000, 1)
        response.raise_for_status()
        data = response.json()
        data["latency_ms"] = latency
        return data.get("status") == "healthy", data
    except (requests.RequestException, ValueError):
        return False, {}


@st.cache_data
def load_benchmark_data():
    csv_path = "artifacts/aspect_analysis.csv"
    if os.path.exists(csv_path):
        try:
            return pd.read_csv(csv_path)
        except Exception:
            return None
    return None


@st.cache_data
def load_model_comparison():
    csv_path = "artifacts/model_comparison.csv"
    if os.path.exists(csv_path):
        try:
            return pd.read_csv(csv_path)
        except Exception:
            return None
    return None


@st.cache_data(ttl=5)
def load_mlflow_runs():
    try:
        import sqlite3
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        db_path = os.path.join(base_dir, "mlflow.db")
        if not os.path.exists(db_path):
            return None
        conn = sqlite3.connect(db_path)
        query = """
        SELECT 
            r.name AS [Run Name],
            SUBSTR(r.run_uuid, 1, 8) AS [Run ID],
            MAX(CASE WHEN p.key = 'model' THEN p.value END) AS [Model],
            MAX(CASE WHEN m.key = 'accuracy' THEN ROUND(m.value, 4) END) AS [Accuracy],
            MAX(CASE WHEN m.key = 'macro_f1' THEN ROUND(m.value, 4) END) AS [Macro F1],
            r.status AS [Status],
            datetime(r.start_time / 1000, 'unixepoch', 'localtime') AS [Logged At]
        FROM runs r
        LEFT JOIN metrics m ON r.run_uuid = m.run_uuid
        LEFT JOIN params p ON r.run_uuid = p.run_uuid
        WHERE r.lifecycle_stage = 'active' AND r.experiment_id = 1
        GROUP BY r.run_uuid
        ORDER BY r.start_time DESC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df if not df.empty else None
    except Exception:
        return None


api_online, health_data = check_api_health()
prometheus_online = check_url(f"{PROMETHEUS_URL}/-/healthy", timeout=1)
grafana_online = check_url(f"{GRAFANA_URL}/api/health", timeout=1)
mlflow_online = check_port_open("127.0.0.1", 5000) or check_url(f"{MLFLOW_URL}/#", timeout=1)

# Sidebar navigation & links
with st.sidebar:
    st.markdown("## 📊 ReviewIQ")
    st.caption("CUSTOMER INTELLIGENCE")
    st.divider()

    st.markdown("### 🧭 Dashboard View")
    view_mode = st.radio(
        "Select Page View:",
        [
            "📊 Full Dashboard",
            "🔬 NLP Techniques Explorer",
            "📝 Single Review Analysis",
            "📂 Batch (Multi-CSV) Analysis",
            "📈 Sentiment Insights",
            "🩺 Service Monitoring & MLflow"
        ],
        index=0,
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("### 📑 Quick Sections")
    st.markdown("- [🔬 NLP Techniques Explorer](#nlp-techniques-explorer)")
    st.markdown("- [📝 Single Review Analysis](#single-review-analysis)")
    st.markdown("- [📂 Batch (Multi-CSV) Analysis](#batch-review-analysis)")
    st.markdown("- [📈 Sentiment Insights](#sentiment-insights)")
    st.markdown("- [🩺 Service Monitoring & MLflow](#service-monitoring)")

    st.divider()
    st.markdown("### 🔗 Monitoring Services")
    st.markdown(f"- [FastAPI Swagger Docs]({API_URL}/docs)")
    st.markdown(f"- [Prometheus UI]({PROMETHEUS_URL})")
    st.markdown(f"- [Grafana Dashboard]({GRAFANA_URL})")
    st.markdown(f"- [MLflow Tracking UI]({MLFLOW_EXPERIMENT_URL})")

    st.divider()
    st.markdown("### ℹ️ Architecture Stack")
    st.write("• **NLP**: spaCy · NLTK · TF-IDF")
    st.write("• **Machine Learning**: Supervised Sentiment")
    st.write("• **ABSA**: Clause Aspect Extraction")
    st.write("• **MLOps**: MLflow · Docker · Prometheus · Grafana")

# Hero Banner
st.markdown("""
<div class="hero">
    <h1>Customer Review Intelligence System</h1>
    <p>Unified NLP Pipeline · Aspect-Based Sentiment Analysis · Supervised Machine Learning · Full MLOps</p>
</div>
""", unsafe_allow_html=True)


def render_system_status():
    st.markdown('<div id="system-status" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### 🩺 System Status")
    col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 1])

    with col1:
        if api_online:
            st.success("API: Connected")
        else:
            st.error("API: Offline")

    with col2:
        if prometheus_online:
            st.success("Prometheus: Connected")
        else:
            st.error("Prometheus: Offline")

    with col3:
        if grafana_online:
            st.success("Grafana: Connected")
        else:
            st.warning("Grafana: Starting / Offline")

    with col4:
        if mlflow_online:
            st.success("MLflow: Connected")
        else:
            st.warning("MLflow: Starting...")

    with col5:
        if st.button("🔄 Refresh Status", use_container_width=True):
            st.rerun()

    if not api_online:
        st.info("💡 Note: Docker containers (FastAPI, Prometheus, Grafana) can be started with `docker compose up -d`. The local NLP engine is fully active and ready.")


def render_nlp_explorer():
    st.markdown('<div id="nlp-techniques-explorer" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### 🔬 NLP Techniques Explorer")
    st.markdown('<p class="small-note">Breakdown of the 5 foundational NLP techniques transforming raw text into structured intelligence.</p>', unsafe_allow_html=True)

    quick_cols = st.columns(3)
    sample_text = ""
    with quick_cols[0]:
        if st.button("💡 Sample 1: Headphones Review", key="nlp_sample1", use_container_width=True):
            sample_text = "The sound quality is fantastic and noise cancelling works, but the price is too high and battery drains fast."
    with quick_cols[1]:
        if st.button("💡 Sample 2: Delivery & Packaging", key="nlp_sample2", use_container_width=True):
            sample_text = "The product arrived late in damaged packaging, but customer service was very responsive and helpful."
    with quick_cols[2]:
        if st.button("💡 Sample 3: Build & Comfort", key="nlp_sample3", use_container_width=True):
            sample_text = "The materials are cheap and uncomfortable to wear for long hours, definitely not worth the money."

    input_text = st.text_area(
        "Enter custom review for NLP stage breakdown:",
        value=sample_text if sample_text else "The sound quality is fantastic, but the price is too high and battery drains fast.",
        height=90,
        key="nlp_explorer_input"
    )

    if input_text.strip():
        analysis = pipeline.full_nlp_analysis(input_text.strip())

        # Clean top summary metrics
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sentences Detected", len(analysis["sentences"]))
        m2.metric("Extracted Lemmas", len(analysis["lemmatized_tokens"]))
        m3.metric("Aspects Identified", len(analysis["aspects"]))
        ml_label = analysis["ml_sentiment"]["sentiment"]
        m4.metric("Predicted Sentiment", ml_label)

        st.write("")
        tab_nltk, tab_spacy, tab_tfidf, tab_ml, tab_aspects = st.tabs([
            "1. NLTK (Tokenize & Stem)",
            "2. spaCy (Lemmatization)",
            "3. TF-IDF (Feature Extraction)",
            "4. Machine Learning (Classifier)",
            "5. Aspect-Based Analysis"
        ])

        with tab_nltk:
            st.markdown("#### 1. NLTK Processing: Tokenization & Normalization")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("##### ✂️ Sentence Segmentation")
                for idx, s in enumerate(analysis["sentences"], 1):
                    st.write(f"*{idx}.* {s}")
                st.caption(f"Total segmented word tokens: {len(analysis['tokens'])}")

            with c2:
                st.markdown("##### 🛑 Stop-Word Filtering & Stemming")
                st.write("• **Preserved Negations**: Critical sentiment words (*not, no, never, don't, cannot*) are strictly retained.")
                st.write("• **Porter Stemming**: Suffixes are stripped to map inflected forms to root stems.")
                st.caption(f"Filtered vocabulary size: {len(analysis['filtered_tokens'])} tokens")

        with tab_spacy:
            st.markdown("#### 2. spaCy: Contextual Lemmatization & POS Tagging")
            st.markdown("<p class='small-note'>Unlike heuristic stemming, spaCy uses morphological rules and dictionary lookup to obtain canonical base forms.</p>", unsafe_allow_html=True)

            comp_records = []
            for item in analysis["lemmatized_tokens"]:
                tok = item["token"]
                stem = pipeline.stem_tokens([tok])[0] if pipeline.stemmer else tok.lower()
                comp_records.append({
                    "Original Token": tok,
                    "Stem (NLTK)": stem,
                    "Lemma (spaCy)": item["lemma"],
                    "POS Tag": item.get("pos", "WORD")
                })
            comp_df = pd.DataFrame(comp_records)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

        with tab_tfidf:
            st.markdown("#### 3. TF-IDF: Numerical Feature Representation")
            st.markdown("<p class='small-note'>TF-IDF converts text into sparse numerical vectors, weighting terms by frequency and corpus distinctiveness.</p>", unsafe_allow_html=True)

            features = analysis["tfidf_features"]
            if features:
                f_df = pd.DataFrame(features)
                chart_col, table_col = st.columns([3, 2])
                with chart_col:
                    st.markdown("##### Top Feature Weights for this Review")
                    st.bar_chart(f_df.set_index("feature")["weight"], height=260)
                with table_col:
                    st.markdown("##### Weight Summary")
                    st.dataframe(f_df, use_container_width=True, hide_index=True)
            else:
                st.info("TF-IDF features are extracted from the 20,000-vocabulary vectorizer.")

        with tab_ml:
            st.markdown("#### 4. Machine Learning Sentiment Classifier")
            ml = analysis["ml_sentiment"]
            score = ml.get("score", 0)
            sentiment = ml.get("sentiment", "Neutral")
            conf = ml.get("confidence")
            model_name = ml.get("model_used", "Scikit-Learn Pipeline")

            col_pred1, col_pred2 = st.columns([1, 1])
            with col_pred1:
                st.markdown("##### Supervised Model Prediction")
                color_class = "positive" if sentiment == "Positive" else ("negative" if sentiment == "Negative" else "neutral")
                st.markdown(f'<div class="metric-card"><div class="metric-label">Predicted Class</div><div class="metric-value {color_class}">{sentiment} ({score})</div></div>', unsafe_allow_html=True)
                st.caption(f"Model: `{model_name}`" + (f" | Confidence: `{conf*100:.1f}%`" if conf else ""))

            with col_pred2:
                st.markdown("##### Model Architecture")
                st.write("• **Pipeline**: TF-IDF Unigrams + Bigrams (20k features)")
                st.write("• **Supervised Classifier**: Logistic Regression / LinearSVC")
                st.write("• **Multi-Class Target**: Positive, Neutral, Negative")

        with tab_aspects:
            st.markdown("#### 5. Aspect-Based Sentiment Analysis (ABSA)")
            aspects = analysis["aspects"]
            if aspects:
                asp_df = pd.DataFrame(aspects).rename(columns={"aspect": "Aspect", "sentiment": "Sentiment", "sentence": "Context Clause"})
                st.dataframe(asp_df, use_container_width=True, hide_index=True)

                c_left, c_right = st.columns([1, 1])
                with c_left:
                    st.markdown("##### Aspects Frequency")
                    st.bar_chart(asp_df["Aspect"].value_counts())
                with c_right:
                    st.markdown("##### Aspect Sentiment Breakdown")
                    st.bar_chart(asp_df["Sentiment"].value_counts())
            else:
                st.info("No specific product aspects (e.g. price, quality, sound, battery) were detected in this review.")


def render_single_review():
    st.markdown('<div id="single-review-analysis" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### 📝 Single Review Analysis")
    st.markdown('<p class="small-note">Analyze review text with combined aspect detection and supervised ML sentiment predictions.</p>', unsafe_allow_html=True)

    quick_col1, quick_col2, quick_col3 = st.columns(3)
    sample_text = ""
    with quick_col1:
        if st.button("💡 Sample: Sound & Disconnect", use_container_width=True):
            sample_text = "The headphones have clear sound but keep disconnecting."
    with quick_col2:
        if st.button("💡 Sample: Price & Quality", use_container_width=True):
            sample_text = "The price is reasonable and the quality is excellent."
    with quick_col3:
        if st.button("💡 Sample: Battery Life", use_container_width=True):
            sample_text = "The battery life is terrible and the delivery was slow."

    default_value = sample_text if sample_text else st.session_state.get("single_review_text", "")
    review = st.text_area(
        "Customer review",
        value=default_value,
        placeholder="Example: The headphones have clear sound but keep disconnecting.",
        height=110,
        label_visibility="collapsed",
        key="single_review_input"
    )

    if st.button("🔍 Analyze Review", type="primary", use_container_width=True, key="analyze_single"):
        if not review.strip():
            st.warning("Please enter a customer review first.")
        else:
            with st.spinner("Analyzing customer feedback..."):
                analysis = pipeline.full_nlp_analysis(review.strip())
                st.session_state["review_result"] = {
                    "review": review.strip(),
                    "aspects": analysis.get("aspects", []),
                    "ml_sentiment": analysis.get("ml_sentiment", {})
                }

    if "review_result" in st.session_state:
        result = st.session_state["review_result"]
        aspects = result["aspects"]
        ml_sent = result.get("ml_sentiment", {})

        st.markdown("#### 📋 Analysis Results")
        st.markdown(f"> {result['review']}")

        col_ml, col_asp = st.columns(2)
        sentiment_label = ml_sent.get("sentiment", "Neutral")
        color_class = "positive" if sentiment_label == "Positive" else ("negative" if sentiment_label == "Negative" else "neutral")

        with col_ml:
            conf_str = f" ({ml_sent['confidence']*100:.1f}% confidence)" if ml_sent.get("confidence") else ""
            st.markdown(f'<div class="metric-card"><div class="metric-label">🤖 Predicted Sentiment</div><div class="metric-value {color_class}">{sentiment_label}</div><div class="small-note">Model: {ml_sent.get("model_used", "Supervised ML")}{conf_str}</div></div>', unsafe_allow_html=True)
        with col_asp:
            st.markdown(f'<div class="metric-card"><div class="metric-label">🔍 Aspects Detected</div><div class="metric-value">{len(aspects)}</div><div class="small-note">Granular topic polarities extracted</div></div>', unsafe_allow_html=True)

        st.write("")
        if not aspects:
            st.info("No recognizable product aspects were detected in this review.")
        else:
            df = pd.DataFrame(aspects).rename(columns={"aspect": "Aspect", "sentiment": "Sentiment", "sentence": "Review Clause"})
            left, right = st.columns([3, 2])
            with left:
                st.markdown("##### 📑 Aspect-Level Findings")
                st.dataframe(df, use_container_width=True, hide_index=True)
            with right:
                st.markdown("##### 📊 Aspect Sentiment Distribution")
                chart_data = df["Sentiment"].value_counts().reindex(["Positive", "Negative", "Neutral"], fill_value=0)
                st.bar_chart(chart_data, height=240)


def render_batch_review():
    st.markdown('<div id="batch-review-analysis" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### 📂 Batch Review Analysis (Multi-CSV)")
    st.markdown('<p class="small-note">Upload one or multiple CSV files containing a column named <code>review</code> or <code>comments</code>.</p>', unsafe_allow_html=True)

    col_dl, col_load = st.columns([1, 1])
    sample_file_path = "dashboard/sample_reviews.csv"
    if os.path.exists(sample_file_path):
        with open(sample_file_path, "rb") as f:
            col_dl.download_button(
                "📥 Download Sample CSV Template",
                data=f.read(),
                file_name="sample_reviews.csv",
                mime="text/csv",
                use_container_width=True
            )
        if col_load.button("📋 Load Sample Reviews from Disk", use_container_width=True):
            st.session_state["loaded_sample_df"] = pd.read_csv(sample_file_path)
            st.success("Loaded sample reviews! Click 'Analyze All Reviews' below to run batch analysis.")

    uploaded_files = st.file_uploader(
        "Upload customer reviews CSV (supports multiple CSV files)",
        type=["csv"],
        accept_multiple_files=True,
        key="batch_review_files"
    )

    batch_df = None
    if uploaded_files:
        dfs = []
        for uf in uploaded_files:
            try:
                curr_df = pd.read_csv(uf)
                target_col = "review" if "review" in curr_df.columns else ("comments" if "comments" in curr_df.columns else None)
                if target_col:
                    curr_df = curr_df.dropna(subset=[target_col]).copy()
                    curr_df["review"] = curr_df[target_col].astype(str).str.strip()
                    curr_df = curr_df[curr_df["review"] != ""]
                    curr_df["source_file"] = uf.name
                    dfs.append(curr_df)
                else:
                    st.warning(f"File '{uf.name}' has no 'review' or 'comments' column and was skipped.")
            except Exception as e:
                st.error(f"Error reading {uf.name}: {e}")
        if dfs:
            batch_df = pd.concat(dfs, ignore_index=True)
            st.info(f"Loaded {len(batch_df)} total review(s) across {len(dfs)} file(s).")
    elif "loaded_sample_df" in st.session_state:
        batch_df = st.session_state["loaded_sample_df"].copy()
        if "review" not in batch_df.columns and "comments" in batch_df.columns:
            batch_df["review"] = batch_df["comments"]
        batch_df["source_file"] = "sample_reviews.csv"

    if batch_df is not None and not batch_df.empty:
        if len(batch_df) > MAX_BATCH_SIZE:
            st.warning(f"Please limit batch analysis to {MAX_BATCH_SIZE} reviews at a time.")
        else:
            st.write(f"**Total valid reviews to process:** {len(batch_df)}")
            if st.button("🚀 Analyze All Reviews with Full NLP Pipeline", type="primary", use_container_width=True, key="analyze_batch"):
                records = []
                progress = st.progress(0)
                status = st.empty()
                total = len(batch_df)

                for index, row in enumerate(batch_df.to_dict(orient="records"), start=1):
                    review_text = row["review"]
                    src = row.get("source_file", "upload")
                    status.write(f"Processing NLP pipeline for review {index} of {total}...")

                    analysis = pipeline.full_nlp_analysis(review_text)
                    aspects = analysis.get("aspects", [])
                    ml_sent = analysis.get("ml_sentiment", {}).get("sentiment", "Neutral")

                    if aspects:
                        for item in aspects:
                            records.append({
                                "source_file": src,
                                "review": review_text,
                                "overall_sentiment": ml_sent,
                                "aspect": item.get("aspect", ""),
                                "aspect_sentiment": item.get("sentiment", ""),
                                "aspect_sentence": item.get("sentence", "")
                            })
                    else:
                        records.append({
                            "source_file": src,
                            "review": review_text,
                            "overall_sentiment": ml_sent,
                            "aspect": "None",
                            "aspect_sentiment": "No aspect detected",
                            "aspect_sentence": ""
                        })
                    progress.progress(index / total)

                status.empty()
                progress.empty()
                st.session_state["batch_results"] = pd.DataFrame(records)
                st.session_state["batch_summary"] = {"total": total, "aspect_records": len(records)}
                st.success("Batch review analysis completed successfully!")

    if "batch_results" in st.session_state:
        results_df = st.session_state["batch_results"]
        summary = st.session_state["batch_summary"]
        st.markdown("#### 📊 Batch Analysis Results & Visualizations")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Reviews Processed", summary["total"])
        c2.metric("Aspect Instances Extracted", summary["aspect_records"])
        c3.metric("Unique Aspects Detected", results_df[results_df["aspect"] != "None"]["aspect"].nunique())

        st.dataframe(results_df, use_container_width=True, hide_index=True)

        valid_df = results_df[results_df["aspect_sentiment"].isin(["Positive", "Negative", "Neutral"])]
        if not valid_df.empty:
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("##### 📈 Aspect Frequency Distribution")
                st.bar_chart(valid_df["aspect"].value_counts().head(10))
            with g2:
                st.markdown("##### 🎯 Overall Sentiment Breakdown")
                st.bar_chart(valid_df["aspect_sentiment"].value_counts())

            st.markdown("##### 📊 Aspect vs. Sentiment Cross-Tabulation")
            cross_tab = pd.crosstab(valid_df["aspect"], valid_df["aspect_sentiment"])
            st.bar_chart(cross_tab)

        csv_data = results_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Download Results as CSV", data=csv_data, file_name="review_analysis_results.csv", mime="text/csv", use_container_width=True)


def render_sentiment_insights():
    st.markdown('<div id="sentiment-insights" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### 📈 Sentiment Insights & Visualizations")
    st.markdown('<p class="small-note">Explore aspect-level sentiment breakdown from current analyses and the benchmark dataset.</p>', unsafe_allow_html=True)

    benchmark_df = load_benchmark_data()
    tab_session, tab_benchmark = st.tabs(["📊 Current Session Insights", "📚 Benchmark Dataset Analysis"])

    with tab_session:
        if "batch_results" in st.session_state:
            df = st.session_state["batch_results"]
            valid_df = df[df["aspect_sentiment"].isin(["Positive", "Negative", "Neutral"])]
            if not valid_df.empty:
                st.write(f"**Analyzing {len(valid_df)} aspect mention(s) from current session:**")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("##### Sentiment Distribution")
                    st.bar_chart(valid_df["aspect_sentiment"].value_counts())
                with c2:
                    st.markdown("##### Top Aspects Discussed")
                    st.bar_chart(valid_df["aspect"].value_counts().head(8))

                st.markdown("##### Stacked Sentiment per Aspect")
                ct = pd.crosstab(valid_df["aspect"], valid_df["aspect_sentiment"])
                st.bar_chart(ct)
        elif "review_result" in st.session_state:
            res = st.session_state["review_result"]
            st.info(f"Single review analyzed with {len(res.get('aspects', []))} aspect(s).")
        else:
            st.info("No reviews analyzed in this session yet. Run a Single Review or Batch Review analysis to see live session graphs!")

    with tab_benchmark:
        if benchmark_df is not None and not benchmark_df.empty:
            st.markdown(f"**Benchmark Dataset:** `{len(benchmark_df):,}` annotated review aspect records loaded from `artifacts/aspect_analysis.csv`.")
            m1, m2, m3, m4 = st.columns(4)
            pos_count = int((benchmark_df["aspect_sentiment"] == "Positive").sum())
            neg_count = int((benchmark_df["aspect_sentiment"] == "Negative").sum())
            neu_count = int((benchmark_df["aspect_sentiment"] == "Neutral").sum())
            total_aspects = len(benchmark_df["aspect"].dropna().unique())

            m1.metric("Total Records", f"{len(benchmark_df):,}")
            m2.metric("Unique Aspects", total_aspects)
            m3.metric("Positive Aspects", f"{pos_count:,}")
            m4.metric("Negative Aspects", f"{neg_count:,}")

            col_a, col_b = st.columns([1, 1])
            with col_a:
                st.markdown("##### Benchmark Aspect Frequencies")
                st.bar_chart(benchmark_df["aspect"].value_counts().head(10))
            with col_b:
                st.markdown("##### Overall Sentiment Distribution")
                st.bar_chart(benchmark_df["aspect_sentiment"].value_counts())

            st.markdown("##### Aspect Breakdown Cross-Tabulation")
            cross_b = pd.crosstab(benchmark_df["aspect"], benchmark_df["aspect_sentiment"])
            st.bar_chart(cross_b)
        else:
            st.info("Benchmark data file `artifacts/aspect_analysis.csv` not found.")


def render_service_monitoring():
    st.markdown('<div id="service-monitoring" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### 🩺 Service Monitoring & MLOps Infrastructure")
    st.markdown('<p class="small-note">Live health status, MLflow tracking, Prometheus metrics, and Grafana telemetry dashboards.</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("#### FastAPI Backend")
        st.write(f"**URL:** `{API_URL}`")
        if api_online:
            st.success("● Service Online & Healthy")
        else:
            st.error("● Service Offline")
        st.link_button("📖 Open API Swagger Docs", f"{API_URL}/docs", use_container_width=True)

    with col2:
        st.markdown("#### Prometheus Monitoring")
        st.write(f"**URL:** `{PROMETHEUS_URL}`")
        if prometheus_online:
            st.success("● Metrics Scraper Online")
        else:
            st.error("● Prometheus Offline")
        st.link_button("📊 Open Prometheus Dashboard", PROMETHEUS_URL, use_container_width=True)

    with col3:
        st.markdown("#### Grafana Telemetry")
        st.write(f"**URL:** `{GRAFANA_URL}`")
        if grafana_online:
            st.success("● Grafana Dashboard Online")
        else:
            st.warning("● Grafana Starting / Offline")
        st.link_button("📈 Open Grafana Dashboard", GRAFANA_URL, use_container_width=True)

    with col4:
        st.markdown("#### MLflow Tracking")
        st.write(f"**URL:** `{MLFLOW_URL}`")
        if mlflow_online:
            st.success("● MLflow Server Online")
        else:
            st.warning("● Starting MLflow Server...")
        st.link_button("🧪 Open MLflow Tracking UI", MLFLOW_EXPERIMENT_URL, use_container_width=True)

    st.write("")
    st.markdown("---")

    tab_grafana, tab_mlflow, tab_prometheus = st.tabs([
        "📈 Grafana Dashboard",
        "🧪 MLflow Model Registry",
        "📊 Prometheus Observability"
    ])

    with tab_grafana:
        g_head1, g_head2 = st.columns([3, 1])
        with g_head1:
            st.markdown("##### Grafana Real-Time Observability")
            st.caption(f"Grafana service running on port 3000 ({GRAFANA_URL}).")
        with g_head2:
            st.link_button("🚀 Open Grafana in Full Tab", GRAFANA_URL, type="primary", use_container_width=True)

        if grafana_online:
            components.html(
                f"""
                <div style="border-radius: 12px; overflow: hidden; border: 1px solid #cbd5e1; box-shadow: 0 4px 12px rgba(0,0,0,0.05);">
                    <iframe src="{GRAFANA_URL}" width="100%" height="520" frameborder="0"></iframe>
                </div>
                """,
                height=540
            )
        else:
            st.info("⏳ **Grafana is initializing in Docker**: Grafana takes about 15–20 seconds to boot on first launch. If Docker Desktop is running, you can click **Open Grafana in Full Tab** above once ready.")

    with tab_mlflow:
        m_head1, m_head2, m_head3 = st.columns([2, 1, 1])
        with m_head1:
            st.markdown("##### MLflow Tracking Server & Model Experiments")
            st.caption(f"Connected to backend tracking database `mlflow.db` on port 5000 ({MLFLOW_URL}).")
        with m_head2:
            st.link_button("🧪 Open Experiment Runs", MLFLOW_EXPERIMENT_URL, type="primary", use_container_width=True)
        with m_head3:
            st.link_button("📦 Model Registry", MLFLOW_MODELS_URL, use_container_width=True)

        mlflow_runs_df = load_mlflow_runs()
        if mlflow_runs_df is not None and not mlflow_runs_df.empty:
            st.markdown(f"###### Live Experiments in MLflow (`review-sentiment-model-comparison` — {len(mlflow_runs_df)} runs logged):")
            st.dataframe(mlflow_runs_df, use_container_width=True, hide_index=True)
        else:
            comp_df = load_model_comparison()
            if comp_df is not None:
                st.markdown("###### Trained Models Registered in MLflow:")
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.info("💡 **Browser Note on Embedded View:** Modern web browsers (Chrome, Edge, Firefox) block local servers (`:5000`) inside frames (`:8501`) due to standard `X-Frame-Options: SAMEORIGIN` security headers. If the preview below is blank or shows connection refused, use the **Open Experiment Runs** button above to open the full interactive MLflow dashboard directly.")

        if mlflow_online:
            components.html(
                f"""
                <div style="border-radius: 12px; overflow: hidden; border: 1px solid #cbd5e1; box-shadow: 0 4px 12px rgba(0,0,0,0.05);">
                    <iframe src="{MLFLOW_EXPERIMENT_URL}" width="100%" height="520" frameborder="0"></iframe>
                </div>
                """,
                height=540
            )
        else:
            st.warning("MLflow server is starting up in the background. Click the refresh button or open the link above.")

    with tab_prometheus:
        st.markdown("##### Prometheus Scrape Metrics")
        st.write(f"• **Scraper Target**: `http://api:8000/metrics`")
        st.write(f"• **Prometheus Web UI**: [Open Prometheus Dashboard]({PROMETHEUS_URL})")
        st.write(f"• **Active Targets**: [Inspect Scrape Targets]({PROMETHEUS_URL}/targets)")
        if prometheus_online:
            st.success("Prometheus daemon is active and collecting real-time API latency and request throughput.")
        else:
            st.info("Start Docker Compose stack to enable active Prometheus background scraping.")

    st.markdown("---")
    st.caption("ReviewIQ · Customer Review Intelligence System · NLP · FastAPI · Streamlit · Docker · MLflow · Prometheus · Grafana")


# Dispatch views based on selected view mode
if view_mode == "📊 Full Dashboard":
    render_system_status()
    st.divider()
    render_nlp_explorer()
    st.divider()
    render_single_review()
    st.divider()
    render_batch_review()
    st.divider()
    render_sentiment_insights()
    st.divider()
    render_service_monitoring()
elif view_mode == "🔬 NLP Techniques Explorer":
    render_system_status()
    st.divider()
    render_nlp_explorer()
elif view_mode == "📝 Single Review Analysis":
    render_system_status()
    st.divider()
    render_single_review()
elif view_mode == "📂 Batch (Multi-CSV) Analysis":
    render_system_status()
    st.divider()
    render_batch_review()
elif view_mode == "📈 Sentiment Insights":
    render_system_status()
    st.divider()
    render_sentiment_insights()
elif view_mode == "🩺 Service Monitoring & MLflow":
    render_system_status()
    st.divider()
    render_service_monitoring()
