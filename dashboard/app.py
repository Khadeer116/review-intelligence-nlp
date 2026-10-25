
import requests
import streamlit as st
import pandas as pd

API_URL = "http://127.0.0.1:8000"
MAX_BATCH_SIZE = 500

st.set_page_config(
    page_title="ReviewIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f5f7fc 0%, #edf2fb 100%);
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}
[data-testid="stSidebar"] {
    background: #111827;
}
[data-testid="stSidebar"] * {
    color: #f3f4f6;
}
.hero {
    background: linear-gradient(120deg, #172554, #3730a3, #4f46e5);
    padding: 32px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 8px;
}
.hero p {
    color: #e0e7ff;
    font-size: 16px;
    margin-bottom: 0;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}
.metric-label {
    color: #64748b;
    font-size: 14px;
    font-weight: 600;
}
.metric-value {
    font-size: 30px;
    font-weight: 750;
    margin-top: 7px;
}
.positive {
    color: #059669;
}
.negative {
    color: #dc2626;
}
.neutral {
    color: #d97706;
}
.small-note {
    color: #64748b;
    font-size: 13px;
}
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    min-height: 44px;
    font-weight: 650;
}
div[data-testid="stTextArea"] textarea {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 📊 ReviewIQ")
    st.caption("CUSTOMER INTELLIGENCE")
    st.divider()
    st.markdown("### Dashboard")
    st.write("📝 Single Review Analysis")
    st.write("📂 Batch Review Analysis")
    st.write("📈 Sentiment Insights")
    st.divider()
    st.markdown("### About this project")
    st.write(
        "An NLP-powered system that identifies review aspects "
        "and estimates their sentiment."
    )
    st.caption("Built with NLP · FastAPI · Streamlit · Docker")

st.markdown("""
<div class="hero">
    <h1>Customer Review Intelligence</h1>
    <p>Turn customer feedback into useful product insights.</p>
</div>
""", unsafe_allow_html=True)

status_col, info_col = st.columns([1, 3])

try:
    health_response = requests.get(f"{API_URL}/health", timeout=3)
    api_online = (
        health_response.status_code == 200
        and health_response.json().get("status") == "healthy"
    )
except (requests.RequestException, ValueError):
    api_online = False

with status_col:
    if api_online:
        st.success("● API Connected")
    else:
        st.error("● API Offline")

with info_col:
    st.markdown(
        '<p class="small-note">Analyze individual reviews or upload a CSV for batch analysis.</p>',
        unsafe_allow_html=True
    )

st.divider()

st.markdown("### 📝 Single Review Analysis")
st.markdown(
    '<p class="small-note">Enter a customer review to identify aspects and their sentiment.</p>',
    unsafe_allow_html=True
)

review = st.text_area(
    "Customer review",
    placeholder="Example: The headphones have clear sound but keep disconnecting.",
    height=130,
    label_visibility="collapsed",
    key="single_review_input"
)

if st.button(
    "🔍 Analyze Review",
    type="primary",
    use_container_width=True,
    key="analyze_single"
):
    if not review.strip():
        st.warning("Please enter a customer review first.")
    elif not api_online:
        st.error("The API is offline. Start your Docker container and try again.")
    else:
        try:
            with st.spinner("Analyzing customer feedback..."):
                response = requests.post(
                    f"{API_URL}/analyze",
                    json={"review": review.strip()},
                    timeout=30
                )
                response.raise_for_status()
                result = response.json()

            st.session_state["review_result"] = {
                "review": review.strip(),
                "aspects": result.get("aspects", [])
            }
        except requests.RequestException as error:
            st.error(f"Review analysis failed: {error}")

if "review_result" in st.session_state:
    result = st.session_state["review_result"]
    aspects = result["aspects"]

    st.markdown("#### 📋 Analysis Results")
    st.markdown(f"> {result['review']}")

    if not aspects:
        st.info("No recognizable aspects were detected in this review.")
    else:
        df = pd.DataFrame(aspects)
        df = df.rename(
            columns={
                "aspect": "Aspect",
                "sentiment": "Sentiment",
                "sentence": "Review Text"
            }
        )

        positive = int((df["Sentiment"] == "Positive").sum())
        negative = int((df["Sentiment"] == "Negative").sum())
        neutral = int((df["Sentiment"] == "Neutral").sum())

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">😊 Positive</div>
                <div class="metric-value positive">{positive}</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">☹️ Negative</div>
                <div class="metric-value negative">{negative}</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">😐 Neutral</div>
                <div class="metric-value neutral">{neutral}</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")
        left, right = st.columns([3, 2])

        with left:
            st.markdown("##### Aspect-level findings")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        with right:
            st.markdown("##### Sentiment distribution")
            chart_data = (
                df["Sentiment"]
                .value_counts()
                .reindex(["Positive", "Negative", "Neutral"], fill_value=0)
            )
            st.bar_chart(chart_data, height=280)

        st.caption(
            f"Detected {len(df)} aspect-level result(s). "
            "Sentiment predictions use the current rule-based NLP baseline."
        )

st.divider()

st.markdown("### 📂 Batch Review Analysis")
st.markdown(
    '<p class="small-note">Upload a CSV containing a column named review. '
    'Each review will be analyzed using the existing FastAPI endpoint.</p>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload customer reviews CSV",
    type=["csv"],
    key="batch_review_file"
)

if uploaded_file is not None:
    try:
        batch_df = pd.read_csv(uploaded_file)

        if "review" not in batch_df.columns:
            st.error("Your CSV must contain a column named 'review'.")
        else:
            batch_df = batch_df.dropna(subset=["review"]).copy()
            batch_df["review"] = batch_df["review"].astype(str).str.strip()
            batch_df = batch_df[batch_df["review"] != ""]

            st.write(f"Valid reviews found: {len(batch_df)}")

            if batch_df.empty:
                st.warning("The uploaded file contains no valid reviews.")
            elif len(batch_df) > MAX_BATCH_SIZE:
                st.warning(
                    f"Please upload no more than {MAX_BATCH_SIZE} reviews at a time."
                )
            elif not api_online:
                st.error("The API is offline. Start your Docker container first.")
            elif st.button(
                "🚀 Analyze All Reviews",
                type="primary",
                use_container_width=True,
                key="analyze_batch"
            ):
                records = []
                progress = st.progress(0)
                status = st.empty()
                successful_reviews = 0
                failed_reviews = 0

                for index, review_text in enumerate(
                    batch_df["review"], start=1
                ):
                    status.write(
                        f"Analyzing review {index} of {len(batch_df)}..."
                    )

                    try:
                        response = requests.post(
                            f"{API_URL}/analyze",
                            json={"review": review_text},
                            timeout=30
                        )

                        if response.status_code == 200:
                            result = response.json()
                            aspects = result.get("aspects", [])
                            successful_reviews += 1

                            if aspects:
                                for item in aspects:
                                    records.append({
                                        "review": review_text,
                                        "aspect": item.get("aspect", ""),
                                        "sentiment": item.get("sentiment", ""),
                                        "aspect_sentence": item.get("sentence", "")
                                    })
                            else:
                                records.append({
                                    "review": review_text,
                                    "aspect": "",
                                    "sentiment": "No aspect detected",
                                    "aspect_sentence": ""
                                })
                        else:
                            failed_reviews += 1
                            records.append({
                                "review": review_text,
                                "aspect": "",
                                "sentiment": "API error",
                                "aspect_sentence": f"HTTP {response.status_code}"
                            })

                    except requests.RequestException:
                        failed_reviews += 1
                        records.append({
                            "review": review_text,
                            "aspect": "",
                            "sentiment": "Request failed",
                            "aspect_sentence": ""
                        })

                    progress.progress(index / len(batch_df))

                status.empty()
                progress.empty()

                st.session_state["batch_results"] = pd.DataFrame(records)
                st.session_state["batch_summary"] = {
                    "total": len(batch_df),
                    "successful": successful_reviews,
                    "failed": failed_reviews
                }

    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        st.error(f"Unable to read the CSV file: {error}")

if "batch_results" in st.session_state:
    results_df = st.session_state["batch_results"]
    summary = st.session_state["batch_summary"]

    st.markdown("#### 📊 Batch Analysis Results")

    total_col, success_col, failed_col = st.columns(3)
    total_col.metric("Total Reviews", summary["total"])
    success_col.metric("Processed Successfully", summary["successful"])
    failed_col.metric("Failed Requests", summary["failed"])

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    sentiment_df = results_df[
        results_df["sentiment"].isin(["Positive", "Negative", "Neutral"])
    ]

    if not sentiment_df.empty:
        left, right = st.columns([3, 2])

        with left:
            st.markdown("##### Aspect Sentiment Counts")
            st.bar_chart(sentiment_df["sentiment"].value_counts())

        with right:
            st.markdown("##### Most Discussed Aspects")
            aspect_counts = (
                sentiment_df[sentiment_df["aspect"] != ""]["aspect"]
                .value_counts()
                .head(10)
            )

            if not aspect_counts.empty:
                st.bar_chart(aspect_counts)
            else:
                st.info("No aspects were detected.")

    csv_data = results_df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="⬇️ Download Results as CSV",
        data=csv_data,
        file_name="review_analysis_results.csv",
        mime="text/csv",
        use_container_width=True
    )

st.divider()

st.markdown(
    '<p class="small-note">ReviewIQ · Customer Review Intelligence System</p>',
    unsafe_allow_html=True
)
