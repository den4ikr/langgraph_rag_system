
from pathlib import Path

import pandas as pd
import streamlit as st


# -------------------------
# 1. Load experiment results
# -------------------------

BASE_DIR = Path(__file__).parent

CSV_PATH = (
    BASE_DIR
    / "evaluation"
    / "data_sets"
    / "experiments"
    / "budapest_rag_baseline.csv"
)

st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("RAG Evaluation Dashboard")
st.caption("LangGraph · Ragas · OpenAI")

if not CSV_PATH.exists():
    st.error(f"Experiment file not found: {CSV_PATH}")
    st.stop()

df = pd.read_csv(CSV_PATH)

# -------------------------
# 2. Define evaluation metrics
# -------------------------

metrics = [
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_precision",
    "context_recall",
]

available_metrics = [
    metric for metric in metrics if metric in df.columns
]

if not available_metrics:
    st.error(
        "No evaluation metric columns found. "
        f"Available columns: {df.columns.tolist()}"
    )
    st.stop()

# Convert metric columns to numeric values
for metric in available_metrics:
    df[metric] = pd.to_numeric(df[metric], errors="coerce")

# -------------------------
# 3. Dataset overview
# -------------------------

st.subheader("Experiment overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total questions", len(df))

with col2:
    st.metric("Evaluation metrics", len(available_metrics))

with col3:
    st.metric("Average score", f"{df[available_metrics].mean().mean():.2f}")

# -------------------------
# 4. Average metric scores
# -------------------------

st.divider()
st.subheader("Average metric scores")

averages = df[available_metrics].mean()

cols = st.columns(len(available_metrics))

for col, metric in zip(cols, available_metrics):
    with col:
        st.metric(
            label=metric.replace("_", " ").title(),
            value=f"{averages[metric]:.2f}",
        )

# -------------------------
# 5. Metric comparison
# -------------------------

st.divider()
st.subheader("Metric comparison")

chart_data = (
    averages
    .rename_axis("Metric")
    .reset_index(name="Average score")
)

st.bar_chart(
    chart_data,
    x="Metric",
    y="Average score",
    y_label="Score",
)

# -------------------------
# 6. Individual evaluation results
# -------------------------

st.divider()
st.subheader("Individual evaluation results")

display_columns = [
    col for col in [
        "user_input",
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_precision",
        "context_recall",
    ]
    if col in df.columns
]

st.dataframe(
    df[display_columns],
    use_container_width=True,
)

# -------------------------
# 7. Inspect a specific question
# -------------------------

st.divider()
st.subheader("Detailed evaluation")

if "user_input" in df.columns and not df.empty:

    selected_index = st.selectbox(
        "Select a question",
        options=df.index,
        format_func=lambda i: str(df.loc[i, "user_input"]),
    )

    selected = df.loc[selected_index]

    st.markdown("**Question**")
    st.write(selected.get("user_input", "N/A"))

    st.markdown("**Generated answer**")
    st.write(selected.get("response", "N/A"))

    st.markdown("**Reference answer**")
    st.write(selected.get("reference", "N/A"))

    st.markdown("**Retrieved contexts**")
    contexts = selected.get("retrieved_contexts", "N/A")

    if isinstance(contexts, str):
        st.write(contexts)
    else:
        st.write(contexts)

    st.markdown("**Metric scores**")

    score_columns = st.columns(len(available_metrics))

    for col, metric in zip(score_columns, available_metrics):
        with col:
            score = selected[metric]

            st.metric(
                metric.replace("_", " ").title(),
                f"{score:.2f}" if pd.notna(score) else "N/A",
            )
