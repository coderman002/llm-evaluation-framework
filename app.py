import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from evaluator import LLMEvaluator
import config

# Page Config
st.set_page_config(
    page_title="LLM Evaluation Framework",
    page_icon="📊",
    layout="wide"
)

# Custom dark-theme styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f19;
        color: #f8fafc;
    }
    h1, h2, h3 {
        color: #e92063 !important;
        font-family: 'Outfit', sans-serif;
    }
    .metric-card {
        background-color: #0f172a;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #e92063;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📊 LLM Evaluation Framework")
st.markdown("Automate Ragas evaluations to score Faithfulness, Answer Relevance, and Context Recall.")

# Sidebar Configuration
with st.sidebar:
    st.image("https://img.icons8.com/color/96/combo-chart.png", width=70)
    st.title("Config")
    
    st.subheader("Settings")
    openai_key = st.text_input("OpenAI API Key", value=config.OPENAI_API_KEY, type="password")
    config.OPENAI_API_KEY = openai_key
    
    st.markdown("---")
    st.subheader("Threshold Targets")
    faithfulness_threshold = st.slider("Faithfulness Pass Target", 0.0, 1.0, 0.8, 0.05)
    relevance_threshold = st.slider("Answer Relevance Pass Target", 0.0, 1.0, 0.8, 0.05)
    
    st.markdown("---")
    st.info("No API Key? Toggle the Mock Ingest button to load pre-calculated scores for demonstration.")
    use_mock = st.checkbox("Run in Mock Demo Mode", value=True)

# Layout: Ingestion and evaluation controls
uploaded_file = st.file_uploader("Upload Evaluation Dataset (CSV)", type=["csv"])

# Trigger Button
run_eval = st.button("🚀 Execute Evaluation")

# Core state handling
if run_eval:
    if use_mock:
        # Load mock evaluation report
        mock_data = {
            "question": [
                "What is LangGraph?",
                "How does ChromaDB store vectors?",
                "What is the default Azure OpenAI version?",
                "What was the bug in agents.py?"
            ],
            "answer": [
                "LangGraph is an agentic framework for building stateful multi-agent workflows using graphs.",
                "ChromaDB stores embeddings in a local SQLite file named chroma.sqlite3.",
                "The default Azure OpenAI version is 2025-01-01-preview.",
                "The bug in agents.py was using str.strip() to clean markdown JSON blocks, which stripped individual characters."
            ],
            "faithfulness": [0.95, 0.90, 0.80, 0.50],
            "answer_relevancy": [0.90, 0.85, 0.75, 0.95],
            "context_precision": [0.85, 0.80, 0.90, 0.70],
            "context_recall": [0.90, 0.75, 0.85, 0.60]
        }
        df_results = pd.DataFrame(mock_data)
        st.session_state.eval_results = df_results
        st.success("Successfully loaded mock evaluation results!")
    else:
        if not uploaded_file:
            st.error("Please upload a CSV dataset file to evaluate, or run in Mock Demo Mode.")
        elif not config.OPENAI_API_KEY:
            st.error("Please provide your OpenAI API Key in the sidebar Settings.")
        else:
            # Save uploaded CSV locally to evaluate
            temp_path = Path("temp_eval.csv")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())
                
            with st.spinner("Executing Ragas Evaluation... (Calling LLM Judge)"):
                try:
                    evaluator = LLMEvaluator()
                    df_results = evaluator.evaluate_dataset(str(temp_path))
                    st.session_state.eval_results = df_results
                    st.success("Ragas evaluation completed successfully!")
                except Exception as e:
                    st.error(f"Evaluation Failed: {str(e)}")
                finally:
                    if temp_path.exists():
                        temp_path.unlink()

# Display Results if available
if "eval_results" in st.session_state:
    df = st.session_state.eval_results
    
    st.markdown("---")
    st.subheader("📈 Summary Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Calculate averages
    mean_faith = df["faithfulness"].mean() if "faithfulness" in df.columns else 0.0
    mean_rel = df["answer_relevancy"].mean() if "answer_relevancy" in df.columns else 0.0
    mean_prec = df["context_precision"].mean() if "context_precision" in df.columns else 0.0
    mean_recall = df["context_recall"].mean() if "context_recall" in df.columns else 0.0
    
    with col1:
        st.markdown(
            f'<div class="metric-card"><h4>Faithfulness</h4><h2>{mean_faith:.2f}</h2>'
            f'<small>Pass threshold: {faithfulness_threshold}</small></div>',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f'<div class="metric-card"><h4>Answer Relevance</h4><h2>{mean_rel:.2f}</h2>'
            f'<small>Pass threshold: {relevance_threshold}</small></div>',
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f'<div class="metric-card"><h4>Context Precision</h4><h2>{mean_prec:.2f}</h2>'
            f'<small>Precision target: 0.80</small></div>',
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            f'<div class="metric-card"><h4>Context Recall</h4><h2>{mean_recall:.2f}</h2>'
            f'<small>Recall target: 0.80</small></div>',
            unsafe_allow_html=True
        )
        
    st.markdown("---")
    
    # Visualizations
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("📊 Question-by-Question Comparison")
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor('#0b0f19')
        ax.set_facecolor('#0f172a')
        
        indices = np.arange(len(df))
        bar_width = 0.2
        
        ax.bar(indices - bar_width, df.get("faithfulness", 0), bar_width, label="Faithfulness", color="#e92063")
        ax.bar(indices, df.get("answer_relevancy", 0), bar_width, label="Answer Relevance", color="#8b5cf6")
        ax.bar(indices + bar_width, df.get("context_recall", 0), bar_width, label="Context Recall", color="#10b981")
        
        ax.set_xticks(indices)
        ax.set_xticklabels([f"Q{i+1}" for i in range(len(df))], color="white")
        ax.tick_params(colors="white")
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_color('none')
        ax.spines['right'].set_color('none')
        
        ax.legend(facecolor='#0b0f19', edgecolor='white', labelcolor='white')
        ax.set_title("Metrics comparison across questions", color="white")
        st.pyplot(fig)
        
    with col_chart2:
        st.subheader("🕸️ Performance Radar Chart")
        
        # Structure radar data
        labels = ['Faithfulness', 'Answer Relevance', 'Context Precision', 'Context Recall']
        stats = [mean_faith, mean_rel, mean_prec, mean_recall]
        
        angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
        stats += stats[:1]
        angles += angles[:1]
        
        fig = plt.figure(figsize=(6, 5), facecolor='#0b0f19')
        ax = fig.add_subplot(111, polar=True)
        ax.set_facecolor('#0f172a')
        
        ax.plot(angles, stats, color='#e92063', linewidth=2)
        ax.fill(angles, stats, color='#e92063', alpha=0.25)
        ax.set_thetagrids(np.degrees(angles[:-1]), labels, color='white')
        ax.tick_params(colors='white')
        ax.grid(color='white', linestyle='--', alpha=0.5)
        
        st.pyplot(fig)
        
    # Table Results
    st.subheader("📋 Evaluation Dataset Details")
    st.dataframe(df, use_container_width=True)
    
    # Download Button
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Evaluation Report (CSV)",
        data=csv,
        file_name="evaluation_report.csv",
        mime="text/csv",
        use_container_width=True
    )
