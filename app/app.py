"""
Streamlit Demo App - 3 tabs for Rating, QC, and Retrieval.
"""
import streamlit as st
import pandas as pd
import json
from pathlib import Path

st.set_page_config(page_title="Amazon Review Analysis", layout="wide")
st.title("🛒 Amazon Review Sentiment Analysis")

tab1, tab2, tab3 = st.tabs(["📊 Rating Prediction", "🔍 Quality Control", "🔗 Product Retrieval"])

REPORTS_DIR = Path(__file__).parent.parent / "reports"

# Tab 1: Rating Prediction
with tab1:
    st.header("Rating Prediction (Module 1)")
    st.write("Predict star rating from review text using TF-IDF + LogisticRegression")
    
    model_dir = REPORTS_DIR / "module_1"
    
    if (model_dir / "model.pkl").exists():
        import pickle
        with open(model_dir / "model.pkl", "rb") as f:
            model = pickle.load(f)
        with open(model_dir / "vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        
        text_input = st.text_area("Enter review text:", height=100)
        
        if st.button("Predict Rating"):
            if text_input:
                X = vectorizer.transform([text_input])
                pred = model.predict(X)[0]
                proba = model.predict_proba(X)[0]
                
                st.success(f"**Predicted Rating: {pred} ⭐**")
                st.bar_chart(pd.DataFrame({"Probability": proba}, index=range(1, len(proba)+1)))
        
        if (model_dir / "metrics.json").exists():
            with open(model_dir / "metrics.json") as f:
                metrics = json.load(f)
            st.subheader("Model Performance")
            col1, col2, col3 = st.columns(3)
            col1.metric("Train Accuracy", f"{metrics['train']['accuracy']:.3f}")
            col2.metric("Val Accuracy", f"{metrics['val']['accuracy']:.3f}")
            col3.metric("Test Accuracy", f"{metrics['test']['accuracy']:.3f}")
    else:
        st.warning("Model not trained yet. Run: `python -m src.module_1_rating.train --input ... --outdir reports/module_1`")

# Tab 2: Quality Control
with tab2:
    st.header("Quality Control (Module 2)")
    st.write("Detect suspicious/duplicate reviews")
    
    qc_dir = REPORTS_DIR / "module_2"
    
    if (qc_dir / "summary.json").exists():
        with open(qc_dir / "summary.json") as f:
            stats = json.load(f)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Reviews", stats.get("total_reviews", 0))
        col2.metric("Short Reviews", stats.get("short_reviews", 0))
        col3.metric("Exact Duplicates", stats.get("exact_duplicates", 0))
        
        if (qc_dir / "suspicious_examples.csv").exists():
            st.subheader("Suspicious Examples")
            suspicious = pd.read_csv(qc_dir / "suspicious_examples.csv")
            st.dataframe(suspicious.head(20))
    else:
        st.warning("QC not run yet. Run: `python -m src.module_2_qc.run --input ... --outdir reports/module_2`")

# Tab 3: Retrieval
with tab3:
    st.header("Product Retrieval (Module 3)")
    st.write("Find similar products by ASIN")
    
    retrieval_dir = REPORTS_DIR / "module_3"
    
    if (retrieval_dir / "index.faiss").exists():
        import faiss
        import numpy as np
        
        index = faiss.read_index(str(retrieval_dir / "index.faiss"))
        with open(retrieval_dir / "asin_maps.json") as f:
            maps = json.load(f)
        asin_to_idx = maps["asin_to_idx"]
        idx_to_asin = {int(k): v for k, v in maps["idx_to_asin"].items()}
        product_embeddings = np.load(retrieval_dir / "product_embeddings.npy")
        
        asin_input = st.text_input("Enter ASIN:", placeholder="B00XXXXX")
        top_k = st.slider("Number of results", 5, 20, 10)
        
        if st.button("Find Similar"):
            if asin_input in asin_to_idx:
                idx = asin_to_idx[asin_input]
                query_vec = product_embeddings[idx:idx+1].astype(np.float32)
                distances, indices = index.search(query_vec, top_k + 1)
                
                results = []
                for dist, i in zip(distances[0], indices[0]):
                    if i != idx:
                        results.append({"ASIN": idx_to_asin[i], "Similarity": f"{dist:.4f}"})
                
                st.dataframe(pd.DataFrame(results[:top_k]))
            else:
                st.error(f"ASIN {asin_input} not found in index")
        
        if (retrieval_dir / "retrieval_metrics.json").exists():
            with open(retrieval_dir / "retrieval_metrics.json") as f:
                metrics = json.load(f)
            st.subheader("Retrieval Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("MRR", f"{metrics.get('mrr', 0):.3f}")
            col2.metric("Recall@5", f"{metrics.get('recall@5', 0):.3f}")
            col3.metric("Recall@10", f"{metrics.get('recall@10', 0):.3f}")
    else:
        st.warning("Index not built yet. Run Module 3 scripts first.")
