import streamlit as st
import pandas as pd
import numpy as np
import google.generativeai as genai
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
import plotly.express as px
import io
import time
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="Keyword Topic Classifier (Vertex AI)", layout="wide")

def get_embeddings(texts, model_name="models/text-embedding-004"):
    # Google API has its own batching, but we'll do it to manage large requests
    batch_size = 100
    all_embeddings = []
    
    progress_bar = st.progress(0)
    total_batches = (len(texts) + batch_size - 1) // batch_size
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        try:
            result = genai.embed_content(
                model=model_name,
                content=batch,
                task_type="clustering"
            )
            all_embeddings.extend(result['embedding'])
        except Exception as e:
            st.error(f"Error at batch {i}: {e}")
            # Fill with zeros as fallback or stop
            all_embeddings.extend([[0.0] * 768] * len(batch))
        
        # Update progress
        current_batch = i // batch_size + 1
        progress_bar.progress(current_batch / total_batches, text=f"Embedding keywords... ({i+len(batch)}/{len(texts)})")
        
    return np.array(all_embeddings)

def get_topic_name(keywords):
    sample_keywords = ", ".join(keywords[:20])
    prompt = f"Analyze the following list of keywords and provide a single, representative topic name that encompasses them in Korean. Respond with ONLY the topic name.\n\nKeywords: {sample_keywords}"
    
    model = genai.GenerativeModel('gemini-1.5-flash')
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return "알 수 없는 토픽"

def main():
    st.title("🏷️ Keyword Topic Classifier Agent (Vertex AI)")
    st.markdown("10,000개 이상의 키워드를 Google Vertex AI(Gemini) 모델을 사용해 자동 분류합니다.")

    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input("Google API Key", type="password")
        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY")
            
        if api_key:
            genai.configure(api_key=api_key)
            
        min_cluster_size = st.slider("Min Cluster Size", 2, 50, 5)
        process_btn = st.button("Start Processing", disabled=not api_key)

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded_file and api_key:
        df = pd.read_csv(uploaded_file)
        keyword_column = df.columns[0]
        keywords = df[keyword_column].astype(str).tolist()
        
        st.write(f"Loaded **{len(keywords)}** keywords.")

        if process_btn:
            with st.spinner("Step 1: Embedding Keywords (Vertex AI)..."):
                embeddings = get_embeddings(keywords)
            
            with st.spinner("Step 2: Clustering (HDBSCAN)..."):
                clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1)
                cluster_labels = clusterer.fit_predict(embeddings)
                df['cluster'] = cluster_labels
            
            unique_clusters = sorted([c for c in set(cluster_labels) if c != -1])
            topic_map = {-1: "기타 (Outliers)"}
            
            topic_names_progress = st.progress(0)
            with st.spinner("Step 3: Naming Topics (Gemini 1.5 Flash)..."):
                for i, cluster_id in enumerate(unique_clusters):
                    cluster_keywords = df[df['cluster'] == cluster_id][keyword_column].tolist()
                    topic_name = get_topic_name(cluster_keywords)
                    topic_map[cluster_id] = f"토픽 {cluster_id}: {topic_name}"
                    topic_names_progress.progress((i + 1) / len(unique_clusters), text=f"Naming: {topic_name}")
            
            df['topic_name'] = df['cluster'].map(topic_map)
            
            # Visualization
            st.subheader("📊 Visualization")
            pca = PCA(n_components=2)
            reduced_embeddings = pca.fit_transform(embeddings)
            df['x'] = reduced_embeddings[:, 0]
            df['y'] = reduced_embeddings[:, 1]
            
            fig = px.scatter(df, x='x', y='y', color='topic_name', hover_data=[keyword_column],
                             title="Keyword Semantic Clusters")
            st.plotly_chart(fig, use_container_width=True)
            
            # Results
            st.subheader("📋 Results")
            st.dataframe(df[[keyword_column, 'topic_name']])
            
            csv = df[[keyword_column, 'topic_name']].to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="Download Classified Keywords",
                data=csv,
                file_name="classified_keywords_vertex.csv",
                mime="text/csv",
            )
            st.success("Processing Complete!")

    elif not api_key:
        st.warning("Please enter your Google API Key in the sidebar.")

if __name__ == "__main__":
    main()
