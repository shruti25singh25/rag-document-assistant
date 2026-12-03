import streamlit as st
from dotenv import load_dotenv
from rag import Retriever, answer

load_dotenv()
st.set_page_config(page_title="Evidence Desk | RAG", page_icon="📚", layout="wide")
st.caption("SHRUTI SINGH / APPLIED AI PORTFOLIO")
st.title("Evidence Desk")
st.write("Ask a question. Inspect the evidence. Understand the limits.")
st.info("Synthetic store policies only. Offline mode retrieves excerpts; optional LLM mode generates an answer.")
with st.sidebar:
    st.header("Experiment settings")
    strategy = st.selectbox("Chunking", ["paragraph", "fixed"])
    size = st.slider("Words per chunk", 30, 150, 90)
    overlap = st.slider("Overlap (words)", 0, 25, 20)
    backend = st.selectbox("Retriever", ["tfidf", "openai"])
    mode = st.selectbox("Answer mode", ["extractive", "openai"])
    threshold = st.slider("Minimum similarity", 0.0, 1.0, 0.16, 0.01)
    k = st.slider("Maximum evidence chunks", 1, 5, 3)
    st.caption("OpenAI modes send the question and/or document chunks to OpenAI and may incur API charges. Keys stay in your local environment.")
question = st.text_input("Your question", "What is the refund window?")
if st.button("Find evidence", type="primary"):
    try:
        with st.spinner("Retrieving evidence..."):
            retriever = Retriever(strategy=strategy, size=size, overlap=overlap, backend=backend)
            result = answer(question, retriever, mode=mode, k=k, threshold=threshold)
        st.subheader("Result")
        st.write(result["answer"])
        st.caption(f"Status: {result['status']} · Retrieval: {backend}")
        for hit in result["sources"]:
            with st.expander(f"{hit['chunk_id']} · similarity {hit['score']:.3f}"):
                st.caption(hit["source"])
                st.write(hit["text"])
        st.download_button("Download result JSON", __import__("json").dumps(result, indent=2), "rag-result.json", "application/json")
    except Exception:
        st.error("Request failed. Check your API key, model access, network, and document settings. Try offline modes first.")
