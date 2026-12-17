from pathlib import Path
import streamlit as st
from retrieval import LegalIndex

st.set_page_config(page_title="JustiBot | Retrieval Demo", page_icon="⚖️")
st.title("JustiBot | Hukuki Bilgi Erişimi")
st.caption("BM25 retrieval demo • No model or API key required")
st.warning("Veri kayıtları doğrulanmış mevzuat değildir. Hukuki tavsiye değildir.")
@st.cache_resource
def load_index():
    return LegalIndex.from_jsonl(Path(__file__).parent / "data/cleaned_chat_format.jsonl")
index = load_index()
st.metric("Indexed QA records", len(index.rows))
question = st.text_input("Arama", "Kira sözleşmesi", max_chars=500)
k = st.slider("Top-K", 1, 10, 3)
if question.strip():
    hits = index.search(question, k)
    if not hits:
        st.info("Eşleşme bulunamadı.")
    for hit in hits:
        with st.expander(f"Record #{hit['id']} | BM25 {hit['score']:.2f}", expanded=True):
            st.text(hit["prompt"])
            st.text(hit["response"])
st.caption("Bu demo yalnızca retrieval çalıştırır. LLM yanıtı için rag_app.py kullanın.")
