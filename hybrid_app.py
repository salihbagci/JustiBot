from pathlib import Path
import os
import streamlit as st
from hybrid import Hybrid
from graph import build_graph

st.set_page_config(page_title="JustiBot Hybrid Retrieval")
st.title("JustiBot — Hybrid Retrieval")
st.warning("QA dataset records are not verified legal sources. This demo does not provide legal advice.")

@st.cache_resource
def load():
    return Hybrid(Path(__file__).parent / "data/cleaned_chat_format.jsonl",
                  device=os.getenv("JUSTIBOT_DEVICE","cpu"))

question=st.text_input("Question",max_chars=1000)
mode=st.selectbox("Retrieval mode",["hybrid","bm25","dense"])
if st.button("Search") and question.strip():
    with st.spinner("Loading index and retrieving records"):
        index=load()
        if mode=="hybrid":
            result=build_graph(index).invoke({"question":question})
            st.info(result["answer"])
            docs=result["documents"]
        else:
            docs=index.documents(question,mode)
        for doc in docs:
            with st.expander(f"Record {doc.metadata['record_id']}",expanded=True):
                st.text(doc.metadata["question"])
                st.text(doc.page_content)
