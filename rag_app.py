"""Retrieval-assisted local generation; retrieved QA entries are not official statutes."""
from pathlib import Path
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from retrieval import LegalIndex

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="JustiBot — Retrieval Assistant")
st.title("JustiBot — Kaynak Destekli Hukuk Asistanı")
st.warning("Araştırma prototipidir. Veri kümesi kayıtları resmî mevzuat kaynağı değildir; hukuki tavsiye sunmaz.")

@st.cache_resource
def index():
    return LegalIndex.from_jsonl(ROOT / "data/cleaned_chat_format.jsonl")

@st.cache_resource
def model():
    path = str(ROOT / "tiny-lawbot-model")
    tokenizer = AutoTokenizer.from_pretrained(path)
    return tokenizer, AutoModelForCausalLM.from_pretrained(path, device_map="auto")

question = st.text_area("Hukuki sorunuzu yazın", max_chars=1000)
if st.button("Kaynakları bul") and question.strip():
    st.session_state["hits"] = index().search(question)
    st.session_state["question"] = question
hits = st.session_state.get("hits", [])
if hits:
    for hit in hits:
        with st.expander(f"Veri kaydı #{hit['id']} — BM25: {hit['score']:.2f}"):
            st.text(hit["prompt"])
            st.text(hit["response"])
    if st.button("Yerel model ile yanıt üret"):
        if not (ROOT / "tiny-lawbot-model").exists():
            st.error("Önce model_egit_tiny.py ile model oluşturun.")
        else:
            tokenizer, llm = model()
            # Reserve space for the question and generation within the model context.
            context = "\n".join(f"[{h['id']}] {h['response']}" for h in hits)
            context_ids = tokenizer.encode(context, add_special_tokens=False)[:600]
            context = tokenizer.decode(context_ids, skip_special_tokens=True)
            prompt = ("Aşağıdaki kayıtlar doğrulanmamış veri örnekleridir. "
                      "Yalnızca desteklenen bilgileri kullan, emin değilsen belirt.\n"
                      f"Kayıtlar:\n{context}\nPrompt: {st.session_state['question']}\nResponse:")
            inputs = tokenizer(prompt, return_tensors="pt").to(llm.device)
            with torch.inference_mode():
                output = llm.generate(**inputs, max_new_tokens=160, do_sample=False,
                                      pad_token_id=tokenizer.eos_token_id)
            st.write(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
            st.caption("Yukarıdaki kayıtlar getirilen bağlamdır; yanıtın doğruluğunu garanti etmez.")
elif "hits" in st.session_state:
    st.info("Eşleşen kayıt bulunamadı.")
