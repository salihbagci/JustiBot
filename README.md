# JustiBot — Turkish Legal Language Model Assistant

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

A research and portfolio prototype for domain-specific language model adaptation to Turkish legal question answering. JustiBot combines a parameter-efficient training pipeline with a local inference interface.

## Highlights

- TinyLlama-1.1B-Chat-v1.0 adapted using PEFT/LoRA and 4-bit model loading.
- JSONL question-answer dataset and tokenization pipeline.
- Hugging Face Trainer-based training with gradient accumulation.
- Local text generation with configurable sampling and a Streamlit interface.

## Architecture

```mermaid
flowchart TD
    A[Turkish legal QA dataset] --> B[Tokenization]
    B --> C[4-bit TinyLlama + LoRA]
    C --> D[Training and adapter checkpoint]
    D --> E[Local inference]
    F[User question] --> E
    E --> G[Streamlit response]
```

## Training configuration

| Parameter | Value |
|---|---|
| Base model | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |
| Quantization | 4-bit |
| LoRA rank / alpha | 4 / 16 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Epochs | 3 |
| Learning rate | 2e-4 |
| Sequence length | 512 |
| Batch size / gradient accumulation | 1 / 2 |
| Precision | FP16 |

## Repository structure

| Path | Purpose |
|---|---|
| `model_egit_tiny.py` | Model adaptation and training |
| `chatbot_app.py` | Streamlit inference interface |
| `test_model.py` | Manual generation smoke-test script |
| `data/cleaned_chat_format.jsonl` | Training dataset |
| `requirements.txt` | Python dependencies |

## Getting started

The training script targets a compatible CUDA GPU with PyTorch, bitsandbytes and FP16 support. CPU and Apple Silicon training are not verified. Use an isolated Python environment and install a CUDA-compatible PyTorch build if needed.

```bash
git clone https://github.com/salihbagci/JustiBot.git
cd JustiBot
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

Train and save the local adapter/tokenizer:

```bash
python model_egit_tiny.py
```

After training, run the manual inference check and UI:

```bash
python test_model.py
python -m streamlit run chatbot_app.py
```

The model directory `tiny-lawbot-model/` is generated locally and is not tracked in Git. The base model may need to be downloaded from Hugging Face. Dependency versions are currently unpinned; newer Transformers/PEFT versions may require adjustments to the training arguments and adapter loading.

Example question: *Anayasa madde 2'ye göre Türkiye Cumhuriyeti'nin temel nitelikleri nelerdir?*

## Scope and limitations

The original chatbot implements fine-tuning and local generation; the separate retrieval-assisted extension below adds lexical RAG over the QA dataset. No quantitative evaluation, production deployment, legal source verification or benchmark results are currently provided. Training and inference scripts use different prompt formats; standardizing them is a planned improvement. Dataset provenance and redistribution rights should be verified before reuse. Generated answers may be inaccurate or outdated and are not legal advice.

## Roadmap

- [ ] Standardize training and inference prompt templates.
- [ ] Pin compatible dependencies and verify reproducible training.
- [ ] Add held-out evaluation and automated tests.
- [x] Add lexical retrieval over the QA dataset.
- [ ] Add verified official legal sources and citations.
- [ ] Add a demo screenshot and deployment documentation.

## Author

Salih Bağcı — [GitHub](https://github.com/salihbagci)

## Retrieval-assisted extension

The optional `rag_app.py` adds Turkish-aware BM25 retrieval over the existing QA corpus, displays ranked dataset records and optionally passes retrieved context to the local fine-tuned model. This is lexical retrieval, not vector search; dataset record IDs are not verified legal citations.

```bash
python -m unittest test_retrieval -v
python -m streamlit run rag_app.py
```

## Lightweight local demo and Docker

The retrieval-only demo indexes the existing QA corpus and shows ranked records without loading a language model. It is not a generative RAG demo.

```bash
python -m pip install -r requirements-demo.txt
python -m streamlit run demo_app.py
```

Or use Docker:

```bash
docker build -t justibot-demo .
docker run --rm -p 127.0.0.1:8501:8501 justibot-demo
```

Open http://localhost:8501. The Docker image contains only the lightweight demo, not the full LLM/API application. GitHub Actions is configured to run core unit tests on Python 3.11 and 3.12 on pushes and pull requests. See the Actions tab for actual run results.

## Hybrid retrieval experiment

The optional hybrid extension uses BAAI/bge-m3 dense embeddings (512-token truncation), in-memory Qdrant cosine search, BM25 and reciprocal rank fusion. LangChain Document and ChatPromptTemplate objects and a LangGraph retrieve → answer graph provide an orchestration interface. The demo uses retrieval-only mode; a compatible generator must be supplied explicitly to the graph for generation. The earlier TinyLlama application remains separate.

```bash
python -m pip install -r requirements-hybrid.txt
python -m streamlit run hybrid_app.py
python -m unittest test_fusion -v
```

First run downloads BGE-M3 and builds the in-memory index; CPU indexing can be expensive. Set JUSTIBOT_DEVICE to a compatible device if needed. The corpus is unchanged and its records are not verified legal citations.

### Evaluation protocol
Prepare independently judged JSONL with a question and relevant_ids (1-based corpus row IDs). Avoid copying indexed questions as test queries and document how judgments were obtained. Run:

```bash
python evaluate_hybrid.py --qrels path/to/judgments.jsonl --device cpu
````

Reports Recall@5, MRR@5 and nDCG@5 for BM25, dense and hybrid retrieval. No benchmark score is claimed until evaluated against actual judgments. Rank fusion tests do not validate embedding quality or model integration.
