FROM python:3.12-slim
WORKDIR /app
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY retrieval.py demo_app.py ./
COPY data/cleaned_chat_format.jsonl data/cleaned_chat_format.jsonl
RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "demo_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
