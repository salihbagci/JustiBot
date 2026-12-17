"""BGE-M3 dense search + BM25 using local in-memory Qdrant."""
from pathlib import Path
from retrieval import LegalIndex
from fusion import rrf

class Hybrid:
    def __init__(self, path, device="cpu", batch_size=16):
        from sentence_transformers import SentenceTransformer
        from qdrant_client import QdrantClient, models
        self.lexical = LegalIndex.from_jsonl(path)
        self.encoder = SentenceTransformer("BAAI/bge-m3", device=device)
        self.encoder.max_seq_length = 512
        self.client = QdrantClient(":memory:")
        self.client.create_collection("legal", vectors_config=models.VectorParams(
            size=self.encoder.get_sentence_embedding_dimension(), distance=models.Distance.COSINE))
        for start in range(0,len(self.lexical.rows),batch_size):
            rows = self.lexical.rows[start:start+batch_size]
            vectors = self.encoder.encode([r["prompt"]+" "+r["response"] for r in rows],
                                          normalize_embeddings=True, batch_size=batch_size)
            self.client.upsert("legal", points=[models.PointStruct(id=start+i+1, vector=v.tolist())
                                                  for i,v in enumerate(vectors)])
    def rank(self, question, mode="hybrid", k=5):
        if not question.strip() or k < 1:
            return []
        if mode not in ("bm25","dense","hybrid"):
            raise ValueError("Unknown retrieval mode")
        sparse = [x["id"] for x in self.lexical.search(question, max(20,k))] if mode != "dense" else []
        dense = []
        if mode != "bm25":
            vector = self.encoder.encode(question, normalize_embeddings=True).tolist()
            dense = [p.id for p in self.client.query_points("legal", query=vector, limit=max(20,k)).points]
        return (rrf([sparse,dense]) if mode == "hybrid" else sparse if mode == "bm25" else dense)[:k]
    def documents(self, question, mode="hybrid", k=5):
        from langchain_core.documents import Document
        return [Document(page_content=self.lexical.rows[i-1]["response"],
                         metadata={"record_id":i,"question":self.lexical.rows[i-1]["prompt"]})
                for i in self.rank(question,mode,k)]
