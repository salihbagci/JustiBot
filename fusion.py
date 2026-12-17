"""Rank fusion and retrieval metrics; no external dependencies."""
import math
from collections import defaultdict

def rrf(rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(dict.fromkeys(ranking), 1):
            scores[doc] += 1 / (k + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))

def metrics(ranking, relevant, k=5):
    relevant = set(relevant)
    if not relevant:
        raise ValueError("At least one relevant record required")
    hits = [int(x in relevant) for x in list(dict.fromkeys(ranking))[:k]]
    dcg = sum(h / math.log2(i+2) for i,h in enumerate(hits))
    ideal = sum(1 / math.log2(i+2) for i in range(min(k,len(relevant))))
    return {"recall": sum(hits)/len(relevant),
            "mrr": next((1/(i+1) for i,h in enumerate(hits) if h),0),
            "ndcg": dcg/ideal}
