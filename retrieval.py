"""Local lexical retrieval over the project's Turkish legal QA corpus."""
import json
import re
import math
from collections import Counter, defaultdict
from pathlib import Path

def tokens(text):
    return re.findall(r"[^\W_]+", text.replace("I", "ı").replace("İ", "i").lower(), re.UNICODE)

class LegalIndex:
    def __init__(self, rows):
        self.rows = list(rows)
        self.postings = defaultdict(list)
        self.lengths = []
        for i, row in enumerate(self.rows):
            counts = Counter(tokens(row["prompt"] + " " + row["response"]))
            self.lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings[term].append((i, count))
        self.avg = sum(self.lengths) / max(1, len(self.rows)) or 1

    @classmethod
    def from_jsonl(cls, path):
        with Path(path).open(encoding="utf-8") as f:
            return cls(json.loads(line) for line in f if line.strip())

    def search(self, question, k=3):
        scores = defaultdict(float)
        n = len(self.rows)
        for term in set(tokens(question)):
            postings = self.postings.get(term, [])
            idf = math.log(1 + (n - len(postings) + .5) / (len(postings) + .5))
            for i, tf in postings:
                norm = 1.2 * (.25 + .75 * self.lengths[i] / self.avg)
                scores[i] += idf * tf * 2.2 / (tf + norm)
        return [{"id": i + 1, "score": scores[i], **self.rows[i]}
                for i in sorted(scores, key=lambda i: (-scores[i], i))[:max(0, k)]]
