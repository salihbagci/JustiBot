"""Evaluate against independently prepared JSONL relevance judgments."""
import argparse,json
from hybrid import Hybrid
from fusion import metrics
from statistics import mean

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",default="data/cleaned_chat_format.jsonl")
    p.add_argument("--qrels",required=True)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    with open(args.qrels,encoding="utf-8") as f:
        rows=[json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("Empty evaluation set")
    index=Hybrid(args.corpus,args.device)
    for row in rows:
        if not row["relevant_ids"] or any(not isinstance(i,int) or not 1<=i<=len(index.lexical.rows) for i in row["relevant_ids"]):
            raise ValueError("Invalid relevance IDs")
    result={}
    for mode in ("bm25","dense","hybrid"):
        scores=[metrics(index.rank(row["question"],mode,5),row["relevant_ids"]) for row in rows]
        result[mode]={key+"@5":mean(s[key] for s in scores) for key in scores[0]}
    print(json.dumps({"queries":len(rows),"results":result},indent=2))
if __name__=="__main__":
    main()
