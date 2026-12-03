"""Offline retrieval evaluation. Not a benchmark of generated answer quality."""
import json
from pathlib import Path
from rag import Retriever

CASES = [
    ("What is the refund window?", "refunds.md"),
    ("Are digital downloads refundable?", "refunds.md"),
    ("How long does express shipping take?", "shipping.md"),
    ("Where are tracking details sent?", "shipping.md"),
    ("What does the warranty cover?", "warranty.md"),
    ("Does warranty cover accidental damage?", "warranty.md"),
    ("How do I reset my password?", "account.md"),
    ("When does a password reset link expire?", "account.md"),
    ("When is human support available?", "support.md"),
    ("Who handles disputed payments?", "support.md"),
    ("Who discovered Neptune?", None),
    ("Explain photosynthesis in oak trees", None),
]


def evaluate(strategy):
    retriever = Retriever(strategy=strategy, size=45, overlap=10)
    rows = []
    for question, expected in CASES:
        hits = retriever.search(question)
        rows.append({"question": question, "expected_source": expected,
                     "retrieved_sources": [h["source"] for h in hits],
                     "top1_correct": bool(hits and hits[0]["source"] == expected) if expected else None,
                     "hit_at_3": any(h["source"] == expected for h in hits) if expected else None,
                     "correct_refusal": not hits if expected is None else None})
    answerable = [r for r in rows if r["expected_source"]]
    unknown = [r for r in rows if not r["expected_source"]]
    return {"strategy": strategy, "chunk_size_words": 45, "overlap_words": 10,
            "threshold": .16, "retriever": "tfidf", "cases": len(rows),
            "top1_source_accuracy": sum(r["top1_correct"] for r in answerable) / len(answerable),
            "source_hit_at_3": sum(r["hit_at_3"] for r in answerable) / len(answerable),
            "unanswerable_rejection_rate": sum(r["correct_refusal"] for r in unknown) / len(unknown),
            "limitations": "Tiny synthetic author-written smoke set; source-level relevance only. No held-out benchmark, no generated-answer faithfulness evaluation.",
            "details": rows}


if __name__ == "__main__":
    results = [evaluate(strategy) for strategy in ["fixed", "paragraph"]]
    path = Path("reports/retrieval-evaluation.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))
