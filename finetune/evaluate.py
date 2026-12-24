"""Step 3: compare the original and the fine-tuned model on questions neither was trained on.

    python finetune/evaluate.py

first   how often the right article is the first result
top 4   how often it is in the first four (the agent reads four)
MRR     1.0 if it is always first, 0.5 if always second, ...
"hybrid" adds the keyword search, which is what the agent really uses.
"""
import os
import random

import common
from rank_bm25 import BM25Plus
from sentence_transformers import SentenceTransformer

from chunking import fuse
from textutil import search_words


def first_right(order, articles):
    """Position of the first right article, starting at 1; None if it is missing."""
    return next((i for i, a in enumerate(order, 1) if a in articles), None)


def summary(positions):
    n = len(positions)
    return {"first": round(100 * sum(p == 1 for p in positions) / n, 1),
            "top4": round(100 * sum(p is not None and p <= 4 for p in positions) / n, 1),
            "mrr": round(sum(1 / p for p in positions if p) / n, 3)}


def best_threshold(inside, outside):
    """The score that best separates law questions from other questions."""
    options = [x / 100 for x in range(5, 90)]
    quality = {t: sum(s >= t for s in inside) / len(inside) + sum(s < t for s in outside) / len(outside) for t in options}
    top = max(quality.values())
    good = [t for t in options if quality[t] == top]
    return good[len(good) // 2]


def measure(model, chunks, index, tests):
    passages = model.encode([c.page_content for c in chunks], normalize_embeddings=True)
    scores = model.encode([t["question"] for t in tests["questions"]], normalize_embeddings=True) @ passages.T
    other = (model.encode(tests["out_of_scope"], normalize_embeddings=True) @ passages.T).max(axis=1)
    meaning, hybrid = [], []
    for t, row in zip(tests["questions"], scores):
        ranked = sorted(range(len(chunks)), key=lambda i: -row[i])
        order = list(dict.fromkeys(chunks[i].metadata["article"] for i in ranked))
        meaning.append(first_right(order, t["articles"]))
        words = index.get_scores(search_words(t["question"]))
        by_words = sorted(range(len(chunks)), key=lambda i: -words[i])[:12]
        merged = fuse([[(chunks[i], float(row[i])) for i in ranked[:12]], [(chunks[i], None) for i in by_words]], 12)
        hybrid.append(first_right([g["doc"].metadata["article"] for g in merged], t["articles"]))

    groups = {"all": None, "articles in training": "seen_article", "articles never in training": "unseen_article"}
    table = {}
    for name, group in groups.items():
        rows = [i for i, t in enumerate(tests["questions"]) if group in (None, t["group"])]
        table[name] = {"questions": len(rows), "meaning": summary([meaning[i] for i in rows]),
                       "hybrid": summary([hybrid[i] for i in rows])}

    # half of the questions choose the threshold, the other half measure it
    order = random.Random(1)
    inside, outside = scores.max(axis=1).tolist(), other.tolist()
    order.shuffle(inside)
    order.shuffle(outside)
    a, b = len(inside) // 2, len(outside) // 2
    t = best_threshold(inside[:a], outside[:b])
    threshold = {"min_score": t,
                 "law_questions_accepted": round(100 * sum(s >= t for s in inside[a:]) / len(inside[a:]), 1),
                 "other_questions_blocked": round(100 * sum(s < t for s in outside[b:]) / len(outside[b:]), 1)}
    return {"results": table, "threshold": threshold, "positions": {"meaning": meaning, "hybrid": hybrid}}


def main():
    tests = common.read_json(common.TESTS)
    chunks = common.law_chunks()
    index = BM25Plus([search_words(c.page_content) for c in chunks])
    versions = [("original (128 tokens)", common.BASE_MODEL, None),
                (f"original ({common.MAX_TOKENS} tokens)", common.BASE_MODEL, common.MAX_TOKENS)]
    if os.path.isdir(common.TUNED_MODEL):
        versions.append(("fine-tuned", common.TUNED_MODEL, None))
    report = {}
    for name, path, tokens in versions:
        model = SentenceTransformer(path)
        if tokens:
            model.max_seq_length = tokens
        report[name] = measure(model, chunks, index, tests)

    for group in ("all", "articles in training", "articles never in training"):
        n = report[versions[0][0]]["results"][group]["questions"]
        print(f"\n{group} ({n} questions)\n{'':24}{'meaning only':^24}{'hybrid':^24}")
        print(f"{'':24}" + f"{'first':>8}{'top 4':>8}{'MRR':>8}" * 2)
        for name, r in report.items():
            cells = [r["results"][group][k] for k in ("meaning", "hybrid")]
            print(f"{name:24}" + "".join(f"{c['first']:>7}%{c['top4']:>7}%{c['mrr']:>8}" for c in cells))
    print("\nRefusing questions that are not about the law")
    for name, r in report.items():
        t = r["threshold"]
        print(f"{name:24}MIN_SCORE={t['min_score']:.2f}  accepts {t['law_questions_accepted']}% of law questions, "
              f"blocks {t['other_questions_blocked']}% of the others")
    if len(versions) == 3:
        for kind in ("meaning", "hybrid"):
            old, new = (report[versions[i][0]]["positions"][kind] for i in (0, 2))
            pairs = [(o or 99, n or 99) for o, n in zip(old, new)]
            print(f"\nFine-tuned against the original, {kind}: better on {sum(n < o for o, n in pairs)} questions, "
                  f"worse on {sum(n > o for o, n in pairs)}, same on {sum(n == o for o, n in pairs)}")
    common.write_json("finetune/results.json", report)
    print("\nSaved finetune/results.json")


if __name__ == "__main__":
    main()
