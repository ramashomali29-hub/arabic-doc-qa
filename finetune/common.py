"""Shared by the fine-tuning scripts. Run the scripts from the project folder."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TUNED_MODEL = "models/tax-law-minilm"
LAW_PDF = "uploads/income_tax_law_2014.pdf"
QUESTIONS = os.path.join(HERE, "train_questions.json")
TESTS = os.path.join(HERE, "test_questions.json")
MAX_TOKENS = 256  # the original model reads only 128 tokens, less than most chunks


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def law_chunks():
    """The chunks of the law, exactly as the app indexes them."""
    if not os.path.exists(LAW_PDF):
        sys.exit(f"Put the law at {LAW_PDF} first (see Quick Start in the README).")
    from chunking import build_chunks
    from pdftext import read_pdf
    return [c for c in build_chunks(list(enumerate(read_pdf(LAW_PDF), 1)), LAW_PDF) if c.metadata.get("article")]


def words(text):
    from textutil import search_words
    return set(search_words(text))


def too_similar(a, b, limit=0.6):
    """Share of common words: used to keep test questions out of the training data."""
    return len(a & b) / max(len(a | b), 1) >= limit
