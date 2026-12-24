"""Fine-tuning helpers that need no model download. The loss test runs only where PyTorch is installed."""
import json
import pathlib
import random
import sys

import pytest

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "finetune"))

from chunking import build_chunks, fuse  # noqa: E402
import common  # noqa: E402
import make_questions  # noqa: E402


def test_chunks_carry_article_and_page():
    chunks = build_chunks([(1, "المادة 1\nنص أول"), (2, "تتمة\nالمادة 2\nنص ثان")], "law.pdf", ocr_pages={2})
    assert [(c.metadata["article"], c.metadata["page"], c.metadata["ocr"]) for c in chunks] == [
        (1, 0, False), (1, 1, True), (2, 1, True)]
    assert chunks[0].page_content.startswith("المادة 1\n")


def test_fuse_prefers_an_article_found_by_both_searches():
    a, b, c = build_chunks([(1, "المادة 1\nأ\nالمادة 2\nب\nالمادة 3\nج")], "law.pdf")
    best = fuse([[(a, 0.9), (b, 0.8)], [(b, None), (c, None)]], k=2)
    assert best[0]["doc"].metadata["article"] == 2 and best[0]["score"] == 0.8


def test_training_data_never_contains_test_questions_or_article_numbers():
    tests = json.loads((ROOT / "finetune" / "test_questions.json").read_text(encoding="utf-8"))
    test_words = [common.words(t["question"]) for t in tests["questions"]]
    copy = tests["questions"][0]["question"]
    kept, dropped = make_questions.clean([copy, "شو بتحكي المادة 5؟", "كيف أحسب ضريبة راتبي الشهري؟"], test_words)
    assert kept == ["كيف أحسب ضريبة راتبي الشهري؟"] and dropped == 1


def test_question_sets_are_separate():
    tests = json.loads((ROOT / "finetune" / "test_questions.json").read_text(encoding="utf-8"))
    held_out = set(tests["held_out_articles"])
    for t in tests["questions"]:
        assert (t["articles"][0] in held_out) == (t["group"] == "unseen_article")
    path = ROOT / "finetune" / "train_questions.json"
    if path.exists():
        pairs = json.loads(path.read_text(encoding="utf-8"))["pairs"]
        assert not held_out & {p["article"] for p in pairs}


def test_contrastive_loss_and_batches():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    import train
    q = torch.eye(3)
    hard = -torch.eye(3)
    assert train.contrastive_loss(q, q, hard, 0.05) < 0.01                       # right passages are closest
    assert train.contrastive_loss(q, q.roll(1, 0), hard, 0.05) > 5               # wrong ones are closest
    pairs = [{"article": i % 4} for i in range(20)]
    for batch in train.batches(pairs, 16, random.Random(1)):
        assert len({pairs[i]["article"] for i in batch}) == len(batch)
