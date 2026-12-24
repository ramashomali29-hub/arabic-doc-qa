import pytest
from langchain_core.documents import Document

from articles import split_articles, split_sections
from llm import LLMConfigError, llm_settings
from pdftext import fix_spelling, tidy
from tax import income_tax
from decimal import Decimal

from textutil import number_words, search_words
from vectorstore import FaissStore


@pytest.mark.parametrize("args,total", [
    ({"annual_income": 40000, "taxpayer_expenses": 1000}, "5000.00"),  # PwC's published sample calculation
    ({"annual_income": 30000, "has_dependents": True}, "1050.00"),
    ({"annual_income": 9000}, "0.00"),
    ({"annual_income": 9001}, "0.00"),    # 0.05 is rounded down to the dinar (Article 11)
    ({"annual_income": 9030.9}, "1.00"),
    ({"annual_income": 209000}, "47500.00"),      # exactly 200,000 taxable: no national contribution
    ({"annual_income": 1109000}, "286500.00"),    # 277,500 tax + 9,000 contribution
])
def test_income_tax(args, total):
    assert income_tax(**args)["total_tax"] == total


def test_expense_caps():
    r = income_tax(50000, True, 5000, 5000, 5, 9000)
    assert r["total_exemptions"] == "23000.00"  # the family maximum


def test_negative_income_rejected():
    with pytest.raises(ValueError):
        income_tax(-1)


def test_split_articles_handles_both_heading_orders_and_references():
    pages = [(1, "مقدمة\n( 1المادة )\nيسمى هذا القانون\n( 2المادة ) *\nالتعريفات"),
             (2, "تتمة\nالمادة (٣)-\nوفق أحكام\nالمادة 11\nمن هذا القانون\nالمادة 4\nنص")]
    arts = split_articles(pages)
    assert [(a["number"], a["page"]) for a in arts] == [(1, 1), (2, 1), (3, 2), (4, 2)]
    assert arts[1]["text"] == "التعريفات\nتتمة"
    assert "المادة 11" in arts[2]["text"]  # a reference inside the text is not a heading


@pytest.mark.parametrize("line,is_heading", [
    ("( 1المادة )", True), ("( 1) المادة", True), ("( 1* ) المادة", True), ("المادة -١-", True),
    ("\ufe8d\ufedf\ufee4\ufe8e\ufea9\ufe93 1", True),  # presentation-form letters
    ("المادة 1 من هذا القانون", False), ("مادة", False),
])
def test_article_heading_forms(line, is_heading):
    assert bool(split_articles([(1, line)])) is is_heading


def test_sections_keep_the_page_of_each_piece():
    s = split_sections([(1, "مقدمة\nالمادة 1\nأ"), (2, "ب\nالمادة 2\nج")])
    assert [(x["number"], x["page"], x["text"]) for x in s] == [(None, 1, "مقدمة"), (1, 1, "أ"), (1, 2, "ب"), (2, 2, "ج")]


def test_swapped_lam_alef_is_fixed_only_when_sure():
    known = {"ثلاثون", "خلال", "المال", "الأولى", "ثالث"}
    assert fix_spelling("ثالثون األولى المال ثالث", known) == "ثلاثون الأولى المال ثالث"
    assert fix_spelling("ال يجوز وال يقبل", set()) == "لا يجوز ولا يقبل"


def test_tidy_fixes_brackets_percent_and_footnotes():
    raw = "13\r\n-3 )%35( للبنوك )أ(\r\n" + "ـ" * 40 + "\r\n*حاشية 5547"
    assert tidy(raw) == "-3 (35%) للبنوك (أ)"


def test_search_words_match_across_prefixes():
    assert search_words("البنوك") == search_words("للبنوك") == search_words("بالبنوك") == ["بنوك"]


@pytest.mark.parametrize("text,number", [
    ("تسعة آلاف دينار", 9000), ("الخمسة آلاف دينار", 5000), ("ألف دينار", 1000), ("مليون دينار", 1000000),
    ("مائتي ألف دينار", 200000), ("خمسة وثلاثون بالمائة", 35), ("خمسة عشر يوما", 15), ("خلال تسعين يوما", 90),
    ("عشرون بالمائة", 20), ("أربع سنوات", 4), ("خمسين ألف", 50000),
])
def test_number_words(text, number):
    assert Decimal(number).normalize() in number_words(text)


class LetterEmbeddings:
    def embed_query(self, text):
        return [text.count(c) + 0.01 for c in "abcd"]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def test_faiss_search_reload_and_replace(tmp_path):
    folder = str(tmp_path / "f")
    store = FaissStore(LetterEmbeddings(), folder)
    assert store.search("a") == []
    store.add_documents([Document("aaa", metadata={"source": "1"}), Document("bbb", metadata={"source": "2"}),
                         Document("ccc", metadata={"source": "1"})])
    store = FaissStore(LetterEmbeddings(), folder)
    doc, score = store.search("bb", k=1)[0]
    assert doc.page_content == "bbb" and score == pytest.approx(1, abs=0.01)
    store.delete_source("1")
    assert [d.page_content for d, _ in store.search("c", k=4)] == ["bbb"]


def test_llm_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        llm_settings()
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert llm_settings()[0] == "gemini"
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(LLMConfigError):
        llm_settings()


def test_eval_questions_match_the_calculator():
    import json
    import pathlib
    import sys
    root = pathlib.Path(__file__).parent.parent
    sys.path.insert(0, str(root / "evals"))
    from run_evals import grade
    cases = json.loads((root / "evals" / "questions.json").read_text(encoding="utf-8"))
    assert len({c["id"] for c in cases}) == len(cases)
    case = next(c for c in cases if c["id"] == "calc_monthly")
    total = income_tax(12000)["total_tax"]
    assert grade(case, {"answer": f"{total} دينار", "grounded": True,
                        "steps": [{"tool": "calculate_income_tax"}]}) == (True, True)
    assert grade(case, {"answer": "200", "grounded": True, "steps": []}) == (False, False)
