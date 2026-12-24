"""Splits a law into its articles so one can be fetched by number.

Vector search is weak at "give me article 11", because a number carries almost no meaning.
"""
import json
import os
import re
import unicodedata

from textutil import western_digits

ARTICLES_PATH = os.getenv("ARTICLES_PATH", os.path.join("law_index", "articles.json"))

# A heading is a line with only the word and its number. PDF extraction can put the
# number first, e.g. "( 11المادة ) *", so both orders are accepted.
_SEP = r"[\s()\[\]*:\-–.]*"
_HEADING = re.compile(rf"^{_SEP}(?:(?:ال)?مادة{_SEP}(\d{{1,3}})|(\d{{1,3}}){_SEP}(?:ال)?مادة){_SEP}$")
# a heading may be a few numbers ahead (one was missed), but a big jump is a reference in the text
MAX_GAP = 3


def split_sections(pages):
    """pages: list of (page_number, text).

    Returns [{"number", "page", "text"}, ...] in reading order: one item per article per page,
    so each piece keeps its real page. Text before the first article has number None.
    """
    found, current = [], {"number": None, "page": None, "lines": []}
    for page, text in pages:
        current = {"number": current["number"], "page": page, "lines": []}
        found.append(current)
        for line in (text or "").splitlines():
            # NFKC turns presentation-form letters, common in Arabic PDFs, into normal ones
            m = _HEADING.match(western_digits(unicodedata.normalize("NFKC", line)).replace("ـ", ""))
            number = int(m.group(1) or m.group(2)) if m else None
            last = current["number"] or 0
            if number and last < number <= last + MAX_GAP:
                current = {"number": number, "page": page, "lines": []}
                found.append(current)
            else:
                current["lines"].append(line)
    sections = [{"number": a["number"], "page": a["page"], "text": "\n".join(a["lines"]).strip()} for a in found]
    return [s for s in sections if s["text"] or s["number"]]


def split_articles(pages):
    """Whole articles: [{"number", "page" (where it starts), "text"}, ...]."""
    articles = {}
    for s in split_sections(pages):
        if s["number"] in articles:
            articles[s["number"]]["text"] = f"{articles[s['number']]['text']}\n{s['text']}".strip()
        elif s["number"]:
            articles[s["number"]] = dict(s)
    return list(articles.values())


def _load():
    if not os.path.exists(ARTICLES_PATH):
        return {}
    with open(ARTICLES_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_articles(file, pages):
    """Replace the stored articles of one file. Returns how many were found."""
    data = _load()
    data[file] = split_articles(pages)
    os.makedirs(os.path.dirname(ARTICLES_PATH) or ".", exist_ok=True)
    with open(ARTICLES_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return len(data[file])


def find_article(number):
    """The article with this number from every uploaded file that has it."""
    return [{"file": file, **a} for file, items in _load().items() for a in items if a["number"] == number]
