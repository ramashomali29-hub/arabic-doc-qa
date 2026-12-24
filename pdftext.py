"""Reads Arabic PDFs cleanly by combining two readers.

On the tax law, PDFium keeps lines and numbers in order but swaps the letters of lam-alef
("ثالثون" instead of "ثلاثون"). pypdf spells the words correctly but scatters the numbers.
So the layout comes from PDFium and the spelling is corrected with pypdf's words.
"""
import re
import unicodedata

import pypdf
import pypdfium2

_WORD = re.compile(r"[\u0621-\u0652]+")
_SWAPPED = re.compile("[اأإآ]ل")
# alone, these can only be a swapped "لا": reading "may not" as "the" would change the law
_NOT = re.compile(r"(?<![\u0621-\u0652])([وف]?)ال(?![\u0621-\u0652])")
_FOOTNOTE_LINE = re.compile("ـ{20,}")


def _spellings(word):
    """The word with every combination of swapped lam-alef letters put back."""
    options = [""]
    i = 0
    while i < len(word):
        if word[i] in "اأإآ" and word[i + 1:i + 2] == "ل":
            options = [o + pair for o in options for pair in (word[i:i + 2], "ل" + word[i])]
            i += 2
        else:
            options = [o + word[i] for o in options]
            i += 1
    return options


def fix_spelling(text, known_words):
    """Replace a word only if it is unknown and exactly one corrected form is known."""
    def fix(m):
        word = m.group()
        if word in known_words or not _SWAPPED.search(word) or len(word) > 25:
            return word
        matches = {s for s in _spellings(word) if s in known_words}
        if len(matches) == 1:
            return matches.pop()
        return re.sub("ا([اأإآ])ل", r"ال\1", word)  # these three letters never occur in a real word
    return _WORD.sub(fix, _NOT.sub(r"\1لا", text))


def _unmirror(line):
    """A line whose first bracket is a closing one was stored mirrored."""
    first = re.search(r"[()]", line)
    return line.translate(str.maketrans("()", ")(")) if first and first.group() == ")" else line


def tidy(text):
    """Fix mirrored brackets and percent signs, and drop the page number and footnotes."""
    text = unicodedata.normalize("NFKC", text.replace("\r", ""))
    text = re.sub("[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text)  # invisible direction marks
    text = _FOOTNOTE_LINE.split(text)[0]
    text = "\n".join(_unmirror(line) for line in text.split("\n"))
    text = re.sub(r"%\s?(\d+(?:\.\d+)?)", r"\1%", text)
    return re.sub(r"\A\s*\d{1,4}\s*\n", "", text).strip()


def _layout_text(textpage):
    """The page text, with pieces of one printed line put back in reading order.

    PDFium sometimes returns one printed line as two lines in the wrong order, which can move
    an amount next to the wrong year. Such pieces have the same height on the page, so their
    words are sorted from right to left. Lines that came out whole are not touched.
    """
    lines, line = [], []
    for i, char in enumerate(textpage.get_text_range()):
        if char == "\n":
            lines.append(line)
            line = []
        elif char != "\r":
            line.append((char, i))
    lines.append(line)

    rows = []  # [bottom, top, [lines]]
    for line in lines:
        boxes = [textpage.get_charbox(i) for char, i in line if not char.isspace()]
        boxes = [b for b in boxes if b[3] > b[1]]
        if not boxes:
            continue
        middle = sorted((b[1] + b[3]) / 2 for b in boxes)[len(boxes) // 2]
        if rows and abs(rows[-1][0] - middle) < 3:
            rows[-1][1].append(line)
        else:
            rows.append([middle, [line]])
    return "\n".join("".join(c for c, _ in pieces[0]) if len(pieces) == 1 else _join_pieces(textpage, pieces)
                     for _, pieces in rows)


def _join_pieces(textpage, pieces):
    words = []  # (left edge, right edge, text)
    for line in pieces:
        word = []
        for char, i in [*line, (" ", None)]:
            if not char.isspace():
                word.append((char, textpage.get_charbox(i)))
            elif word:
                words.append((min(b[0] for _, b in word), max(b[2] for _, b in word), "".join(c for c, _ in word)))
                word = []
    words.sort(key=lambda w: -w[1])
    text = words[0][2]
    for before, word in zip(words, words[1:]):
        text += ("" if before[0] - word[1] < 1 else " ") + word[2]  # touching pieces are one word
    return text


def read_pdf(path):
    """Return the text of each page."""
    reader = pypdf.PdfReader(path)
    spelled = [unicodedata.normalize("NFKC", p.extract_text() or "") for p in reader.pages]
    known = set(_WORD.findall(" ".join(spelled)))
    pdf = pypdfium2.PdfDocument(path)
    try:
        return [fix_spelling(tidy(_layout_text(page.get_textpage())), known) for page in pdf]
    finally:
        pdf.close()
