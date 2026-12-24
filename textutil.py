"""Small helpers for Arabic text and numbers."""
import re
from decimal import Decimal

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def western_digits(text):
    return (text or "").translate(_DIGITS)


def search_words(text):
    """Words for keyword search: spelling variants are unified and prefixes like ال and لل are removed."""
    text = western_digits(text).lower()
    text = re.sub("[\u064b-\u0652ـ]", "", text)
    text = re.sub("[أإآ]", "ا", text).replace("ة", "ه").replace("ى", "ي")
    return [re.sub("^(?:و?ال|[وف]?[بك]ال|و?لل)(?=.{3})", "", w) for w in re.findall(r"\w+", text)]


def numbers_in(text):
    """Every number in the text as a set, so 9,000 and ٩٠٠٠ and 9000.00 are all equal."""
    text = western_digits(text).replace("٬", ",").replace("٫", ".")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return {Decimal(n).normalize() for n in re.findall(r"\d+(?:\.\d+)?", text)}


_UNITS = ["واحد", "اثن", "ثلاث", "اربع", "خمس", "ست", "سبع", "ثمان", "تسع", "عشر"]
_NUMBER_WORDS = {"احد": 1, "اثنا": 2, "اثني": 2, "اثنين": 2, "مائه": 100, "مئه": 100,
                 "مائتي": 200, "مائتين": 200, "مئتي": 200, "مئتين": 200, "ثماني": 8, "ثمانيه": 8}
for _i, _w in enumerate(_UNITS, 1):
    _NUMBER_WORDS |= {_w: _i, _w + "ه": _i}
    if _i >= 3:
        _tens = 20 if _i == 10 else _i * 10  # the word for 20 comes from the word for 10
        _NUMBER_WORDS |= {_w + "ون": _tens, _w + "ين": _tens, _w + "مائه": _i * 100, _w + "مئه": _i * 100}
_SCALES = {"الف": 1000, "الاف": 1000, "الفين": 2000, "مليون": 1000000}


def number_words(text):
    """Numbers written as Arabic words: "تسعة آلاف" gives 9000, "خمسة وثلاثون" gives 35."""
    text = re.sub("[\u064b-\u0652ـ]", "", text or "")
    text = re.sub("[أإآ]", "ا", text).replace("ة", "ه")
    found, total, part = set(), 0, 0
    for word in [*re.findall(r"\w+|[^\w\s]", text), ""]:
        if word not in _NUMBER_WORDS and word not in _SCALES:
            word = re.sub("^و?(?:ال(?!ف|اف))?", "", word)
        if word in _NUMBER_WORDS:
            part += _NUMBER_WORDS[word]
        elif word in _SCALES:
            scale = _SCALES[word]
            total += scale if scale == 2000 else (part or 1) * scale
            part = 0
        else:
            if total + part:
                found.add(Decimal(total + part).normalize())
            total = part = 0
    return found
