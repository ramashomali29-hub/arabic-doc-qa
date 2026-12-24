"""Index a PDF from the command line: python ingest.py uploads/income_tax_law_2014.pdf"""
import os
import sys

from articles import find_article
from rag import add_pdf

if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.path.isfile(sys.argv[1]):
        sys.exit("Usage: python ingest.py <file.pdf>")
    # same path format as the /upload endpoint, so re-indexing replaces the old chunks
    path = os.path.normpath(sys.argv[1])
    print("Chunks:", add_pdf(path))
    numbers = [n for n in range(1, 200) if any(a["file"] == os.path.basename(path) for a in find_article(n))]
    print("Articles:", len(numbers), numbers)
    missing = sorted(set(range(1, max(numbers, default=0))) - set(numbers))
    if missing:
        print("Missing articles:", missing)
    if not numbers:
        print("No article headings were recognised, so get_article will find nothing in this file.")
