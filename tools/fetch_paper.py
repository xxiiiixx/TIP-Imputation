"""Fetch the full text of an arXiv paper and save it as plain text.

Why this exists: on this machine every schannel-based TLS client (curl.exe,
PowerShell's Invoke-WebRequest, git with its default backend) fails with
``SEC_E_NO_CREDENTIALS (0x8009030E)``, so the usual "curl the arXiv API" route
is dead.  Python's ssl module uses OpenSSL and works, so this tool talks to
arXiv directly and gives us full text instead of abstracts.

Usage:
    python tools/fetch_paper.py --id 2610.13599
    python tools/fetch_paper.py --id 2610.13599 --out _papers/echotab.txt
    python tools/fetch_paper.py --id 2610.13599 --section 3 --section 4
    python tools/fetch_paper.py --query "bag level contrastive tabular" --list

It tries the publisher HTML render (arxiv.org/html/<id>) first, then ar5iv, and
falls back to the abstract page so you at least get something citable.
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

import lxml.html

UA = "Mozilla/5.0 (compatible; paper-fetch/1.0)"

HTML_SOURCES = (
    "https://arxiv.org/html/{id}v1",
    "https://arxiv.org/html/{id}",
    "https://ar5iv.labs.arxiv.org/html/{id}",
)
ABS_SOURCE = "https://arxiv.org/abs/{id}"
API_SOURCE = (
    "http://export.arxiv.org/api/query?search_query={q}&start=0&max_results={n}"
)


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean_text(node) -> str:
    for bad in node.xpath("//script | //style | //nav | //footer"):
        bad.getparent().remove(bad)
    text = " ".join(node.text_content().split())
    return text


def fetch_fulltext(arxiv_id: str) -> tuple[str, str]:
    """Return (source_url, text) for the best available rendering."""
    errors = []
    for template in HTML_SOURCES:
        url = template.format(id=arxiv_id)
        try:
            raw = _get(url)
        except Exception as exc:  # noqa: BLE001 - report and try the next source
            errors.append(f"{url}: {type(exc).__name__} {exc}")
            continue
        if len(raw) < 20000:  # ar5iv stub pages are small
            errors.append(f"{url}: too small ({len(raw)} bytes)")
            continue
        doc = lxml.html.fromstring(raw)
        return url, _clean_text(doc)
    try:
        raw = _get(ABS_SOURCE.format(id=arxiv_id))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{ABS_SOURCE.format(id=arxiv_id)}: {exc}")
        raise RuntimeError("could not fetch full text\n  " + "\n  ".join(errors)) from exc
    doc = lxml.html.fromstring(raw)
    return ABS_SOURCE.format(id=arxiv_id), "[ABSTRACT ONLY] " + _clean_text(doc)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Crude split on arXiv HTML heading markers such as '3 Method'."""
    pattern = re.compile(r"(?<![\w.])(\d{1,2}(?:\.\d{1,2})?)\s+([A-Z][^.]{2,80}?)\s+(?=[A-Z])")
    marks = [(m.start(), m.group(0).strip()) for m in pattern.finditer(text)]
    if not marks:
        return [("full", text)]
    out = []
    for i, (pos, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        out.append((title, text[pos:end]))
    return out


def search_api(query: str, limit: int = 10) -> list[tuple[str, str]]:
    q = urllib.parse.quote(f"all:{query}")
    raw = _get(API_SOURCE.format(q=q, n=limit))
    doc = lxml.etree.fromstring(raw) if hasattr(lxml, "etree") else None
    if doc is None:
        from lxml import etree  # noqa: PLC0415

        doc = etree.fromstring(raw)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for entry in doc.findall("a:entry", ns):
        ident = entry.findtext("a:id", default="", namespaces=ns).rsplit("/", 1)[-1]
        title = " ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split())
        out.append((ident, title))
    return out


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--id", help="arXiv id, e.g. 2610.13599 or 2610.13599v2")
    ap.add_argument("--out", help="write plain text here (default: print a summary)")
    ap.add_argument("--chars", type=int, default=6000, help="chars to print when no --out")
    ap.add_argument("--section", action="append", default=[], help="print sections whose title contains this")
    ap.add_argument("--query", help="arXiv API search instead of fetching one paper")
    ap.add_argument("--list", action="store_true", help="with --query: list results only")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.query:
        for ident, title in search_api(args.query, limit=25):
            print(f"{ident}\t{title}")
        return 0

    if not args.id:
        ap.error("either --id or --query is required")

    url, text = fetch_fulltext(args.id)
    print(f"# source: {url}\n# chars: {len(text)}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# {args.id}\n# source: {url}\n\n{text}", encoding="utf-8")
        print(f"# written: {out}")
    if args.section:
        for title, body in split_sections(text):
            if any(key.lower() in title.lower() for key in args.section):
                print(f"\n=== {title} ===\n{body[:8000]}")
        return 0
    if not args.out:
        print(text[: args.chars])
    return 0


if __name__ == "__main__":
    sys.exit(main())
