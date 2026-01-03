from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def parse_pdf(path: str | Path) -> str:
    p = Path(path)
    reader = PdfReader(str(p))
    pages_text: list[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        pages_text.append(extracted)
    return "\n".join(pages_text)


def parse_text_file(path: str | Path, *, encoding: str = "utf-8") -> str:
    p = Path(path)
    return p.read_text(encoding=encoding, errors="ignore")


def parse_document(path: str | Path) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(p)
    if suffix in {".txt", ".md"}:
        return parse_text_file(p)
    raise ValueError(f"Unsupported file type: {suffix}")
