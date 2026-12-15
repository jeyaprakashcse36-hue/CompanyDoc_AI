from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

import pymupdf
from docx import Document
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl
from docx.text.paragraph import Paragraph
from docx.table import Table


BlockType = Literal["heading", "paragraph", "table"]


@dataclass
class DocumentBlock:
    text: str
    block_type: BlockType
    heading_path: tuple[str, ...] = ()
    page_number: int | None = None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _is_known_heading(text: str) -> bool:
    known = {
        "overview",
        "policy details",
        "key rules",
        "scope",
        "purpose",
        "responsibilities",
        "procedure",
        "exceptions",
        "approval process",
    }
    return text.strip().lower().rstrip(":") in known


def _update_heading_path(
    heading_path: list[str], heading: str, level: int
) -> tuple[str, ...]:
    level = max(1, min(level, 6))
    del heading_path[level - 1:]
    heading_path.append(heading)
    return tuple(heading_path)


def load_markdown(path: Path) -> list[DocumentBlock]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    blocks: list[DocumentBlock] = []
    heading_path: list[str] = []
    paragraph_lines: list[str] = []
    table_lines: list[str] = []

    def flush_paragraph():
        text = _clean(" ".join(paragraph_lines))
        if text:
            blocks.append(DocumentBlock(
                text=text,
                block_type="paragraph",
                heading_path=tuple(heading_path),
            ))
        paragraph_lines.clear()

    def flush_table():
        if table_lines:
            blocks.append(DocumentBlock(
                text="\n".join(_clean(line.strip().strip("|")) for line in table_lines),
                block_type="table",
                heading_path=tuple(heading_path),
            ))
            table_lines.clear()

    for line in lines:
        stripped = line.strip()

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            flush_paragraph()
            flush_table()
            level = len(heading_match.group(1))
            heading = _clean(heading_match.group(2))
            current_path = _update_heading_path(
                heading_path, heading, level
            )
            blocks.append(DocumentBlock(
                text=heading,
                block_type="heading",
                heading_path=current_path,
            ))
        elif stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            table_lines.append(stripped)
        else:
            flush_table()
            if stripped:
                paragraph_lines.append(stripped)
            else:
                flush_paragraph()

    flush_paragraph()
    flush_table()
    return blocks


def _iter_docx_blocks(document):
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def load_docx(path: Path) -> list[DocumentBlock]:
    document = Document(str(path))
    blocks: list[DocumentBlock] = []
    heading_path: list[str] = []

    for item in _iter_docx_blocks(document):
        if isinstance(item, Paragraph):
            text = _clean(item.text)
            if not text:
                continue

            style_name = item.style.name if item.style else ""
            match = re.match(r"Heading\s+(\d+)", style_name, re.I)

            if match:
                level = int(match.group(1))
                current_path = _update_heading_path(
                    heading_path, text, level
                )
                blocks.append(DocumentBlock(
                    text=text,
                    block_type="heading",
                    heading_path=current_path,
                ))
            else:
                blocks.append(DocumentBlock(
                    text=text,
                    block_type="paragraph",
                    heading_path=tuple(heading_path),
                ))

        elif isinstance(item, Table):
            rows = []
            for row in item.rows:
                cells = [_clean(cell.text) for cell in row.cells]
                rows.append(" | ".join(cells))

            table_text = "\n".join(row for row in rows if row.strip())
            if table_text:
                blocks.append(DocumentBlock(
                    text=table_text,
                    block_type="table",
                    heading_path=tuple(heading_path),
                ))

    return blocks


def load_pdf(path: Path) -> list[DocumentBlock]:
    pdf = pymupdf.open(str(path))
    blocks: list[DocumentBlock] = []
    heading_path: list[str] = []

    try:
        for page_index, page in enumerate(pdf):
            page_dict = page.get_text("dict")
            lines = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue

                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = _clean(" ".join(
                        span.get("text", "") for span in spans
                    ))
                    if not text:
                        continue

                    sizes = [
                        span.get("size", 0)
                        for span in spans
                        if span.get("text", "").strip()
                    ]
                    font_size = max(sizes, default=0)
                    is_bold = any(
                        "bold" in span.get("font", "").lower()
                        for span in spans
                    )
                    lines.append((text, font_size, is_bold))

            page_sizes = [item[1] for item in lines if item[1] > 0]
            median_size = sorted(page_sizes)[len(page_sizes) // 2] if page_sizes else 0

            for text, font_size, is_bold in lines:
                is_heading = (
                    _is_known_heading(text)
                    or (len(text) <= 80 and is_bold)
                    or (
                        len(text) <= 60
                        and text.isupper()
                        and any(char.isalpha() for char in text)
                    )
                    or (
                        not blocks
                        and len(text) <= 120
                    )
                )

                if is_heading:
                    level = (
                        1 if median_size and font_size >= median_size * 1.25
                        else 2
                    )
                    current_path = _update_heading_path(
                        heading_path, text, level
                    )
                    blocks.append(DocumentBlock(
                        text=text,
                        block_type="heading",
                        heading_path=current_path,
                        page_number=page_index + 1,
                    ))
                else:
                    blocks.append(DocumentBlock(
                        text=text,
                        block_type="paragraph",
                        heading_path=tuple(heading_path),
                        page_number=page_index + 1,
                    ))
    finally:
        pdf.close()

    return blocks


def load_document(path: Path) -> list[DocumentBlock]:
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()

    if extension in {".md", ".txt"}:
        return load_markdown(path)
    if extension == ".docx":
        return load_docx(path)
    if extension == ".pdf":
        return load_pdf(path)

    raise ValueError(f"Unsupported document format: {extension}")
