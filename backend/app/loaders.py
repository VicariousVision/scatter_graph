"""PDF loader that converts pages to Markdown so tables keep their rows and header cells."""
from __future__ import annotations

import logging

import pymupdf
import pymupdf4llm
from fsspec import AbstractFileSystem
from neo4j_graphrag.components.data_loader import PdfLoader
from neo4j_graphrag.exceptions import PdfLoaderError

logger = logging.getLogger(__name__)


class MarkdownPdfLoader(PdfLoader):
    """Drop-in replacement for the library's ``PdfLoader`` that emits Markdown.

    pypdf flattens tables into loose lines, so the extraction model cannot tell which cell
    belongs to which column. pymupdf4llm renders them as Markdown tables with the header row.
    Converting a long PDF takes tens of seconds, so ingestion loads each file only once.
    """

    def load_file(self, file: str, fs: AbstractFileSystem) -> str:  # type: ignore[override]
        """Convert a PDF to Markdown text (instance method here, static in the base class)."""
        try:
            with fs.open(file, "rb") as fp:
                doc = pymupdf.open(stream=fp.read(), filetype="pdf")
            try:
                return pymupdf4llm.to_markdown(doc, show_progress=False)
            finally:
                doc.close()
        except Exception as e:
            raise PdfLoaderError(e)
