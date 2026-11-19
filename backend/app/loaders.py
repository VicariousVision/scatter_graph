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

    ``ingest_pdf`` reads the text once for schema extraction and the pipeline then loads the
    same file again. Converting a long PDF takes tens of seconds, so the last result is kept
    and the second call reuses it.
    """

    def __init__(self) -> None:
        super().__init__()
        self._cached_file: str | None = None
        self._cached_text: str = ""

    def load_file(self, file: str, fs: AbstractFileSystem) -> str:  # type: ignore[override]
        """Convert a PDF to Markdown text (instance method here, static in the base class)."""
        if file == self._cached_file:
            return self._cached_text
        try:
            with fs.open(file, "rb") as fp:
                doc = pymupdf.open(stream=fp.read(), filetype="pdf")
            try:
                text = pymupdf4llm.to_markdown(doc, show_progress=False)
            finally:
                doc.close()
        except Exception as e:
            raise PdfLoaderError(e)
        self._cached_file, self._cached_text = file, text
        return text
