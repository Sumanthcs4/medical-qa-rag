from pathlib import Path
import sys
import os
import fitz  # PyMuPDF
from src.utils.logger import setup_logger
logger = setup_logger()


class PDFProcessor:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

    def load_pdfs(self):
        logger.info(f"Scanning directory: {self.data_dir}")

        pdf_files = list(self.data_dir.glob("*.pdf"))

        if not pdf_files:
            logger.warning("No PDF files found")
            return []

        logger.info(f"Found {len(pdf_files)} PDFs")

        documents = []

        for pdf_path in pdf_files:
            try:
                text = self._extract_text(pdf_path)

                documents.append({
                    "text": text,
                    "source": pdf_path.name
                })

                logger.info(f"Loaded: {pdf_path.name}")

            except Exception:
                logger.exception(f"Failed to process {pdf_path.name}")

        logger.info(f"Successfully processed {len(documents)} documents")

        return documents

    def _extract_text(self, pdf_path: Path):
        text = ""

        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text()

        return text.strip()
