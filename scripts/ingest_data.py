from pathlib import Path
from typing import Any, Dict, List

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter


def parse_metadata(file_path: Path) -> dict[str, str]:
    """Company_FYXX_QX.pdf -> company, fy, quarter. The company part may contain underscores."""
    parts = file_path.stem.split('_')
    quarter = parts[-1]
    fy = parts[-2]
    company = "_".join(parts[:-2])

    return {
        "company": company,
        "fy": fy,
        "quarter": quarter
    }


def get_chunks_from_pdf(file_path: Path, metadata: dict[str, str]) -> List[Dict[str, Any]]:
    chunks = []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue

            # Split page by page so every chunk has exactly one page number.
            page_texts = text_splitter.split_text(text)

            for t in page_texts:
                chunks.append(
                    {
                        "company": metadata["company"],
                        "fy": metadata["fy"],
                        "quarter": metadata["quarter"],
                        "page_number": page.page_number,
                        "content": t
                    }
                )

    return chunks
