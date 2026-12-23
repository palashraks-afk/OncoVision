# pdf_parser.py

import io
import re
from typing import Dict

import pandas as pd
import pdfplumber


# Very simple example markers. Adjust patterns and names to match your real reports.
MARKER_PATTERNS = {
    "WBC": r"WBC[^0-9]*([\d\.]+)",
    "RBC": r"RBC[^0-9]*([\d\.]+)",
    "Hemoglobin": r"H.?b[^0-9]*([\d\.]+)",
    "Platelets": r"Platelets?[^0-9]*([\d\.]+)",
}


def _extract_text_from_pdf(file) -> str:
    """Extract raw text from a PDF file-like object or bytes."""
    if hasattr(file, "read"):
        file_bytes = file.read()
        file.seek(0)
    else:
        file_bytes = file

    text_chunks = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_chunks.append(page_text)
    return "\n".join(text_chunks)


def extract_blood_markers(file) -> pd.Series:
    """
    Extract basic blood markers from PDF text.

    Returns a pandas Series with marker names as index.
    """
    text = _extract_text_from_pdf(file)

    results: Dict[str, float] = {}
    for name, pattern in MARKER_PATTERNS.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                results[name] = float(match.group(1))
            except ValueError:
                results[name] = None
        else:
            results[name] = None

    return pd.Series(results)