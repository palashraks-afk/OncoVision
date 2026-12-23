import re
from io import BytesIO
import pdfplumber
import pandas as pd

PATTERNS = {
    "Hemoglobin": r"(Hemoglobin|Hgb)\s*[:\-]?\s*([0-9.]+)",
    "WBC": r"(WBC)\s*[:\-]?\s*([0-9.]+)",
    "RBC": r"(RBC)\s*[:\-]?\s*([0-9.]+)",
    "Platelets": r"(Platelets|PLT)\s*[:\-]?\s*([0-9.]+)",
}

def extract_blood_markers(uploaded_file):
    text = ""
    with pdfplumber.open(BytesIO(uploaded_file.read())) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""

    markers = {}
    for name, pattern in PATTERNS.items():
        m = re.search(pattern, text, flags=re.I)
        if m:
            markers[name] = float(m.group(2))

    if not markers:
        raise RuntimeError("No markers found in PDF.")

    return pd.Series(markers)