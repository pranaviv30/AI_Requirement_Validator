"""Read and strictly validate supported document formats into requirement text lines."""

import csv
import io
from pathlib import Path
import re
from typing import List

from config import MAX_REQUIREMENTS

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

_REQ_COLUMN_KEYWORDS = {
    "requirement",
    "requirements",
    "requirement text",
    "description",
    "statement",
    "specification",
    "req_text",
    "user story",
    "req",
}


def validate_file_signature(file_name: str, file_bytes: bytes) -> None:
    """Validate file size and file signature magic bytes."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError(
            f"File exceeds maximum allowed size of 10 MB (received {len(file_bytes) / (1024*1024):.2f} MB)."
        )

    suffix = Path(file_name).suffix.casefold()

    if suffix == ".pdf":
        if not file_bytes.startswith(b"%PDF"):
            raise ValueError(f"Could not read '{file_name}': missing PDF header.")
    elif suffix == ".png":
        if not file_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Could not read '{file_name}': invalid PNG signature.")
    elif suffix in {".jpg", ".jpeg"}:
        if not file_bytes.startswith(b"\xff\xd8\xff"):
            raise ValueError(f"Could not read '{file_name}': invalid JPEG signature.")
    elif suffix in {".docx", ".xlsx"}:
        if not file_bytes.startswith(b"PK\x03\x04"):
            raise ValueError(f"Corrupted or invalid {suffix.upper()[1:]} archive (missing OpenXML signature).")
    elif suffix in {".txt", ".csv"}:
        # Ensure it's not a binary file disguised as text
        sample = file_bytes[:1024]
        if b"\x00" in sample:
            raise ValueError(f"Binary file cannot be processed as {suffix.upper()[1:]}.")


def read_requirements(file_name: str, file_bytes: bytes) -> List[str]:
    """Parse requirements from TXT, CSV, XLSX, DOCX, or PDF with signature validation."""
    validate_file_signature(file_name, file_bytes)
    suffix = Path(file_name).suffix.casefold()

    requirements = []

    if suffix == ".txt":
        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")
        requirements = [line.strip() for line in text.splitlines() if line.strip()]

    elif suffix == ".csv":
        try:
            content = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = file_bytes.decode("latin-1")

        rows = list(csv.reader(io.StringIO(content)))
        if not rows:
            return []

        # Auto-detect standard column
        header = [col.strip().casefold() for col in rows[0]]
        target_col = 0
        start_row = 0

        for col_idx, col_name in enumerate(header):
            if any(kw == col_name or kw in col_name for kw in _REQ_COLUMN_KEYWORDS):
                target_col = col_idx
                start_row = 1
                break

        for row in rows[start_row:]:
            if row and len(row) > target_col:
                val = row[target_col].strip()
                if val:
                    requirements.append(val)

    elif suffix == ".xlsx":
        try:
            import openpyxl
        except ImportError as exc:
            raise RuntimeError("XLSX support needs openpyxl.") from exc

        workbook = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
        sheet = workbook.active
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            return []

        # Auto-detect header column
        first_row = [str(c or "").strip().casefold() for c in rows[0]]
        target_col = 0
        start_row = 0

        for col_idx, col_name in enumerate(first_row):
            if any(kw == col_name or kw in col_name for kw in _REQ_COLUMN_KEYWORDS):
                target_col = col_idx
                start_row = 1
                break

        for row in rows[start_row:]:
            if row and len(row) > target_col and row[target_col] is not None:
                val = str(row[target_col]).strip()
                if val:
                    requirements.append(val)

    elif suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("DOCX support needs python-docx.") from exc

        doc = Document(io.BytesIO(file_bytes))
        for p in doc.paragraphs:
            text = p.text.strip()
            if text:
                requirements.append(text)

    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support needs pypdf.") from exc

        reader = PdfReader(io.BytesIO(file_bytes))
        extracted_pages = []
        for page in reader.pages:
            t = page.extract_text() or ""
            extracted_pages.append(t)

        full_text = "\n".join(extracted_pages)
        # Check for scanned or image-only PDF
        clean_chars = re.sub(r"\s+", "", full_text)
        if len(clean_chars) < 10:
            raise ValueError(
                "No readable text was found in this file. Upload a PDF where text can be selected."
            )

        requirements = [line.strip() for line in full_text.splitlines() if line.strip()]

    else:
        raise ValueError("Supported formats are TXT, CSV, XLSX, DOCX, and PDF.")

    if len(requirements) > MAX_REQUIREMENTS:
        requirements = requirements[:MAX_REQUIREMENTS]

    return requirements


def read_requirements_with_metadata(file_name: str, file_bytes: bytes) -> List[dict]:
    """Parse requirements and attach source_file, source_section, and source_line metadata."""
    lines = read_requirements(file_name, file_bytes)
    suffix = Path(file_name).suffix.casefold()
    section = None
    if suffix == ".docx":
        section = "Document Body"
    elif suffix in {".csv", ".xlsx"}:
        section = "Sheet1"
    elif suffix == ".pdf":
        section = "PDF Text"
    return [
        {
            "text": text,
            "source_file": file_name,
            "source_section": section,
            "source_line": idx,
        }
        for idx, text in enumerate(lines, start=1)
    ]


def extract_text_from_scan(file_name: str, file_bytes: bytes) -> str:
    """Extract text from a PNG/JPEG image or scanned PDF via pytesseract/pdf2image."""
    import shutil

    validate_file_signature(file_name, file_bytes)
    suffix = Path(file_name).suffix.casefold()
    if suffix not in {".png", ".jpg", ".jpeg", ".pdf"}:
        raise ValueError(f"Could not read '{file_name}'. Supported scan formats are PNG, JPG, JPEG, and PDF.")

    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Text reading is not set up on this computer. Paste the text or upload a Word or text file."
        ) from exc

    if not shutil.which("tesseract"):
        raise RuntimeError(
            "Text reading is not set up on this computer. Paste the text or upload a Word or text file."
        )

    try:
        if suffix in {".png", ".jpg", ".jpeg"}:
            with Image.open(io.BytesIO(file_bytes)) as img:
                return (pytesseract.image_to_string(img) or "").strip()

        try:
            from pdf2image import convert_from_bytes
        except ImportError as exc:
            raise RuntimeError(
                "Text reading is not set up on this computer. Paste the text or upload a Word or text file."
            ) from exc

        pages = convert_from_bytes(file_bytes)
        chunks = [(pytesseract.image_to_string(page) or "").strip() for page in pages]
        return "\n".join(c for c in chunks if c)
    except RuntimeError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read '{file_name}'. Please check the file and try again.") from exc
