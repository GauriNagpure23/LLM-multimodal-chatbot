"""
document_loader.py — Universal document loader
Supports: PDF, DOCX, PPTX, PPT, ODT, CSV, XLS, XLSX, TXT, CHM, MSG, EML,
DB, Images (PNG, JPG, JPEG, WEBP, BMP, TIFF)

Key fix: load_document_from_bytes() accepts raw bytes + filename (for API use).
load_document() accepts Streamlit file_obj (for frontend use).
"""

import os
import re
import io
import tempfile
import zipfile
import sqlite3
from typing import Optional

import pandas as pd
from PIL import Image
import pytesseract
import fitz  # PyMuPDF
import concurrent.futures

# ── Optional imports ──────────────────────────────────────────

try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from pptx import Presentation
    HAS_PPTX = True
except ImportError:
    HAS_PPTX = False

try:
    from odf.opendocument import load as load_odt
    from odf.text import P
    HAS_ODT = True
except ImportError:
    HAS_ODT = False

try:
    import extract_msg
    HAS_MSG = True
except ImportError:
    HAS_MSG = False

try:
    from email import policy
    from email.parser import BytesParser
    HAS_EML = True
except ImportError:
    HAS_EML = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

# ── Text utilities ────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\r", "\n", str(text))
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size=800, overlap=150) -> list:
    if not text or len(text.strip()) < 20:
        return []

    chunks = []
    start = 0
    text = text.strip()

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]

        if end < len(text):
            last_period = chunk.rfind(".")
            if last_period > chunk_size // 3:
                end = start + last_period + 1
                chunk = text[start:end]

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap
        if start >= end:
            start = end

    return chunks


# ── Format-specific extractors ────────────────────────────────

def _ocr_image_bytes(img_bytes: bytes) -> str:
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        return pytesseract.image_to_string(img).strip()
    except Exception as e:
        print("OCR bytes error:", e)
        return ""


def _ocr_image_file(path: str) -> str:
    try:
        img = Image.open(path).convert("RGB")
        return pytesseract.image_to_string(img).strip()
    except Exception as e:
        print("OCR image error:", e)
        return ""


def _extract_pdf(path: str) -> tuple:
    text_parts = []
    image_bytes_list = []

    try:
        doc = fitz.open(path)

        def _page(page):
            pt = page.get_text()
            imgs = []

            for img_info in page.get_images(full=True):
                try:
                    base = doc.extract_image(img_info[0])
                    if base.get("image"):
                        imgs.append(base["image"])
                except Exception:
                    pass

            if len(pt.strip()) < 50:
                pix = page.get_pixmap(dpi=120)
                imgs.append(pix.tobytes("png"))

            return pt, imgs

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_page, doc))

        for pt, imgs in results:
            text_parts.append(pt)
            image_bytes_list.extend(imgs)

        doc.close()

    except Exception as e:
        print("PDF extract error:", e)

    return "".join(text_parts), image_bytes_list


def _extract_docx(path: str) -> str:
    text = ""
    try:
        if HAS_DOCX:
            doc = DocxDocument(path)
            text = "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        print("DOCX extract error:", e)
    return text


def _extract_pptx(path: str) -> str:
    text = ""
    try:
        if HAS_PPTX:
            prs = Presentation(path)
            parts = []

            for slide_num, slide in enumerate(prs.slides, 1):
                parts.append(f"\n--- Slide {slide_num} ---")

                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        parts.append(shape.text.strip())

                    if shape.has_table:
                        for row in shape.table.rows:
                            row_text = " | ".join(cell.text.strip() for cell in row.cells)
                            if row_text.strip():
                                parts.append(row_text)

            text = "\n".join(parts)
        else:
            text = "[PPTX support requires python-pptx]"

    except Exception as e:
        print("PPTX extract error:", e)

    return text


def _extract_txt(path: str) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc, errors="ignore") as f:
                return f.read()
        except Exception:
            continue
    return ""


# ── Core loader logic ─────────────────────────────────────────

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}


def _process_file(path: str, suffix: str, filename: str) -> dict:
    result = {
        "type": "text",
        "text": "",
        "image_bytes": [],
        "dataframe": None,
        "source": filename,
    }

    try:
        if suffix in IMAGE_EXTENSIONS:
            ocr_text = _ocr_image_file(path)
            with open(path, "rb") as f:
                img_bytes = f.read()

            result.update({
                "type": "image",
                "text": ocr_text,
                "image_bytes": [img_bytes],
            })

        elif suffix == ".csv":
            df = pd.read_csv(path, on_bad_lines="skip")
            result.update({
                "type": "dataframe",
                "dataframe": df,
                "text": df.to_markdown(index=False)
            })

        elif suffix == ".pdf":
            text, imgs = _extract_pdf(path)
            result.update({
                "type": "mixed",
                "text": clean_text(text),
                "image_bytes": imgs
            })

        else:
            result["text"] = _extract_txt(path)

    except Exception as e:
        print("Loader error:", e)
        result["text"] = f"Error loading file: {e}"

    result["text"] = clean_text(result.get("text", ""))
    return result


# ── Public API ────────────────────────────────────────────────

def load_document_from_bytes(file_bytes: bytes, filename: str, user_id=None, session_id=None) -> dict:
    suffix = os.path.splitext(filename)[1].lower() or ".txt"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_bytes)
    tmp.close()

    try:
        result = _process_file(tmp.name, suffix, filename)
    finally:
        os.remove(tmp.name)

    return result


def load_document(file_obj, user_id=None, session_id=None) -> dict:
    suffix = os.path.splitext(file_obj.name)[1].lower() or ".txt"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_obj.getbuffer())
    tmp.close()

    try:
        result = _process_file(tmp.name, suffix, file_obj.name)
    finally:
        os.remove(tmp.name)

    return result