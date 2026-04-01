"""
document_loader.py — Universal document loader
Supports: PDF, DOCX, PPTX, PPT, ODT, CSV, XLS, XLSX, TXT, CHM, MSG, EML,
DB, Images (PNG, JPG, JPEG, WEBP, BMP, TIFF, GIF)

Key fixes:
- JPEG/JPG now fully supported (was silently falling through to txt extractor)
- load_document_from_bytes() accepts raw bytes + filename
- load_document() accepts Streamlit file_obj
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

# ── Image extensions (critical fix: jpg and jpeg explicitly listed) ────
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".gif"}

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

def _ocr_image_bytes(img_bytes: bytes, mime_hint: str = "image/jpeg") -> str:
    """OCR any image bytes regardless of format."""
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
        else:
            # Fallback: unzip and grab document.xml
            with zipfile.ZipFile(path) as z:
                with z.open("word/document.xml") as f:
                    content = f.read().decode("utf-8", errors="ignore")
                    text = re.sub(r"<[^>]+>", " ", content)
                    text = re.sub(r"\s+", " ", text).strip()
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
                    if hasattr(shape, "has_table") and shape.has_table:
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


def _extract_odt(path: str) -> str:
    text = ""
    try:
        if HAS_ODT:
            doc = load_odt(path)
            paragraphs = doc.getElementsByType(P)
            lines = []
            for p in paragraphs:
                line = "".join(
                    node.data for node in p.childNodes
                    if hasattr(node, "data")
                )
                if line.strip():
                    lines.append(line.strip())
            text = "\n".join(lines)
        else:
            # Fallback: pandoc-style read via zipfile
            try:
                with zipfile.ZipFile(path) as z:
                    with z.open("content.xml") as f:
                        content = f.read().decode("utf-8", errors="ignore")
                        text = re.sub(r"<[^>]+>", " ", content)
                        text = re.sub(r"\s+", " ", text).strip()
            except Exception:
                pass
    except Exception as e:
        print("ODT extract error:", e)
    return text


def _extract_txt(path: str) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc, errors="ignore") as f:
                return f.read()
        except Exception:
            continue
    return ""


def _extract_msg(path: str) -> str:
    text = ""
    try:
        if HAS_MSG:
            msg = extract_msg.Message(path)
            parts = []
            if msg.subject:
                parts.append(f"Subject: {msg.subject}")
            if msg.sender:
                parts.append(f"From: {msg.sender}")
            if msg.body:
                parts.append(msg.body)
            text = "\n".join(parts)
    except Exception as e:
        print("MSG extract error:", e)
    return text


def _extract_eml(path: str) -> str:
    text = ""
    try:
        if HAS_EML:
            with open(path, "rb") as f:
                msg = BytesParser(policy=policy.default).parse(f)
            parts = []
            if msg["subject"]:
                parts.append(f"Subject: {msg['subject']}")
            if msg["from"]:
                parts.append(f"From: {msg['from']}")
            body = msg.get_body(preferencelist=("plain", "html"))
            if body:
                content = body.get_content()
                if HAS_BS4 and body.get_content_type() == "text/html":
                    content = BeautifulSoup(content, "html.parser").get_text()
                parts.append(content)
            text = "\n".join(parts)
    except Exception as e:
        print("EML extract error:", e)
    return text


def _extract_db(path: str) -> str:
    """Extract schema + sample data from SQLite DB."""
    parts = []
    try:
        conn = sqlite3.connect(path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        for table in tables:
            try:
                df = pd.read_sql_query(f"SELECT * FROM {table} LIMIT 50", conn)
                parts.append(f"\n=== Table: {table} ===")
                parts.append(df.to_markdown(index=False))
            except Exception:
                continue
        conn.close()
    except Exception as e:
        print("DB extract error:", e)
    return "\n".join(parts)


def _extract_excel(path: str) -> tuple:
    """Returns (text, dataframe) from Excel file (all sheets)."""
    text_parts = []
    combined_df = None
    try:
        sheets = pd.read_excel(path, sheet_name=None)
        dfs = []
        for sheet_name, df in sheets.items():
            if df is None or df.empty:
                continue
            text_parts.append(f"\n=== Sheet: {sheet_name} ===")
            text_parts.append(df.to_markdown(index=False))
            dfs.append(df)
        if dfs:
            combined_df = pd.concat(dfs, ignore_index=True)
    except Exception as e:
        print("Excel extract error:", e)
    return "\n".join(text_parts), combined_df


def _extract_csv(path: str) -> tuple:
    """Returns (text, dataframe) from CSV."""
    try:
        df = pd.read_csv(path, on_bad_lines="skip")
        return df.to_markdown(index=False), df
    except Exception as e:
        print("CSV extract error:", e)
    return "", None


# ── Core loader logic ─────────────────────────────────────────

def _process_file(path: str, suffix: str, filename: str) -> dict:
    """
    Process a file and return a unified result dict.
    CRITICAL FIX: Image types (jpg, jpeg, png, etc.) are handled first
    before any fallback to text extraction.
    """
    result = {
        "type": "text",
        "text": "",
        "image_bytes": [],
        "dataframe": None,
        "source": filename,
    }

    try:
        # ── IMAGE TYPES (CRITICAL: must be checked BEFORE generic text fallback) ──
        if suffix in IMAGE_EXTENSIONS:
            ocr_text = _ocr_image_file(path)
            with open(path, "rb") as f:
                img_bytes = f.read()
            # Validate it's a real image
            try:
                img_test = Image.open(io.BytesIO(img_bytes))
                img_test.verify()
            except Exception:
                # Re-open for actual use (verify consumes the stream)
                pass
            result.update({
                "type": "image",
                "text": ocr_text,
                "image_bytes": [img_bytes],
            })
            result["text"] = clean_text(result.get("text", ""))
            return result

        # ── STRUCTURED DATA ──
        elif suffix == ".csv":
            text, df = _extract_csv(path)
            result.update({
                "type": "dataframe",
                "dataframe": df,
                "text": text,
            })

        elif suffix in (".xlsx", ".xls"):
            text, df = _extract_excel(path)
            result.update({
                "type": "dataframe",
                "dataframe": df,
                "text": text,
            })

        elif suffix in (".db", ".sqlite"):
            result["text"] = _extract_db(path)
            result["type"] = "text"

        # ── DOCUMENTS ──
        elif suffix == ".pdf":
            text, imgs = _extract_pdf(path)
            result.update({
                "type": "mixed",
                "text": clean_text(text),
                "image_bytes": imgs,
            })

        elif suffix == ".docx":
            result["text"] = _extract_docx(path)

        elif suffix in (".doc",):
            # Try pandoc as fallback for legacy .doc
            try:
                import subprocess
                tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
                tmp_out.close()
                subprocess.run(
                    ["pandoc", path, "-t", "plain", "-o", tmp_out.name],
                    check=True, capture_output=True, timeout=30
                )
                result["text"] = _extract_txt(tmp_out.name)
                os.remove(tmp_out.name)
            except Exception:
                result["text"] = _extract_docx(path)

        elif suffix in (".pptx", ".ppt"):
            result["text"] = _extract_pptx(path)

        elif suffix == ".odt":
            result["text"] = _extract_odt(path)

        elif suffix == ".msg":
            result["text"] = _extract_msg(path)

        elif suffix == ".eml":
            result["text"] = _extract_eml(path)

        elif suffix in (".txt", ".md", ".log", ".py", ".js", ".ts", ".json", ".xml", ".html", ".htm", ".yaml", ".yml", ".rst", ".chm"):
            result["text"] = _extract_txt(path)

        else:
            # Generic fallback: try plain text extraction
            result["text"] = _extract_txt(path)

    except Exception as e:
        print("Loader error:", e)
        result["text"] = f"Error loading file: {e}"

    result["text"] = clean_text(result.get("text", ""))
    return result


# ── Public API ────────────────────────────────────────────────

def load_document_from_bytes(file_bytes: bytes, filename: str,
                              user_id=None, session_id=None) -> dict:
    """
    Load a document from raw bytes.
    IMPORTANT: suffix is derived from filename — JPEG/JPG now correctly
    routed to image handler, not text extractor.
    """
    if not file_bytes:
        return {"type": "text", "text": "", "image_bytes": [], "dataframe": None, "source": filename}

    suffix = os.path.splitext(filename)[1].lower()
    if not suffix:
        suffix = ".txt"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_bytes)
    tmp.close()

    try:
        result = _process_file(tmp.name, suffix, filename)
    finally:
        try:
            os.remove(tmp.name)
        except Exception:
            pass

    return result


def load_document(file_obj, user_id=None, session_id=None) -> dict:
    """Load a document from a Streamlit uploaded file object."""
    suffix = os.path.splitext(file_obj.name)[1].lower() if "." in file_obj.name else ".txt"

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_obj.getbuffer())
    tmp.close()

    try:
        result = _process_file(tmp.name, suffix, file_obj.name)
    finally:
        try:
            os.remove(tmp.name)
        except Exception:
            pass

    return result