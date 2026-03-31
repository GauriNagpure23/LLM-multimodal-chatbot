"""
document_loader.py  —  Fast, async-ready universal document loader
Supports: PDF, DOCX, PPTX, PPT, ODT, CSV, XLS, XLSX, TXT, CHM, MSG, EML, DB, Images
"""

import os, re, tempfile, zipfile, sqlite3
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
    chunks, start = [], 0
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
        from io import BytesIO
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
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
    """Returns (text, list_of_image_bytes) — fast parallel page extraction."""
    text_parts, image_bytes_list = [], []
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
            # Render page as image if text is sparse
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
    """Extract text from PPTX/PPT files."""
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
                    # Also extract table text
                    if shape.has_table:
                        for row in shape.table.rows:
                            row_text = " | ".join(
                                cell.text.strip() for cell in row.cells
                            )
                            if row_text.strip():
                                parts.append(row_text)
            text = "\n".join(parts)
        else:
            text = "[PPTX support requires python-pptx. Run: pip install python-pptx]"
    except Exception as e:
        print("PPTX extract error:", e)
    return text


def _extract_ppt_legacy(path: str) -> str:
    """Best-effort PPT (legacy binary) extraction via libreoffice or fallback."""
    text = ""
    try:
        # Try converting to pptx first using libreoffice if available
        import subprocess
        tmp_dir = tempfile.mkdtemp()
        result = subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "pptx",
             "--outdir", tmp_dir, path],
            capture_output=True, timeout=30
        )
        if result.returncode == 0:
            # Find converted file
            for f in os.listdir(tmp_dir):
                if f.endswith(".pptx"):
                    converted = os.path.join(tmp_dir, f)
                    text = _extract_pptx(converted)
                    os.remove(converted)
                    break
    except Exception:
        pass

    if not text:
        # Fallback: read raw text from .ppt binary (rough)
        try:
            with open(path, "rb") as f:
                raw = f.read()
            # Extract printable ASCII strings >= 4 chars
            strings = re.findall(rb"[\x20-\x7E]{4,}", raw)
            text = "\n".join(s.decode("ascii", errors="ignore") for s in strings[:500])
        except Exception as e:
            print("PPT legacy extract error:", e)
    return text


def _extract_odt(path: str) -> str:
    text = ""
    if not HAS_ODT:
        # Fallback: pandoc
        try:
            import subprocess
            result = subprocess.run(
                ["pandoc", path, "-t", "plain"],
                capture_output=True, text=True, timeout=15
            )
            if result.returncode == 0:
                return result.stdout
        except Exception:
            pass
        return text
    try:
        doc = load_odt(path)
        paragraphs = doc.getElementsByType(P)
        parts = []
        for p in paragraphs:
            if p.firstChild and hasattr(p.firstChild, "data"):
                parts.append(p.firstChild.data)
        text = "\n".join(parts)
    except Exception as e:
        print("ODT extract error:", e)
    return text


def _extract_txt(path: str) -> str:
    """Read plain text files with encoding detection."""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc, errors="ignore") as f:
                return f.read()
        except Exception:
            continue
    return ""


def _extract_msg(path: str) -> str:
    if not HAS_MSG:
        return ""
    try:
        msg = extract_msg.Message(path)
        parts = []
        if msg.subject:
            parts.append(f"Subject: {msg.subject}")
        if msg.sender:
            parts.append(f"From: {msg.sender}")
        if msg.to:
            parts.append(f"To: {msg.to}")
        if msg.body:
            parts.append(msg.body)
        return "\n".join(parts)
    except Exception as e:
        print("MSG extract error:", e)
        return ""


def _extract_eml(path: str) -> str:
    try:
        with open(path, "rb") as f:
            msg = BytesParser(policy=policy.default).parse(f)
        parts = [
            f"Subject: {msg.get('subject', '')}",
            f"From: {msg.get('from', '')}",
            f"To: {msg.get('to', '')}",
        ]
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                ct = part.get_content_type()
                if ct == "text/plain":
                    body += part.get_content()
                elif ct == "text/html" and HAS_BS4:
                    soup = BeautifulSoup(part.get_content(), "html.parser")
                    body += soup.get_text()
        else:
            body = msg.get_content()
        parts.append(body)
        return "\n".join(parts)
    except Exception as e:
        print("EML extract error:", e)
        return ""


def _extract_sqlite(path: str) -> str:
    try:
        conn = sqlite3.connect(path)
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        parts = []
        for (t,) in tables:
            df = pd.read_sql_query(f"SELECT * FROM {t} LIMIT 200", conn)
            parts.append(f"\nTABLE: {t}\n{df.to_markdown(index=False)}")
        conn.close()
        return "\n".join(parts)
    except Exception as e:
        print("SQLite extract error:", e)
        return ""


def _extract_chm(path: str) -> str:
    """
    CHM extraction — tries ZIP approach first (works for many CHMs),
    then raw string extraction as fallback.
    """
    text = ""
    try:
        with zipfile.ZipFile(path, "r") as z:
            for name in z.namelist():
                if name.lower().endswith((".html", ".htm", ".txt")):
                    raw = z.read(name).decode("utf-8", errors="ignore")
                    if HAS_BS4:
                        soup = BeautifulSoup(raw, "html.parser")
                        text += soup.get_text() + "\n"
                    else:
                        text += re.sub(r"<[^>]+>", " ", raw) + "\n"
        if text.strip():
            return text
    except Exception:
        pass

    # Fallback: extract readable strings from binary CHM
    try:
        with open(path, "rb") as f:
            raw = f.read()
        strings = re.findall(rb"[\x20-\x7E]{6,}", raw)
        text = "\n".join(s.decode("ascii", errors="ignore") for s in strings[:1000])
    except Exception as e:
        print("CHM extract error:", e)
    return text

# ── Main DocumentLoader ───────────────────────────────────────

class DocumentLoader:
    """
    Fast universal document loader.
    Supported: pdf, docx, pptx, ppt, odt, csv, xls, xlsx, txt,
               chm, msg, eml, db/sqlite, png/jpg/jpeg/webp/bmp/tiff
    """

    def load_file(self, file_obj, user_id=None, session_id=None) -> dict:
        suffix = os.path.splitext(file_obj.name)[1].lower()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(file_obj.getbuffer())
        tmp.close()
        path = tmp.name

        result = {
            "type": "text",
            "text": "",
            "image_bytes": [],
            "dataframe": None,
            "source": file_obj.name,
        }

        try:
            # ── Structured data ──────────────────────────────
            if suffix == ".csv":
                df = pd.read_csv(path, on_bad_lines="skip")
                result.update({
                    "type": "dataframe",
                    "dataframe": df,
                    "text": df.to_markdown(index=False),
                })

            elif suffix in (".xls", ".xlsx"):
                sheets = pd.read_excel(path, sheet_name=None)
                all_dfs, texts = {}, []
                for sn, df in sheets.items():
                    if df is not None and not df.empty:
                        all_dfs[sn] = df
                        texts.append(f"## Sheet: {sn}\n{df.to_markdown(index=False)}")
                primary_df = list(all_dfs.values())[0] if all_dfs else None
                result.update({
                    "type": "dataframe",
                    "dataframe": primary_df,
                    "text": "\n\n".join(texts),
                    "extra_sheets": all_dfs,
                })

            elif suffix in (".db", ".sqlite"):
                result["text"] = _extract_sqlite(path)
                result["type"] = "database"

            # ── PDF ─────────────────────────────────────────
            elif suffix == ".pdf":
                text, img_bytes = _extract_pdf(path)
                if len(text.strip()) < 100 and img_bytes:
                    # Parallel OCR on first 5 pages
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                        ocr_results = list(ex.map(_ocr_image_bytes, img_bytes[:5]))
                    text += "\n".join(ocr_results)
                result.update({
                    "type": "mixed",
                    "text": clean_text(text),
                    "image_bytes": img_bytes,
                })

            # ── Office docs ──────────────────────────────────
            elif suffix == ".docx":
                result["text"] = _extract_docx(path)

            elif suffix == ".pptx":
                result["text"] = _extract_pptx(path)
                result["type"] = "presentation"

            elif suffix == ".ppt":
                result["text"] = _extract_ppt_legacy(path)
                result["type"] = "presentation"

            elif suffix == ".odt":
                result["text"] = _extract_odt(path)

            # ── Plain text / TXT ─────────────────────────────
            elif suffix in (".txt", ".md", ".log", ".rst", ".text"):
                result["text"] = _extract_txt(path)

            # ── Help files ───────────────────────────────────
            elif suffix == ".chm":
                result["text"] = _extract_chm(path)

            # ── Email ────────────────────────────────────────
            elif suffix == ".msg":
                result["text"] = _extract_msg(path)
                result["type"] = "email"

            elif suffix == ".eml":
                result["text"] = _extract_eml(path)
                result["type"] = "email"

            # ── Images ──────────────────────────────────────
            elif suffix in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
                ocr_text = _ocr_image_file(path)
                with open(path, "rb") as f:
                    img_bytes = f.read()
                result.update({
                    "type": "image",
                    "text": ocr_text,
                    "image_bytes": [img_bytes],
                })

            # ── Fallback: try as plain text ──────────────────
            else:
                result["text"] = _extract_txt(path)

        except Exception as e:
            print(f"DocumentLoader error ({suffix}):", e)
            result["text"] = f"Error loading file: {e}"
        finally:
            try:
                os.remove(path)
            except Exception:
                pass

        result["text"] = clean_text(result["text"])
        return result


_loader = DocumentLoader()


def load_document(file_obj, user_id=None, session_id=None) -> dict:
    """Synchronous document load with all format support."""
    return _loader.load_file(file_obj, user_id=user_id, session_id=session_id)