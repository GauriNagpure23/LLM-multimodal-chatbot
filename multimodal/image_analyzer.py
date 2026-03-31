# backend/multimodal/image_analyzer.py
import pytesseract
from PIL import Image
import io
import PyPDF2
import fitz  # PyMuPDF for scanned PDFs

# ================= OCR FOR IMAGES =================
def ocr_image(file_path):
    try:
        img = Image.open(file_path).convert("RGB")
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        print("OCR Image error:", e)
        return ""

# ================= OCR FOR SCANNED PDFs =================
def ocr_pdf(file_path):
    try:
        doc = fitz.open(file_path)
        text_chunks = []

        for page in doc:
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img)
            if text.strip():
                text_chunks.append(text.strip())

        return "\n".join(text_chunks)
    except Exception as e:
        print("OCR PDF error:", e)
        return ""