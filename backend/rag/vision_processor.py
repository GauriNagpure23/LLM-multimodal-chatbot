import base64, hashlib
import fitz
from backend.llm.groq_client import generate_chat_response

_VISION_CACHE = {}

def _hash(b: bytes) -> str:
    return hashlib.md5(b).hexdigest() if b else ""

def analyze_image(image_bytes: bytes, query: str = None) -> str:
    if not image_bytes:
        return ""
    h = _hash(image_bytes)
    cache_key = f"{h}_{query or ''}"
    if cache_key in _VISION_CACHE:
        return _VISION_CACHE[cache_key]

    b64 = base64.b64encode(image_bytes).decode()
    prompt = (
        f"Analyze this image and answer the question: {query}\n\n"
        if query else
        "Describe this image in detail. If it contains graphs, tables, or charts explain the data. "
        "If it contains text, transcribe it. If it contains a diagram, explain it."
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        ]
    }]
    try:
        result = generate_chat_response(messages)
        if result and len(result.strip()) > 10:
            _VISION_CACHE[cache_key] = result
        return result or ""
    except Exception as e:
        print("Vision analysis error:", e)
        return ""

def analyze_pdf_images(pdf_path: str, query: str = None, max_images: int = 5) -> str:
    """Analyze images embedded in a PDF. Returns combined descriptions."""
    descriptions = []
    try:
        doc = fitz.open(pdf_path)
        count = 0
        for page_idx in range(len(doc)):
            if count >= max_images:
                break
            page = doc[page_idx]
            for img in page.get_images(full=True):
                if count >= max_images:
                    break
                try:
                    base_img = doc.extract_image(img[0])
                    img_bytes = base_img.get("image")
                    if img_bytes:
                        desc = analyze_image(img_bytes, query)
                        if desc:
                            descriptions.append(f"[Image on page {page_idx+1}]: {desc}")
                            count += 1
                except Exception:
                    pass
        doc.close()
    except Exception as e:
        print("analyze_pdf_images error:", e)
    return "\n\n".join(descriptions)