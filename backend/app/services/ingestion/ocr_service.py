import base64
import os
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import httpx
from PIL import Image, ImageFilter, ImageOps
from app.core.config import settings

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional if dependency missing
    pytesseract = None


def resolve_tesseract_cmd() -> Optional[str]:
    """Locate the Tesseract OCR executable across configured path, PATH, and standard Windows paths."""
    if settings.TESSERACT_CMD and Path(settings.TESSERACT_CMD).is_file():
        return settings.TESSERACT_CMD

    found = shutil.which("tesseract")
    if found:
        return found

    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ):
            if Path(candidate).is_file():
                return candidate

    return None


def resolve_ocr_languages(requested_langs: str = "") -> str:
    """Resolve requested Tesseract language codes against installed tessdata packs."""
    lang_spec = (requested_langs or settings.OCR_LANGUAGES or "eng").strip()
    if not pytesseract:
        return lang_spec

    tesseract_cmd = resolve_tesseract_cmd()
    if not tesseract_cmd:
        return lang_spec

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception:
        return lang_spec

    requested = [part.strip() for part in lang_spec.split("+") if part.strip()]
    available = [lang for lang in requested if lang in installed]
    if available:
        return "+".join(available)
    if "eng" in installed:
        return "eng"
    return lang_spec


def preprocess_image_for_ocr(img: Image.Image) -> Image.Image:
    """
    Normalize orientation, upscale low-resolution text, and enhance contrast
    to improve Devanagari (Marathi/Hindi) and English OCR accuracy.
    """
    oriented = ImageOps.exif_transpose(img)
    gray = oriented.convert("L")

    width, height = gray.size
    min_dim = min(width, height)
    max_dim = max(width, height)
    if min_dim > 0 and min_dim < 1000 and max_dim < 2400:
        scale = min(2.0, 3200.0 / max_dim)
        if scale > 1.1:
            new_size = (int(width * scale), int(height * scale))
            gray = gray.resize(new_size, Image.Resampling.LANCZOS)

    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    enhanced = enhanced.filter(ImageFilter.SHARPEN)
    return enhanced


def extract_text_with_tesseract(img: Image.Image, languages: str = "") -> Tuple[str, Dict[str, Any]]:
    """
    Run Tesseract OCR on a PIL image using available Marathi, Hindi, and English packs.
    Returns (extracted_text, metadata).
    """
    if not settings.OCR_ENABLED:
        return "", {"ocr_available": False, "ocr_status": "disabled"}

    if pytesseract is None:
        return "", {"ocr_available": False, "ocr_status": "pytesseract_not_installed"}

    tesseract_cmd = resolve_tesseract_cmd()
    if not tesseract_cmd:
        return "", {"ocr_available": False, "ocr_status": "tesseract_binary_missing"}

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    resolved_lang = resolve_ocr_languages(languages)

    try:
        ocr_img = preprocess_image_for_ocr(img)
        raw_text = pytesseract.image_to_string(
            ocr_img,
            lang=resolved_lang,
            config="--oem 3 --psm 3",
        )
        cleaned = unicodedata.normalize("NFC", raw_text or "").strip()
        return cleaned, {
            "ocr_available": True,
            "ocr_status": "success" if cleaned else "no_text_detected",
            "ocr_engine": "Tesseract OCR",
            "ocr_languages": resolved_lang,
            "ocr_char_count": len(cleaned),
        }
    except Exception as exc:
        return "", {
            "ocr_available": True,
            "ocr_status": f"error: {exc}",
            "ocr_engine": "Tesseract OCR",
            "ocr_languages": resolved_lang,
            "ocr_char_count": 0,
        }


def extract_image_understanding_with_vision(
    image_path: Path,
    ocr_text: str = "",
) -> Tuple[str, Optional[str]]:
    """
    Optional Vision LLM analysis when GEMINI_API_KEY or OPENAI_API_KEY is configured.
    Transcribes multilingual text (Marathi/Hindi/English) and describes diagrams/charts/tables.
    Returns (vision_text, provider_name).
    """
    if not image_path.is_file():
        return "", None

    if not (settings.GEMINI_API_KEY or settings.OPENAI_API_KEY):
        return "", None

    image_bytes = image_path.read_bytes()
    b64_image = base64.b64encode(image_bytes).decode("ascii")

    prompt = (
        "Analyze this uploaded document image for a Retrieval-Augmented Generation knowledge base.\n"
        "1. Transcribe ALL visible text verbatim in its original script and language "
        "(including Marathi, Hindi/Devanagari, and English), preserving headings, lists, and table rows.\n"
        "2. If there are charts, diagrams, tables, stamps, or visual elements, describe their exact values and meaning.\n"
        "3. Add a concise English summary of the key facts so cross-lingual queries can also match this image.\n"
        "Do not invent text that is not visible in the image."
    )
    if ocr_text.strip():
        prompt += f"\n\nReference OCR output (verify and correct any OCR errors against the image):\n{ocr_text[:2000]}"

    if settings.GEMINI_API_KEY:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.GEMINI_MODEL}:generateContent?key={settings.GEMINI_API_KEY}"
        )
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": b64_image}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 2048},
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                res = client.post(url, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    candidates = data.get("candidates", [])
                    if candidates and candidates[0].get("content", {}).get("parts"):
                        text = "".join(
                            part.get("text", "")
                            for part in candidates[0]["content"]["parts"]
                        ).strip()
                        if text:
                            return unicodedata.normalize("NFC", text), f"gemini:{settings.GEMINI_MODEL}"
        except Exception:
            pass

    if settings.OPENAI_API_KEY:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.OPENAI_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                        },
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": 2048,
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                res = client.post(url, headers=headers, json=payload)
                if res.status_code == 200:
                    data = res.json()
                    text = data["choices"][0]["message"]["content"].strip()
                    if text:
                        return unicodedata.normalize("NFC", text), f"openai:{settings.OPENAI_MODEL}"
        except Exception:
            pass

    return "", None
