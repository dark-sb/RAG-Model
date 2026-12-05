from pathlib import Path
from typing import Any, Dict, List, Tuple
from PIL import Image, ImageOps
from app.core.config import settings
from app.services.ingestion.ocr_service import (
    extract_image_understanding_with_vision,
    extract_text_with_tesseract,
)


def _clean_display_name(file_path: Path, document_id: str) -> str:
    prefix = f"{document_id}_"
    name = file_path.name
    return name[len(prefix):] if name.startswith(prefix) else name


def extract_image_content(file_path: Path, document_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Process standalone uploaded images (PNG, JPG, JPEG).
    Applies EXIF orientation, saves preview PNG to PAGES_DIR, extracts multilingual OCR text
    (Marathi, Hindi, English), and optionally enriches with Vision LLM understanding.
    """
    display_name = _clean_display_name(file_path, document_id)

    with Image.open(file_path) as raw_img:
        img_format = raw_img.format or file_path.suffix.lstrip(".").upper() or "PNG"
        oriented = ImageOps.exif_transpose(raw_img)
        width, height = oriented.size

        # Convert to RGB if needed (e.g. RGBA, Palette, CMYK) for clean PNG preview
        rgb_img = oriented.convert("RGB") if oriented.mode != "RGB" else oriented.copy()

        preview_filename = f"{document_id}_p1.png"
        preview_dest = settings.PAGES_DIR / preview_filename
        rgb_img.save(preview_dest, format="PNG")

        ocr_text, ocr_meta = extract_text_with_tesseract(oriented)

    vision_text, vision_provider = extract_image_understanding_with_vision(
        preview_dest,
        ocr_text=ocr_text,
    )

    content_sections = []
    if vision_text:
        content_sections.append(f"[Visual & Textual Analysis]\n{vision_text}")
    if ocr_text:
        lang_label = ocr_meta.get("ocr_languages") or settings.OCR_LANGUAGES
        content_sections.append(f"[Extracted Image Text ({lang_label})]\n{ocr_text}")

    if content_sections:
        extracted_content = "\n\n".join(content_sections)
    else:
        ocr_status = ocr_meta.get("ocr_status", "unavailable")
        extracted_content = (
            f"Image: {display_name} ({width}x{height} {img_format}). "
            f"No readable text was extracted from this image (OCR status: {ocr_status})."
        )

    page_dict = {
        "id": f"{document_id}_p1",
        "document_id": document_id,
        "page_number": 1,
        "text_content": extracted_content,
        "image_path": preview_filename,
        "has_images": True,
        "has_tables": False,
        "is_scanned": True,
        "metadata_json": {
            "width": width,
            "height": height,
            "format": img_format,
            "content_type": "standalone_image",
            "ocr_used": bool(ocr_text),
            "ocr_status": ocr_meta.get("ocr_status"),
            "ocr_languages": ocr_meta.get("ocr_languages", ""),
            "ocr_char_count": len(ocr_text),
            "vision_used": bool(vision_text),
            "vision_provider": vision_provider or "",
        },
    }

    doc_metadata = {
        "title": Path(display_name).stem,
        "format": img_format,
        "page_count": 1,
        "width": width,
        "height": height,
        "ocr_languages": ocr_meta.get("ocr_languages", ""),
        "ocr_char_count": len(ocr_text),
        "vision_provider": vision_provider or "",
    }

    return [page_dict], doc_metadata


def extract_txt_content(file_path: Path, document_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Extract raw text from TXT or Markdown files and partition into pages.
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    from app.services.ingestion.docx_extractor import _render_text_preview

    # Split into chunks of ~2500 chars for pages
    lines = content.splitlines()
    pages_data = []
    current_page_lines = []
    curr_len = 0
    page_num = 1

    for line in lines:
        current_page_lines.append(line)
        curr_len += len(line) + 1
        if curr_len >= 2500:
            page_text = "\n".join(current_page_lines)
            img_filename = _render_text_preview(page_text, document_id, page_num)
            pages_data.append({
                "id": f"{document_id}_p{page_num}",
                "document_id": document_id,
                "page_number": page_num,
                "text_content": page_text,
                "image_path": img_filename,
                "has_images": False,
                "has_tables": False,
                "is_scanned": False,
                "metadata_json": {"lines_count": len(current_page_lines)}
            })
            page_num += 1
            current_page_lines = []
            curr_len = 0

    if current_page_lines or not pages_data:
        page_text = "\n".join(current_page_lines) if current_page_lines else "Empty document."
        img_filename = _render_text_preview(page_text, document_id, page_num)
        pages_data.append({
            "id": f"{document_id}_p{page_num}",
            "document_id": document_id,
            "page_number": page_num,
            "text_content": page_text,
            "image_path": img_filename,
            "has_images": False,
            "has_tables": False,
            "is_scanned": False,
            "metadata_json": {"lines_count": len(current_page_lines)}
        })

    doc_metadata = {
        "title": file_path.stem,
        "format": "TXT",
        "page_count": len(pages_data),
        "total_lines": len(lines)
    }

    return pages_data, doc_metadata
