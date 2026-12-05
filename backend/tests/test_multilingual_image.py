import uuid
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from app.core.config import settings
from app.services.embeddings.local_provider import LocalSemanticEmbeddingProvider, extract_unicode_words
from app.services.generation.answer_generator import AnswerGenerator
from app.services.ingestion.chunker import chunk_narrative, chunk_text
from app.services.ingestion.document_parser import sanitize_filename
from app.services.ingestion.image_extractor import extract_image_content
from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.vector_store import get_vector_store


def test_unicode_tokenization_preserves_devanagari_matras():
    tokens = extract_unicode_words("मराठी मजकूर हिंदी English 2025")
    assert "मराठी" in tokens
    assert "मजकूर" in tokens
    assert "हिंदी" in tokens
    assert "english" in tokens
    assert "2025" in tokens

    provider = LocalSemanticEmbeddingProvider()
    emb_tokens = provider._tokenize("मराठी मजकूर")
    assert "मराठी" in emb_tokens
    assert "मरा" in emb_tokens  # 3-char subword n-gram intact


def test_sanitize_filename_preserves_marathi_matras():
    assert sanitize_filename("मराठी_माहिती.jpg") == "मराठी_माहिती.jpg"


def test_chunker_splits_devanagari_danda_and_forwards_image_type():
    marathi_text = "हा पहिला परिच्छेद आहे। हा दुसरा परिच्छेद मराठी भाषेत आहे।"
    chunks = chunk_text(
        text=marathi_text,
        document_id="doc-mar-1",
        page_number=1,
        chunk_size=35,
        overlap=5,
        content_type="image",
    )
    assert len(chunks) >= 2
    assert all(c["content_type"] == "image" for c in chunks)
    assert "पहिला" in chunks[0]["text_content"]


def test_image_extractor_uses_ocr_instead_of_generic_placeholder(tmp_path):
    doc_id = f"test-{uuid.uuid4()}"
    img_path = tmp_path / f"{doc_id}_marathi_notice.jpg"
    Image.new("RGB", (400, 300), color="white").save(img_path, format="JPEG")

    marathi_ocr = "महाराष्ट्र शासन\nसूचना: सर्व कर्मचाऱ्यांनी सकाळी १० वाजता उपस्थित राहावे."
    preview_file = settings.PAGES_DIR / f"{doc_id}_p1.png"

    try:
        with patch(
            "app.services.ingestion.image_extractor.extract_text_with_tesseract",
            return_value=(marathi_ocr, {"ocr_available": True, "ocr_status": "success", "ocr_languages": "mar+hin+eng"}),
        ), patch(
            "app.services.ingestion.image_extractor.extract_image_understanding_with_vision",
            return_value=("", None),
        ):
            pages, meta = extract_image_content(img_path, doc_id)

        assert len(pages) == 1
        text_content = pages[0]["text_content"]
        assert "महाराष्ट्र शासन" in text_content
        assert "सर्व कर्मचाऱ्यांनी" in text_content
        assert "graphical, chart, diagram, or photo asset" not in text_content
        assert pages[0]["metadata_json"]["ocr_used"] is True
        assert meta["ocr_char_count"] == len(marathi_ocr)
        assert preview_file.is_file()
    finally:
        preview_file.unlink(missing_ok=True)


def test_marathi_image_retrieval_and_unrelated_rejection():
    doc_id = f"test-mar-{uuid.uuid4()}"
    marathi_ocr = (
        "[Extracted Image Text (mar+hin+eng)]\n"
        "विभाग: कृषी व सौर ऊर्जा कार्यालय\n"
        "अर्ज सादर करण्याची अंतिम तारीख १५ डिसेंबर २०२६ आहे."
    )
    chunks = chunk_text(
        text=marathi_ocr,
        document_id=doc_id,
        page_number=1,
        chunk_size=500,
        overlap=100,
        content_type="image",
    )

    store = get_vector_store()
    retriever = HybridRetriever()
    generator = AnswerGenerator()

    try:
        store.add_chunks(chunks)

        # Marathi query matching extracted image content
        sources = retriever.retrieve(
            query="अर्ज सादर करण्याची अंतिम तारीख कोणती आहे?",
            top_k=3,
            document_ids=[doc_id],
        )
        assert len(sources) == 1
        assert sources[0]["content_type"] == "image"
        assert "१५ डिसेंबर २०२६" in sources[0]["excerpt"]

        answer, citations, _, status = generator.generate_answer(
            "अर्ज सादर करण्याची अंतिम तारीख कोणती आहे?",
            sources,
        )
        assert status == "grounded"
        assert "१५ डिसेंबर २०२६" in answer
        assert "graphical, chart, diagram, or photo asset" not in answer

        # Completely unrelated query should trigger insufficient_evidence
        unrelated_sources = retriever.retrieve(
            query="quantum thermodynamics mars rover telemetry",
            top_k=3,
            document_ids=[doc_id],
        )
        _, _, _, unrelated_status = generator.generate_answer(
            "quantum thermodynamics mars rover telemetry",
            unrelated_sources,
        )
        assert unrelated_status == "insufficient_evidence"
    finally:
        store.delete_document_chunks(doc_id)
