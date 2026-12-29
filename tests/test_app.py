import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

from app import (
    Chunk,
    Flashcard,
    FALLBACK_GENERATION_MODEL,
    GENERATION_MODEL,
    GeminiQuotaError,
    GeminiUnavailableError,
    GroundedAnswer,
    StudySet,
    answer_question,
    build_study_set,
    call_with_model_fallback,
    cosine_similarity,
    embed_texts,
    extract_pdf_pages,
    retrieve_chunks,
    semantic_chunks,
    split_sentences,
    retry_with_backoff,
    validate_flashcards,
)
from google.genai.errors import APIError
from streamlit.testing.v1 import AppTest
from unittest.mock import patch


class DocumentPipelineTests(unittest.TestCase):
    def test_rate_limit_retries_after_server_retry_delay(self) -> None:
        attempts = 0
        waits: list[float] = []

        def operation() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise APIError(
                    429,
                    {
                        "error": {
                            "details": [
                                {
                                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                    "retryDelay": "28.01s",
                                }
                            ]
                        }
                    },
                )
            return "success"

        result = retry_with_backoff(operation, sleep=waits.append)
        self.assertEqual(result, "success")
        self.assertEqual(attempts, 2)
        self.assertEqual(waits, [28.01])

    def test_service_unavailable_uses_exponential_backoff(self) -> None:
        attempts = 0
        waits: list[float] = []

        def operation() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 4:
                raise APIError(503, {"error": {"status": "UNAVAILABLE"}})
            return "recovered"

        self.assertEqual(retry_with_backoff(operation, sleep=waits.append), "recovered")
        self.assertEqual(waits, [2, 4, 8])

    def test_model_fallback_runs_after_primary_503_retries(self) -> None:
        requested_models: list[str] = []
        waits: list[float] = []

        def generate(model: str) -> str:
            requested_models.append(model)
            if model == GENERATION_MODEL:
                raise APIError(503, {"error": {"status": "UNAVAILABLE"}})
            return "fallback response"

        result = call_with_model_fallback(generate, sleep=waits.append)
        self.assertEqual(result, "fallback response")
        self.assertEqual(requested_models, [GENERATION_MODEL] * 4 + [FALLBACK_GENERATION_MODEL])
        self.assertEqual(waits, [2, 4, 8])

    def test_unavailable_models_return_friendly_error_after_fallback(self) -> None:
        def generate(_model: str) -> str:
            raise APIError(503, {"error": {"status": "UNAVAILABLE"}})

        with self.assertRaisesRegex(GeminiUnavailableError, "try again in a minute"):
            call_with_model_fallback(generate, sleep=lambda _delay: None)

    def test_quota_error_does_not_fall_back_to_another_model(self) -> None:
        requested_models: list[str] = []

        def generate(model: str) -> str:
            requested_models.append(model)
            raise APIError(429, {"error": {}})

        with self.assertRaisesRegex(GeminiQuotaError, "API quota is exhausted"):
            call_with_model_fallback(generate, sleep=lambda _delay: None)
        self.assertEqual(requested_models, [GENERATION_MODEL])

    def test_study_set_worker_returns_complete_result(self) -> None:
        chunk = Chunk("A grounded passage.", 1, 1, [1.0, 0.0])
        card = Flashcard(
            question="What is grounded?",
            answer="A passage.",
            citation_page=1,
            source_quote="A grounded passage.",
        )
        with (
            patch("app.extract_pdf_pages", return_value=["A grounded passage."]),
            patch("app.process_document", return_value=[chunk]),
            patch("app.create_client", return_value=object()),
            patch("app.generate_flashcards", return_value=[card]),
        ):
            result = build_study_set(b"pdf", "notes.pdf", "secret", 2)
        self.assertEqual(result.doc_name, "notes.pdf")
        self.assertEqual(result.chunks, [chunk])
        self.assertEqual(result.cards, [card])

    def test_completed_background_job_updates_session_and_renders_cards(self) -> None:
        future: Future[StudySet] = Future()
        future.set_result(
            StudySet(
                doc_name="notes.pdf",
                pages=["A grounded passage."],
                chunks=[Chunk("A grounded passage.", 1, 1, [1.0, 0.0])],
                cards=[
                    Flashcard(
                        question="What is grounded?",
                        answer="A passage.",
                        citation_page=1,
                        source_quote="A grounded passage.",
                    )
                ],
            )
        )
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py")
        app.session_state["processing_job"] = future
        app.run(timeout=10)
        self.assertEqual(app.exception, [])
        self.assertIsNone(app.session_state["processing_job"])
        self.assertEqual(len(app.session_state["cards"]), 1)
        self.assertTrue(any("What is grounded?" in item.value for item in app.markdown))

    def test_extract_pdf_preserves_page_boundaries(self) -> None:
        import pymupdf

        document = pymupdf.open()
        first = document.new_page()
        first.insert_text((72, 72), "First page contains a useful fact.")
        second = document.new_page()
        second.insert_text((72, 72), "Second page contains another fact.")
        pages = extract_pdf_pages(document.tobytes())
        self.assertEqual(len(pages), 2)
        self.assertIn("First page", pages[0])
        self.assertIn("Second page", pages[1])

    def test_semantic_chunks_split_low_similarity_sentences(self) -> None:
        pages = [
            "Plants use sunlight to make food. Chlorophyll captures light energy. "
            "The Roman Empire expanded across Europe."
        ]
        sentences = split_sentences(pages[0])
        self.assertEqual(len(sentences), 3)
        chunks = semantic_chunks(
            pages,
            [[1.0, 0.0], [0.98, 0.02], [0.0, 1.0]],
            max_chars=500,
            similarity_threshold=0.5,
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].page_start, 1)
        self.assertIn("Plants use sunlight", chunks[0].text)
        self.assertIn("Roman Empire", chunks[1].text)

    def test_size_split_keeps_sentence_aware_overlap(self) -> None:
        pages = ["A" * 75 + ". " + "B" * 75 + ". " + "C" * 75 + "."]
        chunks = semantic_chunks(
            pages,
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
            max_chars=180,
            overlap_chars=40,
        )
        self.assertEqual(len(chunks), 2)
        self.assertIn("B" * 75, chunks[0].text)
        self.assertIn("B" * 75, chunks[1].text)
        self.assertIn("C" * 75, chunks[1].text)

    def test_embeddings_use_local_encoder_with_normalization(self) -> None:
        class FakeEncoder:
            def __init__(self) -> None:
                self.texts: list[str] = []
                self.options: dict[str, object] = {}

            def encode(self, texts: list[str], **options: object) -> list[list[float]]:
                self.texts = texts
                self.options = options
                return [[0.6, 0.8] for _ in texts]

        encoder = FakeEncoder()
        vectors = embed_texts(["first sentence", "second sentence"], model=encoder)
        self.assertEqual(len(vectors), 2)
        self.assertEqual(vectors[0], [0.6, 0.8])
        self.assertEqual(encoder.texts, ["first sentence", "second sentence"])
        self.assertTrue(encoder.options["normalize_embeddings"])
        self.assertEqual(encoder.options["batch_size"], 32)

    def test_retrieval_returns_closest_chunk_first(self) -> None:
        chunks = [
            Chunk("unrelated", 1, 1, [0.0, 1.0]),
            Chunk("relevant", 2, 2, [1.0, 0.0]),
        ]
        self.assertEqual(retrieve_chunks([1.0, 0.0], chunks, limit=1)[0].text, "relevant")
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_flashcard_requires_verbatim_quote_and_valid_page(self) -> None:
        pages = ["Plants use sunlight to make food."]
        valid = Flashcard(
            question="What do plants use to make food?",
            answer="Sunlight.",
            citation_page=1,
            source_quote="sunlight to make food",
        )
        fabricated_quote = valid.model_copy(update={"source_quote": "plants create energy"})
        invalid_page = valid.model_copy(update={"citation_page": 2})
        self.assertEqual(
            validate_flashcards([valid, fabricated_quote, invalid_page], pages),
            [valid],
        )

    def test_very_long_sentence_stays_in_a_chunk(self) -> None:
        pages = ["A" * 2500 + "."]
        chunks = semantic_chunks(pages, [[0.2, 0.8]], max_chars=1000)
        self.assertEqual(len(chunks), 1)

    def test_answer_rejects_citation_outside_retrieved_passages(self) -> None:
        class FakeModels:
            def generate_content(self, **_kwargs):
                return SimpleNamespace(
                    parsed=GroundedAnswer(
                        answer="A claim from the other page.",
                        citation_pages=[2],
                        supporting_quotes=["A quote only on page two."],
                    )
                )

        chunks = [
            Chunk("Relevant passage.", 1, 1, [1.0, 0.0]),
            Chunk("Other passage.", 2, 2, [0.0, 1.0]),
            Chunk("Another passage.", 3, 3, [0.0, 1.0]),
            Chunk("Unretrieved passage.", 4, 4, [-1.0, 0.0]),
        ]
        with patch("app.embed_texts", return_value=[[1.0, 0.0]]) as local_embed:
            result = answer_question(
                SimpleNamespace(models=FakeModels()),
                "What does this document say?",
                chunks,
                [
                    "Relevant passage.",
                    "Second page.",
                    "Third page.",
                    "A quote only on page four.",
                ],
            )
        local_embed.assert_called_once_with(["What does this document say?"])
        self.assertEqual(result.citation_pages, [])
        self.assertEqual(result.supporting_quotes, [])
        self.assertIn("couldn't verify", result.answer)


if __name__ == "__main__":
    unittest.main()
