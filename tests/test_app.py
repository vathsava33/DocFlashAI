import unittest
from types import SimpleNamespace

from app import (
    Chunk,
    Flashcard,
    GroundedAnswer,
    answer_question,
    call_with_rate_limit_retry,
    cosine_similarity,
    extract_pdf_pages,
    retrieve_chunks,
    semantic_chunks,
    split_sentences,
    validate_flashcards,
)
from google.genai.errors import APIError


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

        result = call_with_rate_limit_retry(operation, sleep=waits.append)
        self.assertEqual(result, "success")
        self.assertEqual(attempts, 2)
        self.assertEqual(waits, [28.01])

    def test_rate_limit_without_retry_hint_shows_quota_guidance(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "API usage and plan"):
            call_with_rate_limit_retry(
                lambda: (_ for _ in ()).throw(APIError(429, {"error": {}})),
                sleep=lambda _delay: None,
            )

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
            def embed_content(self, **_kwargs):
                return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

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
        self.assertEqual(result.citation_pages, [])
        self.assertEqual(result.supporting_quotes, [])
        self.assertIn("couldn't verify", result.answer)


if __name__ == "__main__":
    unittest.main()
