from __future__ import annotations

import json
import html
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

import pymupdf
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-2.5-flash"
MAX_CHUNK_CHARS = 1400
SIMILARITY_BREAK_THRESHOLD = 0.48
MAX_RATE_LIMIT_RETRIES = 2
T = TypeVar("T")


class Flashcard(BaseModel):
    question: str = Field(description="A clear question answerable from the source.")
    answer: str = Field(description="A concise answer supported by the source.")
    citation_page: int = Field(description="The one-based PDF page containing the quote.")
    source_quote: str = Field(description="An exact, short quote copied from that page.")


class FlashcardBatch(BaseModel):
    flashcards: list[Flashcard]


class GroundedAnswer(BaseModel):
    answer: str = Field(description="A concise answer supported by the supplied excerpts.")
    citation_pages: list[int] = Field(description="One-based PDF pages used in the answer.")
    supporting_quotes: list[str] = Field(description="Exact short quotes copied from the excerpts.")


@dataclass(frozen=True)
class Sentence:
    text: str
    page: int
    embedding: list[float]


@dataclass(frozen=True)
class Chunk:
    text: str
    page_start: int
    page_end: int
    embedding: list[float]


def extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    """Extract one text string per PDF page, preserving page numbering."""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        pages = [page.get_text("text").strip() for page in document]
    if not pages:
        raise ValueError("This PDF has no pages.")
    if not any(pages):
        raise ValueError("No selectable text was found. Scanned PDFs need OCR before upload.")
    return pages


def split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", normalized)
        if part.strip()
    ]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def mean_embedding(embeddings: list[list[float]]) -> list[float]:
    if not embeddings:
        return []
    return [
        sum(vector[index] for vector in embeddings) / len(embeddings)
        for index in range(len(embeddings[0]))
    ]


def retry_delay_seconds(error: APIError) -> float | None:
    details = error.details
    if not isinstance(details, dict):
        return None
    error_details = details.get("error", {}).get("details", [])
    for detail in error_details:
        if detail.get("@type", "").endswith("RetryInfo"):
            match = re.fullmatch(r"(\d+(?:\.\d+)?)s", detail.get("retryDelay", ""))
            if match:
                return float(match.group(1))
    return None


def call_with_rate_limit_retry(
    operation: Callable[[], T],
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return operation()
        except APIError as error:
            delay = retry_delay_seconds(error) if error.code == 429 else None
            if delay is None:
                if error.code == 429:
                    raise RuntimeError(
                        "Gemini API quota is exhausted. Check your API usage and plan "
                        "at https://aistudio.google.com/rate-limit."
                    ) from error
                raise
            if attempt == MAX_RATE_LIMIT_RETRIES:
                raise RuntimeError(
                    "Gemini is still rate-limited after automatic retries. "
                    "Please wait a minute and try again."
                ) from error
            if delay > 60:
                raise RuntimeError(
                    f"Gemini asked the app to wait {math.ceil(delay)} seconds. "
                    "Please try again later."
                ) from error
            sleep(delay)
    raise RuntimeError("Gemini API call ended unexpectedly.")


def embed_texts(
    client: genai.Client, texts: list[str], task_type: str
) -> list[list[float]]:
    vectors: list[list[float]] = []
    for offset in range(0, len(texts), 100):
        response = call_with_rate_limit_retry(
            lambda: client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts[offset : offset + 100],
                config=types.EmbedContentConfig(task_type=task_type),
            )
        )
        if not response.embeddings:
            raise RuntimeError("Gemini returned no embeddings for the document text.")
        vectors.extend([embedding.values for embedding in response.embeddings])
    return vectors


def semantic_chunks(
    pages: list[str],
    sentence_embeddings: list[list[float]],
    max_chars: int = MAX_CHUNK_CHARS,
    similarity_threshold: float = SIMILARITY_BREAK_THRESHOLD,
) -> list[Chunk]:
    sentences = [
        (sentence, page_number)
        for page_number, page in enumerate(pages, start=1)
        for sentence in split_sentences(page)
    ]
    if len(sentences) != len(sentence_embeddings):
        raise ValueError("Sentence and embedding counts do not match.")

    chunks: list[Chunk] = []
    current: list[Sentence] = []

    def save_current() -> None:
        if current:
            chunks.append(
                Chunk(
                    text=" ".join(item.text for item in current),
                    page_start=min(item.page for item in current),
                    page_end=max(item.page for item in current),
                    embedding=mean_embedding([item.embedding for item in current]),
                )
            )
            current.clear()

    for (text, page), embedding in zip(sentences, sentence_embeddings):
        item = Sentence(text=text, page=page, embedding=embedding)
        if current:
            current_text_length = sum(len(existing.text) + 1 for existing in current)
            similarity = cosine_similarity(current[-1].embedding, embedding)
            if (
                current_text_length + len(text) > max_chars
                or (similarity < similarity_threshold and len(current) >= 2)
            ):
                save_current()
        current.append(item)
    save_current()
    return chunks


def retrieve_chunks(
    question_embedding: list[float], chunks: list[Chunk], limit: int = 3
) -> list[Chunk]:
    return sorted(
        chunks,
        key=lambda chunk: cosine_similarity(question_embedding, chunk.embedding),
        reverse=True,
    )[:limit]


def normalize_quote(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def validate_flashcards(
    cards: list[Flashcard], pages: list[str], allowed_pages: set[int] | None = None
) -> list[Flashcard]:
    valid: list[Flashcard] = []
    for card in cards:
        page = card.citation_page
        if page < 1 or page > len(pages):
            continue
        if allowed_pages is not None and page not in allowed_pages:
            continue
        quote = normalize_quote(card.source_quote)
        if quote and quote in normalize_quote(pages[page - 1]):
            valid.append(card)
    return valid


def create_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def generate_flashcards(
    client: genai.Client, chunk: Chunk, pages: list[str], count: int
) -> list[Flashcard]:
    prompt = f"""Create up to {count} useful study flashcards from this excerpt.
Only use information explicitly present in the excerpt. Do not invent details.
For every card, cite the one-based page number and provide a short exact source_quote
copied verbatim from that page. Questions should test distinct key ideas.

EXCERPT:
{chunk.text}

PAGE TEXT:
{json.dumps({number: pages[number - 1] for number in range(chunk.page_start, chunk.page_end + 1)}, ensure_ascii=False)}
"""
    response = call_with_rate_limit_retry(
        lambda: client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=FlashcardBatch,
                temperature=0.2,
            ),
        )
    )
    result = response.parsed
    if result is None:
        if not response.text:
            raise RuntimeError("Gemini returned an empty flashcard response.")
        result = FlashcardBatch.model_validate_json(response.text)
    allowed = set(range(chunk.page_start, chunk.page_end + 1))
    return validate_flashcards(result.flashcards, pages, allowed_pages=allowed)


def answer_question(
    client: genai.Client, question: str, chunks: list[Chunk], pages: list[str]
) -> GroundedAnswer:
    query_embedding = embed_texts(client, [question], "RETRIEVAL_QUERY")[0]
    selected = retrieve_chunks(query_embedding, chunks)
    excerpts = "\n\n".join(
        f"[Pages {chunk.page_start}-{chunk.page_end}]\n{chunk.text}"
        for chunk in selected
    )
    response = call_with_rate_limit_retry(
        lambda: client.models.generate_content(
            model=GENERATION_MODEL,
            contents=f"""Answer the question using only the supplied excerpts.
If the excerpts do not contain the answer, say that the document does not provide it.
Return only page numbers and supporting quotes that are present in the excerpts.

QUESTION: {question}

EXCERPTS:
{excerpts}""",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GroundedAnswer,
                temperature=0.1,
            ),
        )
    )
    result = response.parsed
    if result is None:
        if not response.text:
            raise RuntimeError("Gemini returned an empty answer.")
        result = GroundedAnswer.model_validate_json(response.text)

    retrieved_pages = {
        page_number
        for chunk in selected
        for page_number in range(chunk.page_start, chunk.page_end + 1)
    }
    valid_quotes = [
        quote
        for quote in result.supporting_quotes
        if any(
            normalize_quote(quote) in normalize_quote(pages[page_number - 1])
            for page_number in retrieved_pages
        )
    ]
    valid_pages = sorted(
        {
            page_number
            for page_number in result.citation_pages
            if page_number in retrieved_pages
            and any(
                normalize_quote(quote) in normalize_quote(pages[page_number - 1])
                for quote in valid_quotes
            )
        }
    )
    if not valid_quotes or not valid_pages:
        return GroundedAnswer(
            answer="I couldn't verify a supporting passage in the source document.",
            citation_pages=[],
            supporting_quotes=[],
        )
    return GroundedAnswer(
        answer=result.answer,
        citation_pages=valid_pages,
        supporting_quotes=valid_quotes,
    )


def process_document(client: genai.Client, pages: list[str]) -> list[Chunk]:
    sentence_texts = [
        sentence
        for page in pages
        for sentence in split_sentences(page)
    ]
    if not sentence_texts:
        raise ValueError("No readable sentences were found in this PDF.")
    embeddings = embed_texts(client, sentence_texts, "RETRIEVAL_DOCUMENT")
    return semantic_chunks(pages, embeddings)


def render_card(card: Flashcard, index: int, total: int) -> None:
    question = html.escape(card.question)
    answer = html.escape(card.answer)
    quote = html.escape(card.source_quote)
    st.markdown(
        f'<div class="card-count">CARD {index + 1:02d} <span>/ {total:02d}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="flashcard-question">{question}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="flashcard-answer">{answer}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="citation">SOURCE · PAGE {card.citation_page}'
        f'<br><span>“{quote}”</span></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Folio — Document study studio",
        page_icon="✳",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
        :root { --ink:#24251f; --muted:#77796e; --paper:#f7f6f1; --line:#e7e5dc; --green:#bdd29a; --green-dark:#354a2b; }
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
        .stApp { background:var(--paper); }
        [data-testid="stSidebar"] { background:#efeee7; border-right:1px solid var(--line); }
        [data-testid="stSidebar"] > div { padding-top:2rem; }
        .brand { font:800 21px 'Manrope',sans-serif; letter-spacing:-1px; margin-bottom:2.4rem; }
        .brand-mark { display:inline-grid; place-items:center; width:28px; height:28px; border-radius:9px; background:#bdd29a; color:#354a2b; margin-right:8px; font-size:16px; }
        .eyebrow { font:500 10px 'DM Mono',monospace; letter-spacing:1.5px; text-transform:uppercase; color:var(--muted); }
        .hero { font:700 clamp(38px,5vw,62px)/1.02 'Manrope',sans-serif; letter-spacing:-3px; margin:10px 0 15px; max-width:700px; }
        .hero em { font-style:normal; color:#748b5e; }
        .subhead { font-size:15px; color:#71736a; max-width:590px; line-height:1.65; }
        .stat { border-top:1px solid var(--line); padding-top:13px; margin-top:10px; }
        .stat strong { font:700 25px 'Manrope',sans-serif; display:block; letter-spacing:-1px; }
        .stat span { font:10px 'DM Mono',monospace; letter-spacing:1px; color:var(--muted); text-transform:uppercase; }
        .section-title { font:700 24px 'Manrope',sans-serif; letter-spacing:-1px; margin:0 0 5px; }
        .section-copy { color:var(--muted); font-size:13px; margin-bottom:18px; }
        .flashcard-question { font:700 clamp(23px,3vw,34px)/1.3 'Manrope',sans-serif; letter-spacing:-.8px; padding:24px 0 20px; }
        .flashcard-answer { font-size:16px; line-height:1.8; padding:18px 20px; background:#f4f3ec; border-left:3px solid #a9bf89; border-radius:0 10px 10px 0; margin-bottom:20px; }
        .card-count { font:500 10px 'DM Mono',monospace; letter-spacing:1.3px; color:#79886a; }
        .card-count span { color:#9a9b91; }
        .citation { font:500 10px 'DM Mono',monospace; letter-spacing:.8px; color:#88897f; border-top:1px solid var(--line); padding-top:14px; }
        .citation span { display:block; font:italic 13px 'DM Sans',sans-serif; letter-spacing:0; color:#62645c; margin-top:7px; }
        .stButton > button[kind="primary"] { background:#34452e; border-color:#34452e; color:white; border-radius:8px; padding:.62rem 1rem; font-weight:600; }
        .stButton > button { border-radius:8px; }
        [data-testid="stFileUploader"] { border:1px dashed #c9c8bd; border-radius:12px; background:rgba(255,255,255,.32); padding:10px; }
        .hint { color:#85867c; font-size:11px; line-height:1.55; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "cards" not in st.session_state:
        st.session_state.cards = []
    if "card_index" not in st.session_state:
        st.session_state.card_index = 0
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "pages" not in st.session_state:
        st.session_state.pages = []
    if "doc_name" not in st.session_state:
        st.session_state.doc_name = ""

    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="brand-mark">✳</span>folio</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="eyebrow">YOUR WORKSPACE</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        env_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API key",
            value=env_key,
            type="password",
            placeholder="Paste your API key",
            help="Stored only in this Streamlit session. Or set GEMINI_API_KEY in .env.",
        )
        st.markdown(
            '<div class="hint">Your document is processed in memory and sent to Gemini for '
            'embeddings and grounded generation.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("ADD A DOCUMENT", type=["pdf"])
        cards_per_chunk = st.slider("Cards per topic", min_value=1, max_value=4, value=2)
        process_button = st.button(
            "✳  Build my study set",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_file or not api_key,
        )
        if not api_key:
            st.caption("Add a Gemini API key to get started.")

    main_col, side_col = st.columns([1.65, 0.75], gap="large")
    with main_col:
        st.markdown('<div class="eyebrow">YOUR DOCUMENT, MADE MEMORABLE</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero">Read less.<br><em>Remember more.</em></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="subhead">Turn dense PDFs into a focused study session. '
            'Every answer stays connected to the page it came from.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br><br>", unsafe_allow_html=True)

        if process_button and uploaded_file and api_key:
            try:
                with st.spinner("Reading your document and finding its key ideas…"):
                    pages = extract_pdf_pages(uploaded_file.getvalue())
                    client = create_client(api_key)
                    chunks = process_document(client, pages)
                    cards: list[Flashcard] = []
                    progress = st.progress(0, text="Building source-linked cards")
                    for index, chunk in enumerate(chunks):
                        cards.extend(generate_flashcards(client, chunk, pages, cards_per_chunk))
                        progress.progress(
                            (index + 1) / len(chunks),
                            text=f"Creating cards · topic {index + 1} of {len(chunks)}",
                        )
                    progress.empty()
                if not cards:
                    st.error(
                        "Gemini did not return any cards with verifiable source quotes. "
                        "Try a text-based PDF or process it again."
                    )
                else:
                    st.session_state.pages = pages
                    st.session_state.chunks = chunks
                    st.session_state.cards = cards
                    st.session_state.card_index = 0
                    st.session_state.doc_name = uploaded_file.name
                    st.success(f"Created {len(cards)} source-checked cards.")
            except Exception as error:
                st.error(f"Could not process this document: {error}")

        cards = st.session_state.cards
        if cards:
            st.markdown(
                f'<div class="eyebrow">STUDY SET · {html.escape(st.session_state.doc_name)}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="section-title">Your flashcards</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">Think it through, then reveal the answer. '
                'Each card includes a citation you can check.</div>',
                unsafe_allow_html=True,
            )
            card_index = st.session_state.card_index % len(cards)
            with st.container(border=True):
                render_card(cards[card_index], card_index, len(cards))
            nav_left, nav_mid, nav_right = st.columns([1, 1, 1])
            with nav_left:
                if st.button("← Previous", use_container_width=True):
                    st.session_state.card_index = (card_index - 1) % len(cards)
                    st.rerun()
            with nav_mid:
                st.markdown(
                    f'<div style="text-align:center;padding-top:9px;font:11px DM Mono,monospace;color:#77796e">'
                    f'{card_index + 1} / {len(cards)}</div>',
                    unsafe_allow_html=True,
                )
            with nav_right:
                if st.button("Next →", type="primary", use_container_width=True):
                    st.session_state.card_index = (card_index + 1) % len(cards)
                    st.rerun()
        else:
            st.markdown(
                '<div class="eyebrow">A BETTER WAY TO STUDY</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="section-title">Your next study session starts here.</div>'
                '<div class="section-copy">Upload a PDF in the sidebar to create a grounded, '
                'page-cited set of flashcards.</div>',
                unsafe_allow_html=True,
            )

    with side_col:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        if st.session_state.pages:
            st.markdown('<div class="eyebrow">DOCUMENT SNAPSHOT</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="stat"><strong>{len(st.session_state.pages)}</strong>'
                '<span>Pages analyzed</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="stat"><strong>{len(st.session_state.chunks)}</strong>'
                '<span>Semantic topics</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="stat"><strong>{len(st.session_state.cards)}</strong>'
                '<span>Source-checked cards</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="eyebrow">ASK YOUR DOCUMENT</div>', unsafe_allow_html=True)
            question = st.text_input(
                "Ask a question",
                placeholder="What are the main findings?",
                label_visibility="collapsed",
            )
            if st.button(
                "Find an answer →",
                use_container_width=True,
                disabled=not question.strip() or not api_key,
            ):
                try:
                    with st.spinner("Searching the most relevant passages…"):
                        grounded = answer_question(
                            create_client(api_key),
                            question,
                            st.session_state.chunks,
                            st.session_state.pages,
                        )
                    st.markdown(grounded.answer)
                    if grounded.citation_pages:
                        st.caption(
                            "Pages " + ", ".join(str(page) for page in grounded.citation_pages)
                        )
                        for quote in grounded.supporting_quotes:
                            st.markdown(f"> “{quote}”")
                except Exception as error:
                    st.error(f"Could not answer that question: {error}")
        else:
            st.markdown(
                '<div class="eyebrow">BUILT FOR CLARITY</div>'
                '<div class="stat"><strong>01</strong><span>Semantic chunking</span></div>'
                '<div class="stat"><strong>02</strong><span>Grounded answers</span></div>'
                '<div class="stat"><strong>03</strong><span>Page-level citations</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div style="margin-top:60px;border-top:1px solid #e7e5dc;padding-top:14px;'
        'font:10px DM Mono,monospace;color:#898a80">FOLIO · DOCUMENT STUDY STUDIO</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
