from __future__ import annotations

import json
import html
import math
import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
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

LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GENERATION_MODEL = "gemini-3.1-flash-lite"
MAX_CHUNK_CHARS = 1400
CHUNK_OVERLAP_CHARS = 150
SIMILARITY_BREAK_THRESHOLD = 0.48
MAX_API_RETRIES = 3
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


@dataclass(frozen=True)
class StudySet:
    doc_name: str
    pages: list[str]
    chunks: list[Chunk]
    cards: list[Flashcard]


class GeminiUnavailableError(RuntimeError):
    pass


class GeminiQuotaError(RuntimeError):
    pass


def extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    """Extract one text string per PDF page, preserving page numbering."""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        pages = [page.get_text("text").strip() for page in document]
    if not pages:
        raise ValueError("This PDF has no pages.")
    if not any(pages):
        raise ValueError(
            "I couldn't find selectable text in this PDF. If it's a scan, run OCR on it first."
        )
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


def retry_with_backoff(
    operation: Callable[[], T],
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    for attempt in range(MAX_API_RETRIES + 1):
        try:
            return operation()
        except APIError as error:
            if error.code not in (429, 503):
                raise
            if attempt == MAX_API_RETRIES:
                raise
            delay = (
                retry_delay_seconds(error)
                if error.code == 429
                else 2 ** (attempt + 1)
            )
            if delay is None:
                raise
            if delay > 60:
                raise
            sleep(delay)
    raise RuntimeError("Gemini API retries ended unexpectedly.")


def call_with_model_fallback(
    generate: Callable[[str], T],
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    try:
        return retry_with_backoff(
            lambda: generate(GENERATION_MODEL),
            sleep=sleep,
        )
    except APIError as primary_error:
        if primary_error.code != 503:
            if primary_error.code == 429:
                raise GeminiQuotaError(
                    "Gemini API quota is exhausted. Check your usage and plan at "
                    "https://aistudio.google.com/rate-limit."
                ) from primary_error
            raise

    try:
        return retry_with_backoff(
            lambda: generate(FALLBACK_GENERATION_MODEL),
            sleep=sleep,
        )
    except APIError as fallback_error:
        if fallback_error.code == 503:
            raise GeminiUnavailableError(
                "Our AI is experiencing heavy traffic right now. "
                "Please try again in a minute."
            ) from fallback_error
        if fallback_error.code == 429:
            raise GeminiQuotaError(
                "Gemini API quota is exhausted. Check your usage and plan at "
                "https://aistudio.google.com/rate-limit."
            ) from fallback_error
        raise


def generate_structured_content(
    client: genai.Client,
    prompt: str,
    response_schema: type[BaseModel],
    temperature: float,
) -> Any:
    return call_with_model_fallback(
        lambda model: client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=temperature,
            ),
        )
    )


@st.cache_resource(show_spinner=False)
def load_embedding_model() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(LOCAL_EMBEDDING_MODEL, device="cpu")


def embed_texts(texts: list[str], model: Any | None = None) -> list[list[float]]:
    if not texts:
        return []
    encoder = model if model is not None else load_embedding_model()
    embeddings = encoder.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [[float(value) for value in vector] for vector in embeddings]


def semantic_chunks(
    pages: list[str],
    sentence_embeddings: list[list[float]],
    max_chars: int = MAX_CHUNK_CHARS,
    similarity_threshold: float = SIMILARITY_BREAK_THRESHOLD,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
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

    def overlap_suffix(next_sentence_length: int) -> list[Sentence]:
        available_chars = max_chars - next_sentence_length - 1
        suffix: list[Sentence] = []
        suffix_chars = 0
        for sentence in reversed(current):
            sentence_chars = len(sentence.text) + (1 if suffix else 0)
            if suffix_chars + sentence_chars > available_chars:
                break
            suffix.insert(0, sentence)
            suffix_chars += sentence_chars
            if suffix_chars >= overlap_chars:
                break
        return suffix

    for (text, page), embedding in zip(sentences, sentence_embeddings):
        item = Sentence(text=text, page=page, embedding=embedding)
        if current:
            current_text_length = sum(len(existing.text) + 1 for existing in current)
            similarity = cosine_similarity(current[-1].embedding, embedding)
            exceeds_size = current_text_length + len(text) > max_chars
            crosses_topic = similarity < similarity_threshold and current_text_length >= 600
            if exceeds_size or crosses_topic:
                suffix = overlap_suffix(len(text)) if exceeds_size else []
                save_current()
                current.extend(suffix)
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
    response = generate_structured_content(
        client,
        prompt,
        FlashcardBatch,
        temperature=0.2,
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
    query_embedding = embed_texts([question])[0]
    selected = retrieve_chunks(query_embedding, chunks)
    excerpts = "\n\n".join(
        f"[Pages {chunk.page_start}-{chunk.page_end}]\n{chunk.text}"
        for chunk in selected
    )
    response = generate_structured_content(
        client,
        f"""Answer the question using only the supplied excerpts.
If the excerpts do not contain the answer, say that the document does not provide it.
Return only page numbers and supporting quotes that are present in the excerpts.

QUESTION: {question}

EXCERPTS:
{excerpts}""",
        GroundedAnswer,
        temperature=0.1,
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


def process_document(pages: list[str]) -> list[Chunk]:
    sentence_texts = [
        sentence
        for page in pages
        for sentence in split_sentences(page)
    ]
    if not sentence_texts:
        raise ValueError("No readable sentences were found in this PDF.")
    embeddings = embed_texts(sentence_texts)
    return semantic_chunks(pages, embeddings)


def render_card(card: Flashcard, index: int, total: int) -> None:
    question = html.escape(card.question)
    answer = html.escape(card.answer)
    quote = html.escape(card.source_quote)
    st.markdown(
        f'<div class="card-count">Card {index + 1} of {total}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="flashcard-question">{question}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="flashcard-answer">{answer}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="citation">From page {card.citation_page}'
        f'<br><span>“{quote}”</span></div>',
        unsafe_allow_html=True,
    )

MAX_CARD_REQUESTS = 15
BATCH_CHARS = 8000


def batch_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Merge neighbouring chunks so large PDFs need far fewer API calls."""
    total = sum(len(chunk.text) for chunk in chunks)
    target = max(BATCH_CHARS, math.ceil(total / MAX_CARD_REQUESTS))
    batches: list[Chunk] = []
    group: list[Chunk] = []
    size = 0

    for index, chunk in enumerate(chunks):
        group.append(chunk)
        size += len(chunk.text)
        if size >= target or index == len(chunks) - 1:
            batches.append(
                Chunk(
                    text=" ".join(item.text for item in group),
                    page_start=group[0].page_start,
                    page_end=group[-1].page_end,
                    embedding=[],  # not used for card generation
                )
            )
            group, size = [], 0
    return batches


def build_study_set(
    pdf_bytes: bytes,
    doc_name: str,
    api_key: str,
    cards_per_chunk: int,
) -> StudySet:
    pages = extract_pdf_pages(pdf_bytes)
    chunks = process_document(pages)
    client = create_client(api_key)
    cards: list[Flashcard] = []
    last_error: Exception | None = None

    for number, batch in enumerate(batch_chunks(chunks)):
        if number:
            time.sleep(5)  # stay under per-minute limits
        try:
            cards.extend(
                generate_flashcards(client, batch, pages, cards_per_chunk * 3)
            )
        except GeminiQuotaError as error:
            last_error = error
            break  # keep what we already have
        except Exception as error:
            last_error = error  # skip this batch, try the next

    if not cards:
        if last_error:
            raise last_error
        raise ValueError("I couldn't make any cards with quotes I could verify.")
    return StudySet(doc_name=doc_name, pages=pages, chunks=chunks, cards=cards)


@st.cache_resource(show_spinner=False)
def get_job_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="folio-study")


@st.fragment(run_every="2s")
def render_processing_job_status() -> None:
    future: Future[StudySet] | None = st.session_state.get("processing_job")
    if future is None:
        return
    if not future.done():
        st.info("I'm reading your PDF and putting your cards together. Keep this tab open.")
        return

    try:
        study_set = future.result()
    except GeminiUnavailableError as error:
        st.session_state.job_error = (
            f"{error} Your uploaded PDF remains selected in this session; "
            "it has not been saved to disk."
        )
    except GeminiQuotaError as error:
        st.session_state.job_error = str(error)
    except Exception as error:
        st.session_state.job_error = f"Could not process this document: {error}"
    else:
        st.session_state.pages = study_set.pages
        st.session_state.chunks = study_set.chunks
        st.session_state.cards = study_set.cards
        st.session_state.card_index = 0
        st.session_state.doc_name = study_set.doc_name
        st.session_state.job_notice = (
            f"Your {len(study_set.cards)} flashcards are ready. Happy studying!"
        )
    finally:
        st.session_state.processing_job = None
    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Folio — your study space",
        page_icon="✳",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
        [data-testid="stSidebar"] { border-right:1px solid rgba(127,127,127,.25); }
        [data-testid="stSidebar"] > div { padding-top:2rem; }
        .brand { font:800 21px 'Manrope',sans-serif; letter-spacing:-1px; margin-bottom:2.4rem; }
        .brand-mark { display:inline-grid; place-items:center; width:28px; height:28px; border-radius:9px; background:#bdd29a; color:#354a2b; margin-right:8px; font-size:16px; }
        .eyebrow { font:600 12px 'DM Sans',sans-serif; letter-spacing:.2px; opacity:.72; }
        .hero { font:700 clamp(38px,5vw,62px)/1.02 'Manrope',sans-serif; letter-spacing:-3px; margin:10px 0 15px; max-width:700px; }
        .hero em { font-style:normal; text-decoration:underline; text-decoration-color:#9bb77c; text-decoration-thickness:3px; text-underline-offset:5px; }
        .subhead { font-size:15px; opacity:.76; max-width:590px; line-height:1.65; }
        .stat { border-top:1px solid rgba(127,127,127,.25); padding-top:13px; margin-top:10px; }
        .stat strong { font:700 25px 'Manrope',sans-serif; display:block; letter-spacing:-1px; }
        .stat span { font:12px 'DM Sans',sans-serif; letter-spacing:0; opacity:.72; }
        .section-title { font:700 24px 'Manrope',sans-serif; letter-spacing:-1px; margin:0 0 5px; }
        .section-copy { opacity:.72; font-size:13px; margin-bottom:18px; }
        .flashcard-question { font:700 clamp(23px,3vw,34px)/1.3 'Manrope',sans-serif; letter-spacing:-.8px; padding:24px 0 20px; }
        .flashcard-answer { font-size:16px; line-height:1.8; padding:18px 20px; background:rgba(127,127,127,.08); border-left:3px solid #a9bf89; border-radius:0 10px 10px 0; margin-bottom:20px; }
        .card-count { font:500 12px 'DM Sans',sans-serif; letter-spacing:.2px; opacity:.78; }
        .card-count span { opacity:.68; }
        .citation { font:500 12px 'DM Sans',sans-serif; letter-spacing:0; border-top:1px solid rgba(127,127,127,.25); padding-top:14px; opacity:.78; }
        .citation span { display:block; font:italic 13px 'DM Sans',sans-serif; letter-spacing:0; margin-top:7px; }
        .stButton > button[kind="primary"] { border-radius:8px; padding:.62rem 1rem; font-weight:600; }
        .stButton > button { border-radius:8px; }
        [data-testid="stFileUploader"] { border:1px dashed rgba(127,127,127,.45); border-radius:12px; background:transparent; padding:10px; }
        .hint { font-size:11px; line-height:1.55; opacity:.7; }
        .card-position { text-align:center; padding-top:9px; font:11px 'DM Sans',sans-serif; opacity:.7; }
        .footer { margin-top:60px; border-top:1px solid rgba(127,127,127,.25); padding-top:14px; font:12px 'DM Sans',sans-serif; opacity:.7; }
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
    if "processing_job" not in st.session_state:
        st.session_state.processing_job = None
    if "job_error" not in st.session_state:
        st.session_state.job_error = ""
    if "job_notice" not in st.session_state:
        st.session_state.job_notice = ""

    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="brand-mark">✳</span>folio</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="eyebrow">Let’s get started</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        env_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API key",
            value=env_key,
            type="password",
            placeholder="Paste your API key",
            help="Paste your key from Google AI Studio. You can also save it in your local .env file.",
        )
        st.markdown(
            '<div class="hint">Your PDF is read on this device. Its text is sent to Gemini '
            'to make flashcards and answer your questions.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Choose a PDF to study", type=["pdf"])
        cards_per_chunk = st.slider("Flashcards per topic", min_value=1, max_value=4, value=2)
        process_button = st.button(
            "Make my flashcards",
            type="primary",
            use_container_width=True,
            disabled=(
                not uploaded_file
                or not api_key
                or st.session_state.processing_job is not None
            ),
        )
        if not api_key:
            st.caption("Add your Gemini API key above and we’ll get started.")

    main_col, side_col = st.columns([1.65, 0.75], gap="large")
    with main_col:
        st.markdown('<div class="eyebrow">A calmer way to study</div>', unsafe_allow_html=True)
        st.markdown('<div class="hero">Make sense of<br><em>what you’re reading.</em></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="subhead">Bring a PDF. We’ll find the key ideas, make flashcards, '
            'and show you which page each answer came from.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br><br>", unsafe_allow_html=True)

        if process_button and uploaded_file and api_key:
            st.session_state.job_error = ""
            st.session_state.job_notice = ""
            try:
                st.session_state.processing_job = get_job_executor().submit(
                    build_study_set,
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                    api_key,
                    cards_per_chunk,
                )
            except Exception as error:
                st.session_state.job_error = f"I couldn’t start your study set: {error}"

        if st.session_state.processing_job is not None:
            render_processing_job_status()
        if st.session_state.job_error:
            st.warning(st.session_state.job_error)
            st.session_state.job_error = ""
        if st.session_state.job_notice:
            st.success(st.session_state.job_notice)
            st.session_state.job_notice = ""

        cards = st.session_state.cards
        if cards:
            st.markdown(
                f'<div class="eyebrow">Your cards · {html.escape(st.session_state.doc_name)}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="section-title">Your flashcards</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">Take a guess, then check the answer and the page it came from.</div>',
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
                    '<div class="card-position">'
                    f'{card_index + 1} / {len(cards)}</div>',
                    unsafe_allow_html=True,
                )
            with nav_right:
                if st.button("Next →", type="primary", use_container_width=True):
                    st.session_state.card_index = (card_index + 1) % len(cards)
                    st.rerun()
        else:
            st.markdown(
                '<div class="eyebrow">Ready when you are</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="section-title">What are you studying today?</div>'
                '<div class="section-copy">Choose a PDF on the left and I’ll turn it into flashcards, '
                'with the source pages close at hand.</div>',
                unsafe_allow_html=True,
            )

    with side_col:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        if st.session_state.pages:
            st.markdown('<div class="eyebrow">A quick look</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="stat"><strong>{len(st.session_state.pages)}</strong>'
                '<span>Pages in your PDF</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="stat"><strong>{len(st.session_state.chunks)}</strong>'
                '<span>Topics found</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="stat"><strong>{len(st.session_state.cards)}</strong>'
                '<span>Cards with page quotes</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="eyebrow">Ask your PDF</div>', unsafe_allow_html=True)
            question = st.text_input(
                "Ask a question",
                placeholder="What would you like to know?",
                label_visibility="collapsed",
            )
            if st.button(
                "Ask Folio",
                use_container_width=True,
                disabled=not question.strip() or not api_key,
            ):
                try:
                    with st.spinner("Looking through your PDF…"):
                        grounded = answer_question(
                            create_client(api_key),
                            question,
                            st.session_state.chunks,
                            st.session_state.pages,
                        )
                    st.markdown(grounded.answer)
                    if grounded.citation_pages:
                        st.caption(
                            "From pages " + ", ".join(str(page) for page in grounded.citation_pages)
                        )
                        for quote in grounded.supporting_quotes:
                            st.markdown(f"> “{quote}”")
                except (GeminiUnavailableError, GeminiQuotaError) as error:
                    st.warning(str(error))
                except Exception as error:
                    st.error(f"I couldn’t look that up just now: {error}")
        else:
            st.markdown(
                '<div class="eyebrow">Made to help you focus</div>'
                '<div class="stat"><strong>01</strong><span>Key ideas, made clear</span></div>'
                '<div class="stat"><strong>02</strong><span>Answers from your PDF</span></div>'
                '<div class="stat"><strong>03</strong><span>Pages you can check</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="footer">Made for curious minds · Folio</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
