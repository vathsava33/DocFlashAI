# Folio — Document Study Studio

Folio turns text-based PDFs into flashcards and source-grounded answers. A local
Sentence Transformers model embeds the document and finds relevant passages;
Gemini's schema-constrained structured output creates cards and answers. Citation
quotes are checked against the extracted PDF text before they are shown.

## Features

- Extracts page-aware text from PDFs with PyMuPDF.
- Uses the local `all-MiniLM-L6-v2` model for document and question embeddings,
  avoiding Gemini embedding API requests and their quotas.
- Groups semantically related sentences into roughly 1,400-character chunks,
  retaining about 150 characters of sentence-level overlap at size boundaries.
- Generates schema-validated flashcards with exact, page-level source quotes.
- Retries transient Gemini 503 and retryable 429 errors with exponential
  backoff; switches to a secondary Flash-Lite model if the primary stays
  unavailable.
- Builds study sets in an in-process background queue and updates the page when
  processing completes.
- Reviews cards in a session-state carousel.
- Answers document questions using embedding-based retrieval-augmented generation.
- Rejects citations that cannot be verified against the uploaded document.

## Run locally

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment, then install dependencies:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add a Gemini API key, or paste the key into
   the app's sidebar.
4. Start Streamlit:

   ```powershell
   streamlit run app.py
   ```

The first run downloads the embedding model; afterward embeddings run locally.
Extracted document text is still sent to Gemini to generate flashcards and answer
questions, so a Gemini API key is required. PDF files and generated study sets
are kept in Streamlit session state and are not written to disk by the app.
Background jobs are held in memory and will not survive an app process restart.
Scanned/image-only PDFs need OCR before upload.

## Tests

```powershell
pytest -q
```
