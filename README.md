# Folio — Document Study Studio

Folio turns text-based PDFs into flashcards and source-grounded answers. It uses
Gemini embeddings to split a document into semantically coherent chunks and find
the most relevant passages. Gemini's schema-constrained structured output creates
the cards and answers; citation quotes are checked against the extracted PDF text
before they are shown.

## Features

- Extracts page-aware text from PDFs with PyMuPDF.
- Groups semantically related sentences using Gemini embeddings.
- Generates schema-validated flashcards with exact, page-level source quotes.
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

The app sends extracted text to the Gemini API for embeddings and generation.
PDF files and generated study sets are kept in Streamlit session state and are
not written to disk by the app. Scanned/image-only PDFs need OCR before upload.

## Tests

```powershell
pytest -q
```
