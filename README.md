# Folio - Document & Web Q&A (RAG)

Folio is a Streamlit application that answers questions from uploaded PDF, DOCX, TXT, and Markdown files using Gemini embeddings and hybrid retrieval, and can automatically search the web using Gemini's built-in Google Search grounding. Each response streams with numbered inline citations, an `"Answered from"` badge, and an expandable sources panel.

## Features

- **Document, image & link library**: Upload multiple PDF, DOCX, TXT, Markdown, or image files (`PNG`, `JPG`, `JPEG`, `WebP`), or paste public `http://` / `https://` page or image URLs under **Add a link** (or directly in chat). Supports browser-like fetching (15s timeout, 5 MB limit, max 3 redirects, content/image sniffing, raw README fetching for GitHub repos, and Gemini URL Context fallback) with full SSRF protection.
- **Multimodal image Q&A**: Automatically generates detailed searchable descriptions (including OCR) for uploaded or linked images, shows thumbnails in the sidebar, displays `Image` badges and citations, and attaches original image bytes when answering questions about indexed images.
- **Web search with Google Search grounding**: Toggle **Search the web** in the sidebar and choose between:
  - **Documents first, web as fallback** (default): Searches uploaded documents and added links first, falling back to Google Search if no passage passes the threshold or no sources are indexed.
  - **Documents + web**: Combines uploaded document/link passages with live Google Search results.
  - **Documents only**: Queries only uploaded documents and added links.
- **Resilient retries & model fallback**: Retries transient Gemini errors (`503`, `429`, `500`, timeouts) up to 4 times with exponential backoff and jitter, automatically switches to a lighter fallback model (`gemini-3.1-flash-lite`) if the primary model (`gemini-3.5-flash-lite`) keeps failing, shows `"Service is busy, retrying..."` during retries, and does not count failed requests against the session question limit.
- **Paragraph-aware chunking & hybrid retrieval**: Splits extracted text along paragraph and sentence boundaries and ranks passages using cosine similarity blended with exact keyword matching.
- **Streaming answers with unified citations**: Streams grounded responses from Gemini with numbered inline citations, an answer-source badge (`Documents`, `Links`, `Web`, or combinations), and labeled `Document` / `Link` / `Web` source cards.
- **Follow-up question handling**: Rewrites conversational follow-up questions into standalone search queries for documents, links, and web searches.
- **Visitor-ready server-side key & session safeguards**: Reads `GEMINI_API_KEY` only on the server side (no sidebar key input) and enforces per-session question, file, and link limits with friendly error messages.
- **Light and dark themes**: Switch cleanly between Light and Dark themes directly from the sidebar.
- **Markdown & JSON conversation export**: Download the full conversation transcript—including Document, Link, and Web sources—as Markdown or JSON.

## Installation

Create and activate a virtual environment, then install the required dependencies:

```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Configuration (Server-Side API Key)

Visitors do not enter an API key. Folio reads `GEMINI_API_KEY` on the server side in this order:

1. `.streamlit/secrets.toml` (`st.secrets["GEMINI_API_KEY"]`)
2. The `GEMINI_API_KEY` environment variable
3. A local `.env` file (loaded via `python-dotenv`)

### Local setup

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your key:

```toml
GEMINI_API_KEY = "your_key_here"
```

Alternatively, create a `.env` file in the project root with `GEMINI_API_KEY=your_key_here`, or set the `GEMINI_API_KEY` environment variable before starting the app.

### Streamlit Community Cloud setup

1. Deploy the repository to Streamlit Community Cloud.
2. Open **App settings → Secrets** in the Streamlit Cloud dashboard.
3. Add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```

Never commit `.env` or `.streamlit/secrets.toml` to version control.

## Optional Environment Overrides

- `FOLIO_CHAT_MODEL` (default: `gemini-3.5-flash-lite`)
- `FOLIO_FALLBACK_MODEL` (default: `gemini-3.1-flash-lite`)
- `FOLIO_FALLBACK_MODELS` (optional comma-separated list of additional fallback models)
- `FOLIO_EMBED_MODEL` (default: `gemini-embedding-001`)
- `FOLIO_MAX_QUESTIONS` (default: `30` per session)
- `FOLIO_MAX_FILES` (default: `10` per session)
- `FOLIO_MAX_LINKS` (default: `5` per session)
- `FOLIO_MAX_IMAGES` (default: `10` per session)
- `FOLIO_MAX_UPLOAD_MB` (default: `15` MB per document)
- `FOLIO_MAX_IMAGE_MB` (default: `5` MB per image)
- `FOLIO_MAX_SESSION_MB` (default: `40` MB total per session)
- `FOLIO_MAX_LINK_MB` (default: `5` MB per fetched link)
- `FOLIO_MAX_LINK_CHARS` (default: `30000` extracted characters per link)

## Run

Start the Streamlit application with:

```bash
streamlit run app.py
```

## Project structure

- `app.py` — Main Streamlit application containing the UI, document ingestion, embedding, retrieval, Google Search grounding, and streaming generation logic.
- `requirements.txt` — Python package dependencies.
- `.streamlit/secrets.toml.example` — Example Streamlit secrets template for `GEMINI_API_KEY`.
- `.gitignore` — Excludes `.env`, `.streamlit/secrets.toml`, Python cache, and virtual environments from Git.
- `README.md` — Project documentation and setup instructions.
