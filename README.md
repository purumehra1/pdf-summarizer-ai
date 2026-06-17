# 📄 PDF Summarizer AI

A fully **offline** PDF/text summarizer and document analyzer built with Streamlit.
**No API keys. No network calls.** Everything runs locally on your machine.

## Features

- **✨ Smart summarization** - extractive summaries using a self-contained
  **TextRank** algorithm (a sentence-similarity graph ranked with PageRank-style
  power iteration), plus a fast frequency-based fallback.
- **🏷️ Keyword extraction** - top terms with a frequency bar chart and a
  size-weighted word cloud.
- **📊 Document analytics** - readability scores (Flesch Reading Ease,
  Flesch-Kincaid grade level), reading-time estimate, and a per-page breakdown.
- **📃 Full text view** - inspect and download the extracted text.
- **Three input modes** - upload a PDF, paste text, or load a built-in sample.

## How it works

There are no large language models or external services involved. Summaries are
**extractive**: the app splits the document into sentences, scores each one by how
central it is to the whole document, and returns the highest-ranked sentences in
their original order.

- **TextRank** treats every sentence as a node in a graph. Edges are weighted by
  word overlap between sentences. Power iteration (like PageRank) finds the most
  "central" sentences.
- **Frequency** is a lighter heuristic: sentences are scored by their density of
  high-frequency content words.

## Quick start

    # 1. (optional) create a virtual environment
    python -m venv .venv && source .venv/bin/activate

    # 2. install dependencies
    pip install -r requirements.txt

    # 3. run the app
    streamlit run app.py

Then open the URL Streamlit prints (usually http://localhost:8501).

## Usage

1. In the **sidebar**, choose a source: upload a PDF, paste text, or load the
   sample document.
2. Pick the summarization **algorithm** and **summary length**.
3. Explore the tabs:
   - **Summary** - the generated summary, compression stats, and a highlighted
     source view.
   - **Keywords** - top terms, chart, and word cloud.
   - **Analytics** - readability metrics and per-page stats.
   - **Full Text** - the raw extracted text, downloadable.

## Notes and limitations

- **Scanned / image-only PDFs** contain no embedded text, so nothing will be
  extracted. Use a text-based PDF or paste the text directly. (OCR is out of
  scope to keep the app dependency-light and offline.)
- Extractive summaries reuse the document's own sentences - they never invent
  new wording, which keeps them faithful but less fluent than abstractive
  methods.

## Project structure

    pdf-summarizer-ai/
    |- app.py            # Streamlit app (UI + summarization + analytics)
    |- requirements.txt  # Python dependencies
    |- README.md         # this file

## Dependencies

- [Streamlit](https://streamlit.io/) - UI
- [pypdf](https://pypdf.readthedocs.io/) - PDF text extraction
- [pandas](https://pandas.pydata.org/) - tables and charts

All processing is local. Your documents never leave your machine.
