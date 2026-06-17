"""
PDF Summarizer AI - an offline, no-API-key document summarizer and analyzer.

Everything runs locally:
  - Text extraction via pypdf
  - Extractive summarization via a self-contained TextRank implementation
    (sentence similarity graph + power-iteration PageRank), with a fast
    frequency-based fallback.
  - Keyword extraction, readability metrics, and document analytics.

No external services, no API keys, no network calls.
"""

import io
import math
import re
from collections import Counter

import pandas as pd
import streamlit as st

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - import guard for nicer error
    PdfReader = None


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

STOPWORDS = set(
    """
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can't cannot could couldn't did didn't do does
doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how how's
i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my
myself no nor not of off on once only or other ought our ours ourselves out over own same
shan't she she'd she'll she's should shouldn't so some such than that that's the their
theirs them themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was wasn't we we'd we'll we're we've were weren't
what what's when when's where where's which while who who's whom why why's with won't would
wouldn't you you'd you'll you're you've your yours yourself yourselves also may many one
two three using used use within upon whose toward towards however thus therefore among
""".split()
)

SAMPLE_TEXT = """Artificial intelligence has rapidly transformed the way organizations process and
understand information. Machine learning models, in particular, have enabled computers to
recognize patterns in data that were previously invisible to human analysts. These advances
build on decades of research in statistics, optimization, and computer science.

Natural language processing is one of the most visible applications of modern artificial
intelligence. It allows software to read, summarize, and even generate human language with
remarkable fluency. Summarization, the task of condensing a long document into a shorter
form, is especially valuable for professionals who must review large volumes of text.

There are two broad families of summarization techniques. Extractive methods select the most
important sentences directly from the source document, preserving the original wording.
Abstractive methods, by contrast, generate new sentences that paraphrase the source, which
can produce more fluent summaries but also risk introducing factual errors.

Extractive summarization is attractive because it is fast, transparent, and requires no large
language model or external service. Algorithms such as TextRank treat each sentence as a node
in a graph, where edges represent similarity between sentences. Running a ranking algorithm
over this graph reveals which sentences are most central to the document.

Despite these advances, evaluating summary quality remains difficult. A good summary should be
concise, faithful to the source, and cover the most important ideas. Researchers continue to
develop better metrics and benchmarks, but human judgment remains the gold standard for
assessing whether a summary truly captures the meaning of a document."""


# --------------------------------------------------------------------------- #
# Text utilities
# --------------------------------------------------------------------------- #

def split_sentences(text):
    """Lightweight sentence splitter that avoids common abbreviation pitfalls."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    protected = text
    for abbr in ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Inc.", "Ltd.", "e.g.", "i.e.",
                 "vs.", "etc.", "U.S.", "U.K."]:
        protected = protected.replace(abbr, abbr.replace(".", "@@"))
    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences = [p.replace("@@", ".").strip() for p in parts if p.strip()]
    return sentences


def tokenize(text):
    return re.findall(r"[a-zA-Z']+", text.lower())


def content_words(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


# --------------------------------------------------------------------------- #
# Summarization
# --------------------------------------------------------------------------- #

def _sentence_similarity(words_a, words_b):
    """Cosine-like overlap normalized by sentence lengths (TextRank style)."""
    if not words_a or not words_b:
        return 0.0
    set_a, set_b = set(words_a), set(words_b)
    overlap = len(set_a & set_b)
    if overlap == 0:
        return 0.0
    norm = math.log(len(words_a) + 1) + math.log(len(words_b) + 1)
    if norm == 0:
        return 0.0
    return overlap / norm


def textrank_scores(sentences, damping=0.85, iterations=60):
    """Compute TextRank centrality scores via power iteration."""
    n = len(sentences)
    if n == 0:
        return []
    word_lists = [content_words(tokenize(s)) for s in sentences]

    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            sim = _sentence_similarity(word_lists[i], word_lists[j])
            matrix[i][j] = sim
            matrix[j][i] = sim

    out_sum = [sum(matrix[i]) for i in range(n)]
    scores = [1.0 / n] * n
    for _ in range(iterations):
        new_scores = [(1 - damping) / n] * n
        for i in range(n):
            if out_sum[i] == 0:
                for j in range(n):
                    new_scores[j] += damping * scores[i] / n
                continue
            for j in range(n):
                if matrix[i][j] > 0:
                    new_scores[j] += damping * scores[i] * matrix[i][j] / out_sum[i]
        scores = new_scores
    return scores


def frequency_scores(sentences):
    """Fast fallback: score sentences by normalized content-word frequency."""
    freq = Counter()
    for s in sentences:
        freq.update(content_words(tokenize(s)))
    if not freq:
        return [0.0] * len(sentences)
    max_f = max(freq.values())
    scores = []
    for s in sentences:
        words = content_words(tokenize(s))
        if not words:
            scores.append(0.0)
            continue
        scores.append(sum(freq[w] / max_f for w in words) / len(words))
    return scores


def summarize(text, num_sentences=5, method="TextRank"):
    """Return (summary_text, selected_indices, sentences, scores)."""
    sentences = split_sentences(text)
    if len(sentences) <= num_sentences:
        return text.strip(), list(range(len(sentences))), sentences, [1.0] * len(sentences)

    if method == "TextRank":
        scores = textrank_scores(sentences)
    else:
        scores = frequency_scores(sentences)

    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    chosen = sorted(ranked[:num_sentences])
    summary = " ".join(sentences[i] for i in chosen)
    return summary, chosen, sentences, scores


# --------------------------------------------------------------------------- #
# Analytics
# --------------------------------------------------------------------------- #

def extract_keywords(text, top_n=15):
    words = content_words(tokenize(text))
    counts = Counter(words)
    return counts.most_common(top_n)


def count_syllables(word):
    word = word.lower()
    vowels = "aeiouy"
    count, prev_vowel = 0, False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def readability_metrics(text):
    sentences = split_sentences(text)
    words = tokenize(text)
    n_sentences = max(len(sentences), 1)
    n_words = max(len(words), 1)
    syllables = sum(count_syllables(w) for w in words)

    words_per_sentence = n_words / n_sentences
    syllables_per_word = syllables / n_words
    flesch = 206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word
    grade = 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59

    if flesch >= 70:
        ease_label = "Easy"
    elif flesch >= 50:
        ease_label = "Moderate"
    else:
        ease_label = "Difficult"

    return dict([
        ("Words", len(words)),
        ("Sentences", len(sentences)),
        ("Avg words / sentence", round(words_per_sentence, 1)),
        ("Avg syllables / word", round(syllables_per_word, 2)),
        ("Flesch Reading Ease", round(flesch, 1)),
        ("Reading level", ease_label),
        ("Grade level (FK)", round(max(grade, 0), 1)),
        ("Est. reading time (min)", round(len(words) / 200, 1)),
    ])


def extract_pdf_text(file_bytes):
    """Return (full_text, list_of_page_texts)."""
    if PdfReader is None:
        raise RuntimeError("pypdf is not installed. Run: pip install pypdf")
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(pages), pages


# --------------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------------- #

st.set_page_config(page_title="PDF Summarizer AI", page_icon="\U0001F4C4", layout="wide")


def get_active_text():
    return st.session_state.get("doc_text", "")


def render_sidebar():
    st.sidebar.title("\U0001F4C4 PDF Summarizer AI")
    st.sidebar.caption("Offline extractive summarization - no API keys, no network.")
    st.sidebar.divider()

    st.sidebar.subheader("1. Load a document")
    source = st.sidebar.radio(
        "Source", ["Upload PDF", "Paste text", "Use sample document"],
        label_visibility="collapsed",
    )

    if source == "Upload PDF":
        uploaded = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])
        if uploaded is not None:
            try:
                text, pages = extract_pdf_text(uploaded.read())
                st.session_state["doc_text"] = text
                st.session_state["doc_pages"] = pages
                st.session_state["doc_name"] = uploaded.name
                st.sidebar.success("Loaded '%s' (%d pages)." % (uploaded.name, len(pages)))
                if not text.strip():
                    st.sidebar.warning(
                        "No selectable text found - this may be a scanned/image PDF."
                    )
            except Exception as exc:
                st.sidebar.error("Could not read PDF: %s" % exc)

    elif source == "Paste text":
        pasted = st.sidebar.text_area("Paste text", height=200)
        if st.sidebar.button("Use this text", use_container_width=True):
            st.session_state["doc_text"] = pasted
            st.session_state["doc_pages"] = [pasted]
            st.session_state["doc_name"] = "Pasted text"
            st.sidebar.success("Text loaded.")

    else:
        if st.sidebar.button("Load sample document", use_container_width=True):
            st.session_state["doc_text"] = SAMPLE_TEXT
            st.session_state["doc_pages"] = [SAMPLE_TEXT]
            st.session_state["doc_name"] = "Sample: AI and Summarization"
            st.sidebar.success("Sample loaded.")

    st.sidebar.divider()
    st.sidebar.subheader("2. Summary settings")
    method = st.sidebar.selectbox(
        "Algorithm", ["TextRank", "Frequency (fast)"],
        help="TextRank builds a sentence-similarity graph; Frequency is a faster heuristic.",
    )
    length = st.sidebar.slider("Summary length (sentences)", 1, 15, 5)
    return method, length


def tab_summary(method, length):
    text = get_active_text()
    st.header("✨ Summary")
    if not text.strip():
        st.info("Load a document from the sidebar to begin.")
        return

    method_key = "TextRank" if method.startswith("TextRank") else "Frequency"
    with st.spinner("Summarizing..."):
        summary, chosen, sentences, scores = summarize(text, length, method_key)

    orig_words = len(tokenize(text))
    sum_words = len(tokenize(summary))
    ratio = (sum_words / orig_words * 100) if orig_words else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Original words", format(orig_words, ","))
    c2.metric("Summary words", format(sum_words, ","))
    c3.metric("Compression", "%.0f%%" % ratio)

    st.subheader("Summary - %d key sentence(s)" % len(chosen))
    st.write(summary if summary.strip() else "_No summary could be generated._")

    st.download_button(
        "⬇️ Download summary (.txt)",
        data=summary,
        file_name="summary.txt",
        mime="text/plain",
    )

    with st.expander("\U0001F50D Highlighted source - selected sentences in bold"):
        parts = []
        chosen_set = set(chosen)
        for i, s in enumerate(sentences):
            if i in chosen_set:
                parts.append("**%s**" % s)
            else:
                parts.append("<span style='color:gray'>%s</span>" % s)
        st.markdown(" ".join(parts), unsafe_allow_html=True)


def tab_keywords():
    text = get_active_text()
    st.header("🏷️ Keywords and Topics")
    if not text.strip():
        st.info("Load a document from the sidebar to begin.")
        return

    top_n = st.slider("Number of keywords", 5, 40, 15)
    keywords = extract_keywords(text, top_n)
    if not keywords:
        st.warning("No keywords found.")
        return

    df = pd.DataFrame(keywords, columns=["Keyword", "Frequency"])
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Frequency chart")
        st.bar_chart(df.set_index("Keyword"))
    with col2:
        st.subheader("Top terms")
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Keyword cloud (size = frequency)")
    max_f = keywords[0][1]
    chips = []
    for kw, f in keywords:
        size = 0.8 + 1.6 * (f / max_f)
        chips.append(
            "<span style='font-size:%.2fem; padding:2px 8px; display:inline-block;'>%s</span>"
            % (size, kw)
        )
    st.markdown(" ".join(chips), unsafe_allow_html=True)


def tab_analytics():
    text = get_active_text()
    st.header("📊 Document Analytics")
    if not text.strip():
        st.info("Load a document from the sidebar to begin.")
        return

    metrics = readability_metrics(text)
    cols = st.columns(4)
    items = list(metrics.items())
    for idx, kv in enumerate(items):
        cols[idx % 4].metric(kv[0], kv[1])

    st.divider()
    st.subheader("Per-page breakdown")
    pages = st.session_state.get("doc_pages", [text])
    rows = []
    for i, page in enumerate(pages, start=1):
        words = tokenize(page)
        rows.append(dict(
            Page=i,
            Words=len(words),
            Sentences=len(split_sentences(page)),
            Characters=len(page),
        ))
    page_df = pd.DataFrame(rows)
    st.dataframe(page_df, use_container_width=True, hide_index=True)
    if len(page_df) > 1:
        st.bar_chart(page_df.set_index("Page")["Words"])


def tab_text():
    text = get_active_text()
    st.header("📃 Full Extracted Text")
    if not text.strip():
        st.info("Load a document from the sidebar to begin.")
        return
    st.caption("Document: %s" % st.session_state.get("doc_name", "Untitled"))
    st.text_area("Extracted text", value=text, height=480)
    st.download_button(
        "⬇️ Download text (.txt)", data=text,
        file_name="extracted_text.txt", mime="text/plain",
    )


ABOUT_TEXT = """
**PDF Summarizer AI** is a fully offline document assistant. It requires **no API
keys** and makes **no network calls** - every computation runs locally.

**How summarization works**
- The document is split into sentences.
- **TextRank** builds a graph where each sentence is a node and edges represent
  word-overlap similarity. A PageRank-style power iteration finds the most
  *central* sentences - these become the summary.
- The **Frequency** method is a lighter heuristic that scores sentences by how
  many high-frequency content words they contain.

**Features**
- 📄 Extract text from PDFs (via `pypdf`)
- ✨ Extractive summarization with adjustable length
- 🏷️ Keyword extraction with chart and word cloud
- 📊 Readability metrics (Flesch Reading Ease, grade level, reading time)
- 📃 Full text view with download

**Tips**
- Scanned/image-only PDFs have no embedded text and will not extract - use a
  text-based PDF or paste text directly.
- Longer documents benefit from TextRank; very large ones summarize faster with
  the Frequency method.
"""


def main():
    method, length = render_sidebar()

    st.title("PDF Summarizer AI")
    st.caption(
        "Summarize and analyze documents entirely on-device. "
        "Upload a PDF, paste text, or try the sample."
    )

    tabs = st.tabs(["✨ Summary", "🏷️ Keywords", "📊 Analytics", "📃 Full Text", "ℹ️ About"])
    with tabs[0]:
        tab_summary(method, length)
    with tabs[1]:
        tab_keywords()
    with tabs[2]:
        tab_analytics()
    with tabs[3]:
        tab_text()
    with tabs[4]:
        st.header("ℹ️ About this app")
        st.markdown(ABOUT_TEXT)


if __name__ == "__main__":
    main()
