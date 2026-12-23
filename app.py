import base64
import hashlib
import io
import json
import math
import re
import sqlite3
import urllib.error
import urllib.request
import uuid
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from xml.etree import ElementTree

import streamlit as st
from pypdf import PdfReader, PdfWriter

st.set_page_config(page_title="AI Study Assistant", page_icon="🤖")

# Each visit gets its own history file, so friends don't see yours
if "db_file" not in st.session_state:
    st.session_state["db_file"] = f"history_{uuid.uuid4().hex}.db"
DB_FILE = st.session_state["db_file"]


def run_sql(sql, values=()):
    """Create the table if needed, run one SQL statement, return any rows."""
    with closing(sqlite3.connect(DB_FILE)) as db:
        with db:  # saves the changes
            db.execute("""CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT,
                question TEXT,
                answer TEXT,
                asked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
            return db.execute(sql, values).fetchall()


def split_text(text, size=150, overlap=30):
    """Split text into chunks of `size` words that overlap a little."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def tokenize(text):
    # Split on spaces and punctuation, so Telugu words stay whole
    return re.findall(r"[^\s.,;:!?()\[\]{}\"'।|/-]+", text.lower())


def search(question, chunks, top=3):
    """Rank chunks by TF-IDF: rare words from the question count more."""
    counts = [Counter(tokenize(chunk)) for chunk in chunks]
    words = set(tokenize(question))
    scores = [0.0] * len(chunks)
    for word in words:
        found = sum(1 for c in counts if word in c)
        if found == 0:
            continue
        weight = math.log(1 + len(chunks) / found)
        for i, c in enumerate(counts):
            scores[i] += weight * c[word] / (c[word] + 1.5)
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:top] if scores[i] > 0]


# If one model is busy, the next one is tried
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"]


def call_gemini(api_key, parts, as_json=False):
    payload = {"contents": [{"parts": parts}]}
    if as_json:
        payload["generationConfig"] = {"responseMimeType": "application/json"}
    body = json.dumps(payload).encode()
    for model in MODELS:
        url = ("https://generativelanguage.googleapis.com/v1beta/"
               f"models/{model}:generateContent")
        request = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        })
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            # 429 = limit reached, 503 = busy. Try the next model.
            if error.code in (429, 503) and model != MODELS[-1]:
                continue
            raise
        reply = data["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in reply)


def ask_gemini(api_key, question, context, as_json=False):
    prompt = ("Answer the question using only the notes below. "
              "If the answer is not in the notes, say so.\n\n"
              f"Notes:\n{context}\n\nQuestion: {question}")
    return call_gemini(api_key, [{"text": prompt}], as_json)


def ai_text(api_key, data, mime, name):
    """Read a scanned page or image with AI, and save the result."""
    saved = Path(f"ocr_{name}.txt")
    if saved.exists():
        return saved.read_text(encoding="utf-8")
    if not api_key:
        st.warning("This file needs AI reading. Enter your Gemini API key.")
        st.stop()
    if len(data) > 14_000_000:
        st.warning("This file is too big. Try fewer pages or a smaller image.")
        st.stop()
    file_part = {"mime_type": mime, "data": base64.b64encode(data).decode()}
    task = ("Copy out all the text here in its original language. "
            "Do not translate or summarize. Reply with the text only.")
    text = call_gemini(api_key, [{"inline_data": file_part}, {"text": task}])
    saved.write_text(text, encoding="utf-8")
    return text


def read_pdf(api_key, data, name, use_ai):
    pages = PdfReader(io.BytesIO(data)).pages
    total = len(pages)
    file_id = hashlib.md5(data).hexdigest()
    first, last = 1, total
    if total > 1:
        first, last = st.slider(f"Pages to study from {name} (max 30)",
                                1, total, (1, min(total, 30)),
                                key=f"range_{file_id}")
    if last - first + 1 > 30:
        st.warning("Select 30 pages or fewer.")
        st.stop()
    chosen = [pages[i] for i in range(first - 1, last)]
    text = "\n".join(page.extract_text() or "" for page in chosen)

    # Very little text per page usually means a scanned PDF
    if not use_ai and len(text.split()) >= 20 * len(chosen):
        return text, len(chosen)

    texts = []
    bar = st.progress(0.0)
    for start in range(0, len(chosen), 5):
        writer = PdfWriter()
        for page in chosen[start:start + 5]:
            writer.add_page(page)
        part = io.BytesIO()
        writer.write(part)
        end = min(start + 5, len(chosen))
        texts.append(ai_text(api_key, part.getvalue(), "application/pdf",
                             f"{file_id}_{first + start}_{first + end - 1}"))
        bar.progress(end / len(chosen),
                     text=f"Read {end} of {len(chosen)} pages")
    return "\n".join(texts), len(chosen)


def read_word(data):
    """A .docx file is a zip with XML inside."""
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as docx:
        root = ElementTree.fromstring(docx.read("word/document.xml"))
    return "\n".join("".join(t.text or "" for t in para.iter(ns + "t"))
                     for para in root.iter(ns + "p"))


def make_quiz(api_key, count, notes, language):
    task = (f"Create {count} multiple-choice questions in {language}. "
            "Reply with a JSON list. "
            'Each item: {"question": "...", "options": ["...", "...", "...", '
            '"..."], "answer": 0}. "answer" is the position (0 to 3) of the '
            "correct option. Do not write A, B, C, D inside the options.")
    items = json.loads(ask_gemini(api_key, task, notes, as_json=True))
    return [q for q in items
            if len(q.get("options", [])) == 4 and q.get("answer") in (0, 1, 2, 3)]


def show_quiz(quiz):
    number = st.session_state.get("quiz_no", 0)
    picks = st.session_state.get("picks")

    if picks is None:  # not submitted yet
        with st.form(f"quiz_form_{number}", border=False):
            chosen = []
            for n, q in enumerate(quiz):
                with st.container(border=True):  # box for each question
                    chosen.append(st.radio(
                        f"**{n + 1}. {q['question']}**",
                        range(4),
                        format_func=lambda i, opts=q["options"]:
                            f"{'ABCD'[i]}) {opts[i]}",
                        index=None,
                        key=f"q_{number}_{n}"))
            if st.form_submit_button("Submit quiz"):
                st.session_state["picks"] = chosen
                st.rerun()
        return

    score = sum(1 for q, p in zip(quiz, picks) if p == q["answer"])
    st.subheader(f"Final score: {score} / {len(quiz)}")
    for n, (q, pick) in enumerate(zip(quiz, picks)):
        with st.container(border=True):
            st.markdown(f"**{n + 1}. {q['question']}**")
            for i, option in enumerate(q["options"]):
                line = f"{'ABCD'[i]}) {option}"
                if i == q["answer"]:
                    st.success(f"✅ {line}")  # green
                elif i == pick:
                    st.error(f"❌ {line}")  # red
                else:
                    st.write(line)
            if pick == q["answer"]:
                st.write("Correct: 1 point")
            elif pick is None:
                st.write("Not answered: 0 points")
            else:
                st.write("Wrong: 0 points")

    if st.button("Try again"):
        st.session_state["picks"] = None
        st.session_state["quiz_no"] = number + 1
        st.rerun()


st.title("🤖 AI Study Assistant 🎓")
st.caption("Upload your notes, ask questions and test yourself ✨")

# Use the key from Streamlit Secrets, or ask the visitor for one
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = st.sidebar.text_input("Gemini API key", type="password").strip()

uploads = st.file_uploader("Upload PDF, Word or images",
                           type=["pdf", "docx", "png", "jpg", "jpeg", "webp"],
                           accept_multiple_files=True)
use_ai = st.checkbox("Telugu PDF (read with AI)")
language = st.selectbox("Answer and quiz language",
                        ["Same as notes", "English", "Telugu"])
if language == "Same as notes":
    language = "the same language as the notes"

if uploads:
    texts = []
    total_pages = 0
    for file in uploads:
        data = file.getvalue()
        kind = file.name.lower().rsplit(".", 1)[-1]
        try:
            if kind == "pdf":
                part, pages = read_pdf(api_key, data, file.name, use_ai)
            elif kind == "docx":
                part, pages = read_word(data), 0
            else:
                with st.spinner(f"Reading {file.name}..."):
                    part = ai_text(api_key, data, file.type,
                                   hashlib.md5(data).hexdigest())
                pages = 1
        except Exception as error:
            st.error(f"Could not read {file.name}: {error}")
            st.stop()
        texts.append(part)
        total_pages += pages

    text = "\n".join(texts)
    if not text.strip():
        st.warning("No text found in these files.")
        st.stop()

    file_names = ", ".join(file.name for file in uploads)
    chunks = split_text(text)
    doc_id = hashlib.md5(text.encode()).hexdigest()

    st.success(f"Ready: {len(uploads)} file(s), {total_pages} pages/images, "
               f"{len(text.split())} words.")

    question = st.text_input("Ask a question about your notes")
    if question:
        matches = search(question, chunks)
        # Summaries, and questions in another language, need all the notes
        if "summar" in question.lower() or not matches:
            matches = chunks
        if not api_key:
            st.warning("Enter your Gemini API key in the sidebar.")
        else:
            try:
                key = (doc_id, question, language)
                if st.session_state.get("answer_key") != key:
                    with st.spinner("Thinking..."):
                        answer = ask_gemini(
                            api_key,
                            f"{question} (Answer in {language}.)",
                            "\n\n".join(matches))
                    run_sql("INSERT INTO history (file_name, question, answer) "
                            "VALUES (?, ?, ?)",
                            (file_names, question, answer))
                    st.session_state["answer"] = answer
                    st.session_state["answer_key"] = key
                st.subheader("Answer")
                st.write(st.session_state["answer"])
            except Exception as error:
                st.error(f"Could not get an answer: {error}")

        with st.expander("Parts of your notes used"):
            for chunk in matches:
                st.write(chunk)

    if not api_key:
        st.info("Enter your Gemini API key in the sidebar to use the quiz.")
    elif st.button("Quiz"):
        st.session_state["show_quiz"] = True

    if api_key and st.session_state.get("show_quiz"):
        count = st.radio("How many quiz questions?", [10, 20, 30, 40, 50],
                         index=None, horizontal=True)
        if count:
            key = (doc_id, count, language)
            try:
                if st.session_state.get("quiz_key") != key:
                    with st.spinner("Making quiz..."):
                        quiz = make_quiz(api_key, count, text, language)
                    st.session_state["quiz"] = quiz
                    st.session_state["quiz_key"] = key
                    st.session_state["picks"] = None
                    st.session_state["quiz_no"] = (
                        st.session_state.get("quiz_no", 0) + 1)
                show_quiz(st.session_state["quiz"])
            except Exception as error:
                st.error(f"Could not make the quiz: {error}")

with st.expander("History"):
    rows = run_sql("SELECT file_name, question, answer FROM history "
                   "ORDER BY id DESC LIMIT 10")
    for file_name, old_question, old_answer in rows:
        st.markdown(f"**{old_question}** ({file_name})")
        st.write(old_answer)
