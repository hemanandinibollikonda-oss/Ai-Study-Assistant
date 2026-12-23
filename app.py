import json
import math
import re
import sqlite3
import urllib.error
import urllib.request
import uuid
from collections import Counter
from contextlib import closing

import streamlit as st
from pypdf import PdfReader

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
    return re.findall(r"\w+", text.lower())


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


def ask_gemini(api_key, question, context, as_json=False):
    prompt = ("Answer the question using only the notes below. "
              "If the answer is not in the notes, say so.\n\n"
              f"Notes:\n{context}\n\nQuestion: {question}")
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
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
            with urllib.request.urlopen(request, timeout=90) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            # 429 = limit reached, 503 = busy. Try the next model.
            if error.code in (429, 503) and model != MODELS[-1]:
                continue
            raise
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts)


def make_quiz(api_key, count, notes):
    task = (f"Create {count} multiple-choice questions. Reply with a JSON list. "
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
        with st.container(border=True):  # box for each question
            st.markdown(f"**{n + 1}. {q['question']}**")
            for i, option in enumerate(q["options"]):
                line = f"{'ABCD'[i]}) {option}"
                if i == q["answer"]:
                    st.success(line)  # green
                elif i == pick:
                    st.error(line)  # red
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


st.set_page_config(page_title="AI Study Assistant", page_icon="🤖")
st.title("🤖 AI Study Assistant 🎓")
st.caption("Upload your notes, ask questions and test yourself ✨")

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = st.sidebar.text_input("Gemini API key", type="password").strip()

uploaded = st.file_uploader("Upload your notes (PDF)", type="pdf")

if uploaded:
    try:
        reader = PdfReader(uploaded)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        st.error("Could not read this PDF. Try a different, unlocked file.")
        st.stop()

    if not text.strip():
        st.warning("No text found. This may be a scanned PDF (images only).")
        st.stop()

    chunks = split_text(text)

    st.success(f"Made {len(chunks)} chunks from {len(reader.pages)} pages.")

    question = st.text_input("Ask a question about your notes")
    if question:
        matches = search(question, chunks)
        # A summary needs the whole document
        if "summar" in question.lower():
            matches = chunks
        if not matches:
            st.info("No match found. Try other words from your notes.")
        elif not api_key:
            st.warning("Enter your Gemini API key in the sidebar.")
        else:
            try:
                # Ask and save only once for the same question
                key = (uploaded.name, question)
                if st.session_state.get("answer_key") != key:
                    with st.spinner("Thinking..."):
                        answer = ask_gemini(api_key, question,
                                            "\n\n".join(matches))
                    run_sql("INSERT INTO history (file_name, question, answer) "
                            "VALUES (?, ?, ?)",
                            (uploaded.name, question, answer))
                    st.session_state["answer"] = answer
                    st.session_state["answer_key"] = key
                st.subheader("Answer")
                st.write(st.session_state["answer"])
            except urllib.error.HTTPError as error:
                st.error(f"Gemini error {error.code}: {error.read().decode()[:300]}")
            except Exception as error:
                st.error(f"Could not get an answer: {error}")

        if matches:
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
            key = (uploaded.name, count)
            try:
                if st.session_state.get("quiz_key") != key:
                    with st.spinner("Making quiz..."):
                        quiz = make_quiz(api_key, count, "\n\n".join(chunks))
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