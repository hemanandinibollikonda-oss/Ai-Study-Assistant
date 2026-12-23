# 🤖 AI Study Assistant 🎓

Upload your notes, ask questions and test yourself with AI-generated quizzes.

**Live demo:** https://your-app-link.streamlit.app

## Features
- Upload PDF (normal or scanned), Word (.docx) and images
- Select up to 30 pages from each PDF
- Ask questions and get answers in English or Telugu
- Quizzes with 10 to 50 questions, scoring and correct answers
- History of recent questions for the current visit

## Tech Stack
- Python and Streamlit
- Google Gemini API (answers, quizzes, reading scans)
- TF-IDF search written in Python
- SQLite

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Get a free API key from https://aistudio.google.com/app/apikey and enter it in the sidebar.

## Note
- Text sent for answers, quizzes and scan reading goes to Google's Gemini API. Do not upload personal documents.
- AI can make mistakes, so check important facts with your original notes.

## Author
Hema Nandini Bollikonda
