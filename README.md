# DocuMind AI — Retrieval-Augmented Question Answering

DocuMind AI is a small Retrieval-Augmented Generation (RAG) application. It answers questions from uploaded PDF and TXT documents rather than relying on general model knowledge.

## Features

- Reads PDF and TXT documents.
- Splits text into overlapping chunks.
- Creates vector embeddings with `gemini-embedding-001`.
- Retrieves the most relevant passages using cosine similarity.
- Generates answers using only retrieved document context.
- Shows retrieved passages with filename, page, chunk number, and similarity score.
- Returns **"Not found in the uploaded documents."** when the retrieval score is too low or the context does not contain the answer.

## Tech stack

- Python
- Streamlit
- Google Gen AI Python SDK
- Gemini embeddings and Gemini text generation
- NumPy
- pypdf

## Project structure

```text
documind_ai/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── sample_docs/
```

## Setup

1. Install Python 3.10 or later.
2. Open this folder in VS Code.
3. Create and activate a virtual environment:

   **Windows**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```

5. Get a Gemini API key from Google AI Studio:
   https://aistudio.google.com/app/apikey

6. Create a file named `.env` in the project folder. Copy the contents of `.env.example` and replace the placeholder with your API key:
   ```text
   GEMINI_API_KEY=your_actual_key
   ```

   Never upload `.env` or share your API key.

7. Start the app:
   ```bash
   streamlit run app.py
   ```

8. Open the local URL shown in the terminal, upload a PDF/TXT document, click **Process documents**, and ask a question.

## How it works

1. **Load:** Extract text from each uploaded PDF or TXT file.
2. **Chunk:** Split extracted text into chunks of 900 characters with 150 characters of overlap.
3. **Embed:** Convert each chunk into a numerical vector using `gemini-embedding-001`.
4. **Retrieve:** Embed the user's question and rank document chunks using cosine similarity.
5. **Generate:** Send the question and retrieved passages to Gemini with instructions to use only the supplied context.
6. **Cite:** Display the answer and the retrieved source passages. Each answer citation identifies the filename and page.
7. **Abstain:** If the best similarity score is below the configured threshold, return "Not found in the uploaded documents."

## Test checklist

- [ ] Upload a text-based PDF or TXT file.
- [ ] Ask a question whose answer is clearly present.
- [ ] Confirm the answer includes a source citation.
- [ ] Expand Retrieved passages and confirm the source text is visible.
- [ ] Ask an unrelated question and check that the app responds that the answer was not found.
- [ ] Confirm `.env` is not committed to GitHub.

## Design decisions and limitations

- The first version supports PDF and TXT files to keep the project small and easy to run.
- Scanned/image-only PDFs may not contain extractable text and need OCR before upload.
- The similarity threshold is a simple guardrail, not a guarantee. The model is also instructed to abstain when the retrieved text does not support an answer.
- The app sends document text to the Gemini API for embedding and answer generation. Avoid uploading confidential information.
- The index is kept in the current Streamlit session; reprocess documents after restarting the app.

## Future improvements

- Add DOCX support.
- Save embeddings in a persistent vector database.
- Add OCR for scanned PDFs.
- Add more robust evaluation and configurable retrieval settings.
