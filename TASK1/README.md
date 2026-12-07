# NexusAI Evidence Based Research Assistant

A document-based RAG project for the supplied Panama Papers corpus. It uses recursive text splitting, local Sentence Transformer embeddings, exact FAISS cosine search, Gemini answer generation, and a Streamlit evidence viewer.

## Run on Windows

Install 64-bit Python 3.12. Open PowerShell in this project folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Put the supplied `NexusAI_Task1Dataset_PanamaPapers_Corpus.zip` in `data/raw/`. You can also put the extracted folder there. The indexer searches nested folders for TXT and Markdown documents and can read JSON, CSV, or TSV metadata files named with `metadata` or `manifest`. Sample questions, README files, and other named support files are skipped. When metadata cannot be matched, citations still identify the document by its path.

Open `.env` in your editor and fill in `GEMINI_API_KEY`. If your key has access to a different Flash model, update `GEMINI_MODEL`. Search works without a Gemini key. The first indexing run downloads the embedding model. With a Gemini key, the app sends the question and retrieved passages to Gemini for answer generation.

```powershell
.\.venv\Scripts\python.exe -m src.index
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux, use `python3.12 -m venv .venv`, `.venv/bin/python` in place of the Windows Python path, and `cp .env.example .env`.

## Inspect retrieval from the terminal

```powershell
.\.venv\Scripts\python.exe -m src.retrieve "What were the Panama Papers?" --top-k 5
```

Each hit shows a source ID, a stable chunk ID, a cosine similarity score, and the passage. Similarity measures how closely the two embeddings match. It is not a probability that an answer is correct. Try the same query with `--top-k 3` and `--top-k 8`. To rebuild from another location, pass `--source "C:\path\to\corpus.zip"` to `src.index`. Use `--chunk-size` and `--overlap` to compare chunking settings.

## How it works

1. `src/ingest.py` reads documents, cleans whitespace, and generates overlapping chunks with source metadata.
2. `src/index.py` embeds every chunk and saves the FAISS vectors and metadata together in `index_store/corpus.zip`.
3. `src/retrieve.py` embeds the question with the same model and ranks passages by cosine similarity.
4. `src/generate.py` asks Gemini for individual claims linked to exact quotations. It checks each source ID and quotation against the retrieved text before showing an answer. Review the quoted evidence to judge whether it fully supports the claim.
5. `app.py` shows the answer, quotations, and the full retrieved passages.

## Demonstration

Start with an answerable sample question and expand the cited passage. Ask a paraphrase and show whether it finds the same evidence. Finish with a question the corpus cannot answer and show the assistant's response. Record the results using `evaluation/results.md`.
