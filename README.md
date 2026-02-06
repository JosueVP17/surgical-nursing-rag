# Surgical Nursing RAG

This repository contains a **retrieval-augmented generation (RAG) system** for clinical questions based on _Medical-Surgical Nursing_ (OpenStax, ISBN 978-1-961584-40-2). It uses **Ollama embeddings** and **Chroma** to build a vector database from Markdown files and answer questions with context from the textbook.

---

## Technologies

This project uses:

- **Python 3.11**
- **LangChain** – for LLM and RAG orchestration
- **Chroma** – vector database for embeddings
- **Ollama** – local embeddings and LLM inference
- **NumPy** – for numerical operations and cosine similarity

## Files

- **create_db.py**  
  Loads Markdown files from `data/markdown`, splits them into chunks, and creates a Chroma vector database with Ollama embeddings.

- **embeddings_test.py**  
  Simple script to test Ollama embeddings and compute cosine similarity between two words.

- **ask.py**  
  Uses the Chroma database and Ollama LLM to answer user queries with context from the textbook. It runs in streaming mode for real-time output.

---

## Requirements

Dependencies can be installed via:

```bash
pip install -r requirements.txt
```

## Usage

1. Test embeddings

```bash
python embeddings_test.py
```

If you want to test the langchain installation, enter two words to get their vector embeddings. It computes cosine similarity between them.

2. Build the database

```bash
python create_db.py
```

This will:

Load all .md files from data/markdown.

Split them into chunks (1000 characters per chunk, 100 overlap).

Save embeddings to chroma/.

3. Ask questions (example)

```bash
python ask.py "What specific precautions should be taken when mobilizing a patient with drains and catheters?"
```

Answers are generated based only on the textbook content. If the information is not present in the database, the fallback is:

```
I'm sorry, but that information is not available in the provided surgical nursing reference.
```

## Reference

OpenStax. Medical-Surgical Nursing. OpenStax, 2022. ISBN: 978-1-961584-40-2. https://openstax.org/details/books/medical-surgical-nursing

This project uses the textbook content for educational purposes. All questions and answers are derived directly from OpenStax material.
