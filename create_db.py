from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import os
import shutil
import numpy as np

CHROMA_PATH = "chroma"
DATA_PATH = "data/markdown"

class NormalizedOllamaEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts):
        embeddings = super().embed_documents(texts)
        return [np.array(e) / (np.linalg.norm(e) + 1e-9) for e in embeddings]
    
    def embed_query(self, text):
        embedding = super().embed_query(text)
        return (np.array(embedding) / (np.linalg.norm(embedding) + 1e-9)).tolist()

def main():
    generate_data_store()

def generate_data_store():
    documents = load_documents()
    chunks = split_text(documents)
    save_to_chroma(chunks)

def load_documents():
    loader = DirectoryLoader(DATA_PATH, glob="*.md")
    documents = loader.load()
    return documents

def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

    return chunks

def save_to_chroma(chunks: list[Document]):
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    embedding_function = NormalizedOllamaEmbeddings(model="nomic-embed-text")
    batch_size = 5000
    db = None

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}: {len(batch)} chunks...")
        if db is None:
            db = Chroma.from_documents(batch, embedding_function, persist_directory=CHROMA_PATH)
        else:
            db.add_documents(batch)

    if db:
        db.persist()
        print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")

if __name__ == "__main__":
    main()
