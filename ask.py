import time
import numpy as np
import argparse
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.prompts import ChatPromptTemplate
from langchain.callbacks.base import BaseCallbackHandler

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
You are a surgical nursing assistant.

Answer the question using ONLY the information explicitly stated in the context.
- Copy the text verbatim if it contains the answer.
- Do NOT infer, guess, or summarize.
- Do NOT provide explanations, examples, or reasoning.
- If the answer is not explicitly stated, respond exactly:
"I'm sorry, but that information is not available in the provided surgical nursing reference."

Context:
{context}

Question:
{question}

Answer:
"""

class NormalizedOllamaEmbeddings(OllamaEmbeddings):    
    def embed_documents(self, texts):
        embeddings = super().embed_documents(texts)
        return [np.array(e) / (np.linalg.norm(e) + 1e-9) for e in embeddings]
    
    def embed_query(self, text):
        embedding = super().embed_query(text)
        return (np.array(embedding) / (np.linalg.norm(embedding) + 1e-9)).tolist()

class StreamingHandler(BaseCallbackHandler):
    def on_llm_new_token(self, token: str, **kwargs) -> None:
        print(token, end='', flush=True)

def main():
    # Create CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    print("\n\nThinking...\n\n")

    # Prepare the DB with Ollama embeddings.
    embedding_function = NormalizedOllamaEmbeddings(model="nomic-embed-text")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Use Ollama LLM for generating response.
    stream_handler = StreamingHandler()
    model = model = OllamaLLM(
        model="llama3.2",
        num_gpu=1,
        temperature=0,
        num_ctx=512,
        streaming=True
    )

    # Search in the DB.
    timeTotal1 = timeRetrieval1 = time.perf_counter()
    results = db.similarity_search_with_score(query_text, k=3)
    timeRetrieval2 = time.perf_counter()
    timeRetrieval = timeRetrieval2 - timeRetrieval1

    if len(results) == 0:
        print("Unable to find matching results.")
        return
    
    # Build context from the returned documents.
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    
    try:
        print("\t\t\tAnswer:")
        print("="*60)
        timeGeneration1 = time.perf_counter()
        model.generate([prompt], callbacks=[stream_handler])
        timeTotal2 = timeGeneration2 = time.perf_counter()
        timeGeneration = timeGeneration2 - timeGeneration1
        timeTotal = timeTotal2 - timeTotal1
        
        print("\n\n" + "-"*80)
        for i, (doc, dist) in enumerate(results):
            # ||a-b||^2 = 2(1 - cos(a,b))
            cos = 1 - (dist**2) / 2
            source = doc.metadata.get("source")
            print(f"📁 {i+1}. Source: {source} | L2 Distance: {dist:.4f} | Cosine: {cos:.4f}")
        print("-"*80 + "\n")
        print(f"Retrieval latency: {timeRetrieval:.2f}s\n")
        print(f"Generation latency: {timeGeneration:.2f}s\n")
        print(f"End-end latency (total): {timeTotal:.2f}s")
    except Exception as e:
        print(f"LLM invocation failed: {e}")

if __name__ == "__main__":
    main()