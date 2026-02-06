from langchain_ollama import OllamaEmbeddings
import numpy as np

def main():
    print("COMPARE TWO WORD WORD EMBEDDINGS")
    word1 = input("\nFirst word -> ")
    word2 = input("\nSecond word -> ")

    # Use Ollama embeddings.
    embedding_function = OllamaEmbeddings(model="nomic-embed-text")

    vector1 = embedding_function.embed_query(word1)
    vector2 = embedding_function.embed_query(word2)

    print("-"*60)
    print(f"{word1} vector (first 5): {vector1[:5]}")
    print(f"{word1} length: {len(vector1)}")
    print("-"*60)
    print(f"{word2} vector (first 5): {vector2[:5]}")
    print(f"{word2} length: {len(vector2)}")
    print("-"*60)

    # Cosine similarity.
    similarity = np.dot(vector1, vector2) / (np.linalg.norm(vector1) * np.linalg.norm(vector2))
    
    print(f"\nCosine similarity between ({word1}, {word2}): {similarity:.4f}")

if __name__ == "__main__":
    main()