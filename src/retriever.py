from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

def load_vectorstore(persist_dir: str = "chroma_db"):
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_model
    )
    return vectorstore

def retrieve_chunks(query: str, vectorstore, k: int = 3):
    results = vectorstore.similarity_search(query, k=k)
    return results

if __name__ == "__main__":
    vectorstore = load_vectorstore()
    query = "What is tokenization?"
    results = retrieve_chunks(query, vectorstore)
    
    for i, chunk in enumerate(results):
        print(f"\n--- Chunk {i+1} ---")
        print(chunk.page_content)