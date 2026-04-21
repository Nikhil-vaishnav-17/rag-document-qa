from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def load_document(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    return pages

def chunk_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(pages)
    return chunks

def load_embedding_model():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings

import uuid

def store_embeddings(chunks, embedding_model, persist_dir: str = None):
    if persist_dir is None:
        persist_dir = f"chroma_{uuid.uuid4().hex[:8]}"
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir
    )
    return vectorstore, persist_dir

if __name__ == "__main__":
    pages = load_document("data/test.pdf")
    chunks = chunk_documents(pages)
    embedding_model = load_embedding_model()
    vectorstore = store_embeddings(chunks, embedding_model)
    print(f"Stored {len(chunks)} chunks in ChromaDB")