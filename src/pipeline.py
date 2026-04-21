from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from src.retriever import load_vectorstore

load_dotenv()

def load_llm():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )
    return llm

def build_pipeline(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = load_llm()

    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the context below.
    If you don't know the answer, say you don't know.

    Context: {context}
    Question: {question}
    """)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever

if __name__ == "__main__":
    chain, retriever = build_pipeline()
    question = "What is tokenization?"
    answer = chain.invoke(question)
    print(f"Answer:\n{answer}")