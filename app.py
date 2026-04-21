import gradio as gr
import shutil
from src.ingest import load_document, chunk_documents, load_embedding_model, store_embeddings
from src.pipeline import build_pipeline

embedding_model = load_embedding_model()
chain = None
retriever = None
vectorstore = None

current_db_dir = None

def ingest_pdf(pdf_file):
    global chain, retriever, vectorstore, current_db_dir

    if pdf_file is None:
        if vectorstore is not None:
            vectorstore.delete_collection()
        if current_db_dir:
            shutil.rmtree(current_db_dir, ignore_errors=True)
        chain, retriever, vectorstore, current_db_dir = None, None, None, None
        return "PDF removed. Upload a new one to continue."

    if vectorstore is not None:
        vectorstore.delete_collection()
    if current_db_dir:
        shutil.rmtree(current_db_dir, ignore_errors=True)

    pages = load_document(pdf_file.name)
    chunks = chunk_documents(pages)
    vectorstore, current_db_dir = store_embeddings(chunks, embedding_model)

    chain, retriever = build_pipeline(vectorstore)
    return f"Ingested {len(chunks)} chunks. You can now ask questions."

def answer_question(question):
    if chain is None:
        return "Please upload a PDF first.", ""
    
    answer = chain.invoke(question)
    sources = retriever.invoke(question)
    source_text = "\n\n".join(
        [f"Chunk {i+1}:\n{doc.page_content}" for i, doc in enumerate(sources)]
    )
    return answer, source_text

with gr.Blocks(title="RAG Document Q&A") as demo:
    gr.Markdown("## RAG Document Q&A")
    
    with gr.Row():
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
        ingest_status = gr.Textbox(label="Status")
    
    pdf_input.change(fn=ingest_pdf, inputs=pdf_input, outputs=ingest_status)
    
    question_input = gr.Textbox(label="Ask a question")
    ask_btn = gr.Button("Ask")
    
    answer_output = gr.Textbox(label="Answer")
    sources_output = gr.Textbox(label="Retrieved Chunks")
    
    ask_btn.click(fn=answer_question, inputs=question_input, outputs=[answer_output, sources_output])

if __name__ == "__main__":
    demo.launch()