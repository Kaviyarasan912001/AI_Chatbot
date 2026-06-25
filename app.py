import gradio as gr
from src.load_pdf import load_and_chunk
# from load_pdf import load_and_chunk
from src.vectorstore import create_vectorstore, load_vectorstore
from src.rag_chain import build_rag_chain
import os

# --- Step 1: Index your PDF (run once) ---
PDF_PATH = "JavaDocu.pdf"   # put your PDF here

if not os.path.exists("./chroma_db"):
    print("Indexing PDF for the first time...")
    chunks = load_and_chunk(PDF_PATH)
    vectorstore = create_vectorstore(chunks)
else:
    print("Loading existing index...")
    vectorstore = load_vectorstore()

chain = build_rag_chain(vectorstore)

# --- Step 2: Chat function ---
def ask(question, history):
    result = chain(question)
    return result

# --- Step 3: Launch the UI ---
demo = gr.ChatInterface(
    fn=ask,
    title="CHAT WITH AI",
    description="Ask any question about your document."
)

demo.launch()