from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk(pdf_path):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # each chunk = ~500 characters
        chunk_overlap=50     # chunks overlap by 50 chars so no info is lost at edges
    )
    chunks = splitter.split_documents(pages)
    print(f"Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks