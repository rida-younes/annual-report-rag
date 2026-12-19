"""Read the annual report, split it into chunks, embed them and store them in Chroma."""
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PDF_PATH = Path("data/hermes_2025.pdf")
DB_PATH = "chroma_db"
COLLECTION = "hermes_2025"
EMBED_MODEL = "all-MiniLM-L6-v2"


def extract_pages(pdf_path):
    """Return a list of (page_number, text) for every page with text."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def chunk_text(text, size=800, overlap=150):
    """Split text into overlapping windows of about `size` characters."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_chunks(pages):
    """Chunk each page and remember which page every chunk came from."""
    records = []
    for page_num, text in pages:
        for j, chunk in enumerate(chunk_text(text)):
            records.append({"id": f"p{page_num}-c{j}", "text": chunk, "page": page_num})
    return records


def main():
    pages = extract_pages(PDF_PATH)
    print(f"Extracted {len(pages)} pages")
    records = build_chunks(pages)
    print(f"Built {len(records)} chunks")

    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode([r["text"] for r in records], show_progress_bar=True)

    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[r["id"] for r in records],
        documents=[r["text"] for r in records],
        embeddings=embeddings.tolist(),
        metadatas=[{"page": r["page"]} for r in records],
    )
    print(f"Stored {collection.count()} chunks in {DB_PATH}/")


if __name__ == "__main__":
    main()