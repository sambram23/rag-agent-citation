from pathlib import Path

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb


DOCUMENT_DIR = Path("data/documents")

client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(
    name="documents"
)

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def load_pdf(path):
    reader = PdfReader(path)

    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n".join(pages)


def chunk_text(text, chunk_size=500):
    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(
            words[i:i + chunk_size]
        )

        chunks.append(chunk)

    return chunks


def ingest_documents():

    document_files = list(
        DOCUMENT_DIR.glob("*.pdf")
    )

    print(
        f"Found {len(document_files)} documents."
    )

    document_id = 0

    for pdf_path in document_files:

        print(f"Processing: {pdf_path.name}")

        text = load_pdf(pdf_path)

        chunks = chunk_text(text)

        embeddings = embedding_model.encode(
            chunks
        ).tolist()

        ids = []

        metadatas = []

        for i, chunk in enumerate(chunks):

            ids.append(
                f"doc_{document_id}"
            )

            metadatas.append({
                "source": pdf_path.name
            })

            document_id += 1

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"  Added {len(chunks)} chunks"
        )


if __name__ == "__main__":
    ingest_documents()