from pathlib import Path

from scripts.ingest_data import get_chunks_from_pdf, parse_metadata
from verbatim.db import Database
from verbatim.llm import embed_documents


def ingest_all_transcripts(directory_path: str) -> None:
    db = Database()
    folder = Path(directory_path)

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        print(f"📁 No PDF files found in {directory_path}")
        return

    print(f"📂 Found {len(pdf_files)} PDFs. Starting ingestion pipeline...")

    total_files_processed = 0
    total_chunks_stored = 0

    for i, pdf_path in enumerate(pdf_files, 1):
        meta = parse_metadata(pdf_path)

        if db.has_transcript_data(meta["company"], meta["fy"], meta["quarter"]):
            print(f"[{i}/{len(pdf_files)}] ⏭️  Skipping: {pdf_path.name} (Data already exists)")
            continue

        print(f"[{i}/{len(pdf_files)}] 🚀 Processing: {pdf_path.name}...")

        try:
            chunks = get_chunks_from_pdf(pdf_path, meta)

            if not chunks:
                print(f"   ⚠️ No text extracted from {pdf_path.name}. Moving on.")
                continue

            texts = [c["content"] for c in chunks]
            print(f"   🧠 Generating {len(texts)} embeddings...")
            embeddings = embed_documents(texts)

            count = db.insert_transcript_chunks(chunks, embeddings)

            total_files_processed += 1
            total_chunks_stored += count
            print(f"   ✅ Stored {count} chunks.")

        except Exception as e:
            print(f"   ❌ Error processing {pdf_path.name}: {str(e)}")

    print("\n" + "=" * 30)
    print("✨ INGESTION SUMMARY")
    print(f"📁 New files added:  {total_files_processed}")
    print(f"📦 Total new chunks: {total_chunks_stored}")
    print("=" * 30)


if __name__ == "__main__":
    ingest_all_transcripts("data/raw/transcripts")
