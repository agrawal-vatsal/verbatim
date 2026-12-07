-- Embeddings now come from qwen3-embedding:0.6b in Ollama (1024 dims) instead of
-- OpenAI's text-embedding-3-small (1536). Vectors from the two models can't be mixed,
-- and pgvector can't change the dimension of a column that holds rows, so the existing
-- chunks are removed; run `make ingest` afterwards to rebuild them from the PDFs.
-- Guarded on the column's current dimension, so later re-runs change nothing.
DO $$
BEGIN
    IF (SELECT atttypmod FROM pg_attribute
        WHERE attrelid = 'transcript_chunks'::regclass AND attname = 'embedding') <> 1024 THEN
        TRUNCATE transcript_chunks;
        ALTER TABLE transcript_chunks ALTER COLUMN embedding TYPE vector(1024);
    END IF;
END $$;
