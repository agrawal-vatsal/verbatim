-- The answerability gate (autotrust-jev in Ollama) runs between reranking and synthesis.
-- answerable_probability is its probability that the reranked chunks can answer the
-- question; NULL means the decision model was unavailable and synthesis ran ungated.
ALTER TABLE query_logs
    ADD COLUMN IF NOT EXISTS answerable_probability FLOAT,
    ADD COLUMN IF NOT EXISTS answerable_time_ms     INT;

COMMENT ON COLUMN query_logs.answerable_probability IS 'P(chunks can answer the question) from the decision model; NULL = gate unavailable';
