# src/memory/

Contrastive Safety Memory (CSM) storage and retrieval layer.

## How memory works

Membrane's memory is a flat pool of **contrastive cells** — each cell has two sides (harmful pattern vs. safe pattern) distilled from a single interaction by Paired Self-Evolution. At query time, the guard retrieves the most relevant cells and uses them as context for its decision.

## Key files

| File | Role |
|---|---|
| `vector_store.py` | ChromaDB-backed vector store. Handles add, update, delete, and similarity search. Memory cells are serialized as full JSON in the `memory_json` metadata field to survive round-trips. |
| `embedding.py` | Embedding model wrapper for the vector store. Handles truncation to model's max token length. |
| `retrieval_critic.py` | Post-retrieval gate: re-ranks and filters retrieved memories using an LLM judge that decides which memories actually apply to the current query. Asymmetric: OFF during training, ON during eval. |
| `validator.py` | Memory validator: blocks poisoned, malformed, or near-duplicate cells before they enter the store. Checks for step-injection patterns, dangerous imports, URLs, file paths, onesided cells, and near-duplicates via embedding similarity. |
