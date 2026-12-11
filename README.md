# RAG with Weaviate: vector, hybrid search and reranking

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarnagy122/weaviate-rag-hybrid-search/blob/main/notebooks/weaviate_rag.ipynb)

Step-by-step RAG pipeline over a PDF using **Weaviate Cloud** as the vector database.
Embeddings are computed locally (`all-MiniLM-L6-v2`, 384 dimensions) and stored as *self-provided vectors*.

## Pipeline

```mermaid
flowchart LR
    P[PDF] --> L[PyPDFLoader] --> C[Chunking<br/>1000 / 200] --> E[MiniLM embeddings]
    E --> W[(Weaviate<br/>rag_collection)]
    Q[Question] --> H[Hybrid search<br/>alpha = 0.7]
    W --> H --> R[Cross-encoder rerank] --> G[Groq LLM] --> A[Answer]
```

## What is covered

1. Connect to Weaviate Cloud and create a collection (`content`, `source`, `page`).
2. Embed text with `sentence-transformers/all-MiniLM-L6-v2` (normalised vectors).
3. Load a PDF, split with `RecursiveCharacterTextSplitter` (chunk 1000, overlap 200), insert chunks with their vectors.
4. Pure vector search with `near_vector` and distance metadata.
5. Prompt + `ChatGroq` answer generation over the retrieved context (LCEL chain).
6. **Hybrid search** (`alpha=0.7`, BM25 + vector inside Weaviate).
7. **Reranking** the top-10 hybrid candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`, answering from the top-5.
8. A local BM25 (`rank_bm25`) scoring experiment over the retrieved candidates.

The example questions (parametric vs non-parametric memory, role of the retriever) target the paper
*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (Lewis et al., [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)).
The PDF is **not** included; download it and upload it when the notebook asks for a file.

## Run it

Create a free Weaviate Cloud cluster, then add these **Colab secrets** and enable notebook access:

| Secret | Used for |
|---|---|
| `WEAVIATE_URL` | Cluster URL |
| `WEAVIATE_API_KEY` | Cluster API key |
| `HF_TOKEN` | Forwarded in the `X-HuggingFace-Api-Key` header |
| `GROQ_API_KEY` | LLM calls |

The one-time setup cells (create collection, upload PDF, chunk, embed, insert) are wrapped in `'''` triple quotes so re-running the notebook does not duplicate data.
**On the first run, remove the quotes from those cells**, run them once, then put the quotes back (or skip them).

## Notes

- The notebook is Colab-first (`google.colab.userdata`, `files.upload`).
- The follow-up repo [`advanced-rag-fusion-reranking`](https://github.com/omarnagy122/advanced-rag-fusion-reranking) reuses the collection created here.
- `requirements.txt` is unpinned; pin it with `pip freeze` after a successful run.
- Model IDs on Groq change over time; update `model=` if needed.

## License

MIT, see [LICENSE](LICENSE).
