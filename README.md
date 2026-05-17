# Conversational Hybrid RAG Pipeline

Production-style conversational RAG pipeline that combines dense and sparse retrieval, hybrid search, reranking, and grounded generation using Groq LLMs. It is designed to show how modern retrieval systems go beyond simple vector search.

## Highlights

- Dense retrieval with FAISS and Sentence Transformers
- Sparse retrieval with BM25
- Hybrid merge for better recall
- Cross-encoder reranking with `jinaai/jina-reranker-v1-tiny-en`
- HyDE query expansion
- Conversational query rewriting
- Memory-aware retrieval
- Grounded generation with Groq LLMs

## Architecture (Flow)

```text
User Query
  -> Conversation History
  -> Standalone Query Rewriting
  -> (Optional) HyDE Expansion
  -> Query Embedding
  -> FAISS Dense Retrieval
  -> BM25 Sparse Retrieval
  -> Hybrid Merge
  -> Cross-Encoder Reranking
  -> Top-K Context Selection
  -> Groq LLM Generation
  -> Conversation Memory Update
```

## Tech Stack

- Retrieval: FAISS, BM25
- Embeddings: Sentence Transformers (`all-MiniLM-L6-v2`)
- Reranking: CrossEncoder (`jinaai/jina-reranker-v1-tiny-en`)
- LLM: Groq API (Llama 3.3 70B Versatile)
- Frameworks: LangChain, NumPy

## Project Structure

```text
RagPipeline
|-- loading()
|   |-- document loading
|   |-- chunking
|   |-- embeddings
|   |-- FAISS indexing
|   `-- BM25 indexing
|
|-- query_embedding()
|-- regenerate_query()
|   `-- conversational query rewriting
|-- hyde_retriving()
|   `-- HyDE generation
|-- search_index()
|   `-- hybrid retrieval
|-- reranking_content()
|   `-- cross-encoder reranking
|-- retrieval()
|   `-- grounded answer generation
`-- run()
    `-- full conversational RAG orchestration
```

## Installation

```bash
pip install -r requirements.txt

```

## Configure Groq API Key

Option 1: Colab

```python
from google.colab import userdata
userdata.get("GROQ_API_KEY")
```

Option 2: Environment variable

```bash
export GROQ_API_KEY="your_api_key"
```

```powershell
$env:GROQ_API_KEY = "your_api_key"
```

## Usage

1. Place your `.txt` documents in the project directory.
2. Run the pipeline:

```python
obj = RagPipeline()
obj.loading()

while True:
    query = input("Enter Query: ")
    if query == "exit":
        break
    obj.run(query)
```

## What This Demo Covers

- Multi-turn conversational retrieval
- Query rewriting and HyDE expansion
- Hybrid semantic + lexical retrieval
- Cross-encoder reranking
- Memory-aware grounded generation

## Future Improvements

- Persistent vector storage
- Qdrant or Pinecone integration
- RAG evaluation with Ragas
- Metadata filtering
- Streaming responses
- Multimodal and agentic RAG
- LangGraph workflows
- Long-term memory and context compression

## Learning Outcomes

- Retrieval-Augmented Generation (RAG) systems
- Vector databases and hybrid search
- Conversational query transformation
- Reranking and evaluation
- LLM orchestration and grounding

## References

- FAISS
- Sentence Transformers
- LangChain
- Groq
- Ragas

## Author

Rishi 