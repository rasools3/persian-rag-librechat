# Persian RAG-Based Question Answering System

A Persian Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **ChromaDB**, and **OpenAI models**. The system retrieves relevant information from multiple Persian and English knowledge sources and generates concise, context-aware answers using `gpt-4o-mini`.

## Project Overview

The goal of this project is to build a Persian question-answering system that combines information from multiple knowledge sources, processes Persian text, and uses semantic search to retrieve relevant content before generating answers.

## Knowledge Sources

The knowledge base consists of 346 documents collected from four sources:

| Source | Description | Documents |
|---|---|---:|
| Linux and Life | Scanned book by Jadi, processed using Persian OCR | 195 pages |
| linuxbook.ir | Web version of the book | 1 |
| Persian Wikipedia | Articles about Stallman, Torvalds, Linux, GNU, FSF, and Free Software | 6 |
| stallman.org | HTML archive after filtering | 144 |
| **Total** | | **346** |

The documents are processed and divided into **2,980 text chunks** for retrieval.

## RAG Pipeline

The project follows these main stages:

1. **Document Ingestion:** Load PDF, web, Wikipedia, and HTML documents.
2. **OCR Processing:** Extract Persian text from scanned PDF pages using `pytesseract`.
3. **Text Preprocessing:** Normalize Persian characters, remove invisible characters, filter noisy OCR output, and discard irrelevant pages.
4. **Text Chunking:** Split documents using `RecursiveCharacterTextSplitter` with a chunk size of 1,000 and an overlap of 200 characters.
5. **Embedding Generation:** Generate vector embeddings using `text-embedding-3-small` through the MetisAI API.
6. **Vector Storage:** Store document embeddings and metadata in ChromaDB.
7. **Semantic Retrieval:** Retrieve relevant chunks using Maximum Marginal Relevance (MMR), with `k=10`.
8. **Answer Generation:** Pass retrieved context to `gpt-4o-mini` to generate concise Persian answers, limited to four words.

## Evaluation

The pipeline includes 16 sample evaluation questions to test the end-to-end question-answering process.

Each question is passed to the RAG chain, and the generated answers are stored in variables (`answer1`, `answer2`, etc.) for inspection.

## Tech Stack

- **Language:** Python
- **LLM Framework:** LangChain
- **LLM:** GPT-4o-mini
- **Embedding Model:** text-embedding-3-small
- **Vector Database:** ChromaDB
- **OCR:** Tesseract OCR (Persian language pack)
- **Data Processing:** PyMuPDF, PyPDFium2, BeautifulSoup
- **Retrieval:** Maximum Marginal Relevance (MMR)

## Installation

Install the required Python packages:

```bash
pip install langchain-community langchain-openai langchain-chroma pypdfium2 pymupdf pytesseract beautifulsoup4 wikipedia
```

Install Tesseract OCR and make sure the Persian language pack (`fas`) is available.

## API Configuration

The project uses API credentials for both the embedding model and the language model.

For security, configure your API credentials through environment variables rather than hard-coding them in the notebook.

Example:

```python
import os

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
```

Use these credentials when initializing `OpenAIEmbeddings` and `ChatOpenAI`.

**Important:** Never commit API keys or other sensitive credentials to GitHub. If a real API key has been exposed, revoke it immediately.

## Usage

After configuring the API credentials and completing the document processing and vector database setup, run the RAG chain:

```python
response = rag_chain.invoke("لینوکس چیست؟")
print(response)
```

You can also run the 16 sample evaluation questions to test the pipeline.

## Project Structure

The main implementation is provided in the project notebook.

Generated files and cached data include:

- `pdf_docs.pkl` — Cached OCR-extracted PDF documents.
- ChromaDB vector store — Persisted document embeddings and metadata.

---

**Note:** This project focuses on Persian document processing and retrieval, with particular attention to handling OCR noise and building a multi-source knowledge base.
