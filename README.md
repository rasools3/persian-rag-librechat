# README — Persian RAG Pipeline (LibreChat)

## Goal
Build a Persian question-answering assistant that retrieves relevant chunks from a multi-source knowledge base and generates short answers with `gpt-4o-mini`.

## Sources
- **"Linux and Life" book** (by Jadi) — scanned PDF, OCR'd with pytesseract → 195 pages
- **linuxbook.ir** — web version of the book 
- **Persian Wikipedia** — 6 articles (Stallman, Torvalds, Linux, GNU, FSF, Free Software)
- **stallman.org archive** — 144 HTML files after filtering

Total: 346 documents → **2,980 chunks**

## What It Does
1. **Load PDF** via Persian OCR, cached in `pdf_docs.pkl`
2. **Clean text** (`clean_ocr` + `drop_noise`): strip invisible chars, normalize ي/ك, drop Latin/numeric noise lines
3. **Remove TOC pages** and short pages (<30 chars)
4. **Load web / Wikipedia / HTML** sources, each with its own cleanup
5. **Chunk** with `RecursiveCharacterTextSplitter` (1000/200)
6. **Embed** with `text-embedding-3-small` (MetisAI) → store in **Chroma**
7. **Retrieve** using MMR (`k=10`)
8. **RAG chain**: retriever → prompt (answer ≤4 words) → LLM → answer
9. **16 evaluation questions fro example**, answers stored in `answerN`

## Requirements
```bash
pip install langchain-community langchain-openai langchain-chroma \
            pypdfium2 pymupdf pytesseract beautifulsoup4 wikipedia
```
+ Tesseract OCR with `fas` language pack

## 🔑 Using Your Own API Key

**API Key:** Replace the hard-coded key in the two cells (`OpenAIEmbeddings` and `ChatOpenAI`) with your own API key and your own base API URL.
**Test:** After setting them, run `rag_chain.invoke("your question")` or try the 16 sample questions to verify the model end-to-end.
**Security:** Never commit a real key — load it from an environment variable and revoke any exposed key immediately.




