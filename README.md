# DocMind — RAG PDF Chatbot

A Retrieval-Augmented Generation application that lets users
upload PDF documents and ask natural-language questions about
their contents.

The application retrieves relevant sections of the document
using semantic similarity search and passes that context to
an LLM to generate grounded responses.

## Live Demo

https://donatosam-rag-document-qa.hf.space

## Features

- Upload and process PDF documents
- Automatic text extraction and chunking
- Local semantic embeddings using Sentence Transformers
- FAISS vector similarity search
- Configurable retrieval depth (top-k)
- Multiple Groq-hosted LLM options
- Context-grounded responses
- Persistent FAISS indexes
- Chat history
- API connectivity testing
- Deployed application

## Architecture

PDF
 ↓
PyPDF
 ↓
Text Chunking
 ↓
Sentence Transformers
 ↓
FAISS
 ↓
Similarity Retrieval
 ↓
Relevant Context
 ↓
Groq LLM
 ↓
Generated Answer

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| Streamlit | Web UI |
| LangChain | RAG orchestration |
| PyPDF | PDF text extraction |
| Sentence Transformers | Local embeddings |
| FAISS | Vector similarity search |
| Groq | LLM inference |

## How It Works

1. User uploads a PDF.
2. The PDF is parsed into text.
3. Text is split into overlapping chunks.
4. Each chunk is converted into an embedding.
5. Embeddings are stored in a FAISS index.
6. User submits a question.
7. The question is matched against the indexed chunks.
8. The most relevant chunks are retrieved.
9. Retrieved context is passed to the LLM.
10. The application returns a document-grounded answer.

## Running Locally

...

## Deployment

...

## Project Structure

...
