
# NEXUS Enterprise AI Assistant

An intelligent enterprise knowledge assistant powered by Retrieval-Augmented Generation (RAG).

## Features

- AI-powered company knowledge assistant
- Retrieval-Augmented Generation (RAG)
- FAISS vector search
- Groq API integration
- GPT-OSS-120B language model
- Multilingual E5 embeddings
- Source document references
- Professional Streamlit interface

## Technology Stack

- Python
- Streamlit
- Groq API
- OpenAI GPT-OSS-120B
- FAISS
- Sentence Transformers
- NumPy

## Project Structure

NEXUS_Enterprise_AI/
|
|-- app.py
|-- requirements.txt
|-- README.md
|
|-- NEXUS_RAG_INDEX/
    |-- index.faiss
    |-- chunks.jsonl
    |-- config.json

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

Set your Groq API key as an environment variable:

```bash
GROQ_API_KEY=your_groq_api_key
```

For Streamlit Cloud, add it under:

App Settings → Secrets

```toml
GROQ_API_KEY = "your_groq_api_key"
```

## Run Application

```bash
streamlit run app.py
```

## AI Architecture

1. User submits a question.
2. The embedding model converts the question into a vector.
3. FAISS retrieves relevant company documents.
4. Groq GPT-OSS-120B generates an answer using retrieved context.
5. The assistant displays the answer and source documents.

## Project Purpose

NEXUS Enterprise AI demonstrates how RAG can make internal company knowledge searchable through an AI-powered chatbot.

## Disclaimer

This project uses fictional demonstration company policies and training data.
