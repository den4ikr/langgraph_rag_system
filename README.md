# RAG with LangGraph

A Retrieval-Augmented Generation (RAG) application built with **LangGraph**, **LangChain**, **OpenAI** and **ChromaDB**.

The project implements a basic RAG pipeline that retrieves relevant documents from a vector database and uses their content as context for generating answers with an LLM.

Unlike a traditional linear LangChain chain, this implementation uses LangGraph to define the workflow through nodes, edges, and a shared state.

## Overview

The application allows users to ask questions about Budapest attractions. Instead of relying exclusively on the LLM's internal knowledge, the system retrieves relevant information from a ChromaDB vector store and uses it to generate context-grounded responses.

### Workflow

```text
              User Question
                    |
                    v
             START
                    |
                    v
             Retriever Node
                    |
          +---------+---------+
          |                   |
          v                   v
      Documents             Sources
          |
          v
               LLM Node
          |
          v
       Prompt Template
          |
          v
       OpenAI LLM
          |
          v
         END
          |
          v
      Final Answer
```

## Tech Stack

- **Python** – Main programming language.
- **LangGraph** – Graph-based workflow orchestration.
- **LangChain** – LLM integration, prompt templates and document retrieval.
- **OpenAI GPT-4o-mini** – Answer generation.
- **OpenAI text-embedding-3-small** – Text embeddings.
- **ChromaDB** – Vector database for document storage and similarity search.

## Key Features

- **Vector Search:** Retrieves relevant documents using similarity search.
- **Context-Aware Generation:** Uses retrieved documents as context for LLM responses.
- **State Management:** Passes messages, retrieved documents and source metadata between graph nodes.
- **Source Tracking:** Extracts and exposes document sources associated with retrieved results.
- **Graph-Based Architecture:** Separates retrieval and answer generation into independent nodes connected through LangGraph.

## How It Works

1. **User Input:** The user submits a question.
2. **Document Retrieval:** The Retriever node searches the ChromaDB vector store for the most relevant documents.
3. **Source Extraction:** Metadata from retrieved documents is collected to identify their sources.
4. **Context Construction:** Retrieved document content is combined and passed into the prompt template.
5. **Answer Generation:** The LLM receives the question and retrieved context and generates an answer.
6. **Final Output:** The graph returns the generated answer together with retrieved documents and source information.

## Project Structure

```text
.
├── main.py
├── travel_db/
├── .env
├── .gitignore
└── requirements.txt
```

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

### 5. Run the application

```bash
python main.py
```

## Future Improvements

- Integrate **TruLens** for RAG evaluation.
- Evaluate retrieval quality and generated answer quality.
- Introduce evaluation datasets and performance metrics.
- Explore more advanced LangGraph workflows and conditional routing.

## Learning Objectives

This project is part of my practical exploration of LLM application development, focusing on:

- Retrieval-Augmented Generation (RAG).
- LangChain and LangGraph.
- Vector databases and semantic search.
- Prompt engineering and context construction.
- Graph-based orchestration and state management.
- LLM application evaluation.

---

**Status:** RAG implementation completed. Evaluation with TruLens is the next development step.
