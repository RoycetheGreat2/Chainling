# Chainling

A document Q&A app. Upload PDFs, Word docs, or text files, then ask questions about them in a chat interface. The AI answers using only the content from your uploaded documents and cites where it found the information.

Built with a FastAPI backend, a React frontend (single HTML file), and Groq's Llama 3.3 70B for the chat model. Documents are indexed using local HuggingFace embeddings and stored in ChromaDB.

![Screenshot 1](ss1.png)
![Screenshot 2](ss2.png)

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/RoycetheGreat2/Chainling.git
cd Chainling
```

### 2. Install Python dependencies

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

### 3. Set up environment variables

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_google_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

- **GOOGLE_API_KEY** — Used for document embeddings (Google Generative AI). Get one from [Google AI Studio](https://aistudio.google.com/apikey).
- **GROQ_API_KEY** — Used for the chat LLM (Llama 3.3 70B via Groq). Get one from [Groq Console](https://console.groq.com/keys).

## Running

You need two terminals — one for the backend, one for the frontend.

**Terminal 1 — Backend:**

```bash
cd backend
uvicorn main:app --reload
```

This starts the API server at `http://localhost:8000`.

**Terminal 2 — Frontend:**

```bash
python -m http.server 8080
```

Then open `http://localhost:8080` in your browser.

> Don't open `index.html` directly as a file — the browser will block the external scripts.

## Usage

1. Click **"+ New Group"** in the sidebar to create a document group.
2. Upload PDF, DOCX, or TXT files to the group. Wait for the status to show "Indexed".
3. Click **"+ New Chat"** under the group to start a conversation.
4. Ask questions about your documents. The AI will answer using only the uploaded files and show which document and page it pulled from.

The app classifies each message:
- **Questions** (e.g., "What are the key terms?") → searches your documents and answers with sources.
- **Statements** (e.g., "Thanks", "I am Kylla") → responds conversationally without searching documents.
- **Conversation-based questions** (e.g., "What is my name?" after you said "I am Kylla") → answers from chat history without searching documents.

## Project Structure

```
Chainling/
├── .env                  # API keys (not committed)
├── requirements.txt      # Python dependencies
├── index.html            # Frontend (React, single file)
├── README.md
└── backend/
    ├── main.py           # FastAPI server, routes, in-memory data
    ├── document_loader.py # PDF/DOCX/TXT parsing, chunking, ChromaDB indexing
    ├── llm.py            # Intent classification, history check, RAG chain
    ├── uploads/          # Uploaded files (created at runtime)
    └── chroma_data/      # Vector database storage (created at runtime)
```
