"""
main.py — FastAPI server for Chainling.

Provides REST endpoints for group CRUD, document upload/indexing,
chat CRUD, and message handling with LangChain RAG responses.
All data is stored in-memory (resets on server restart).
"""

import os
import uuid
import shutil
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Load env before importing our modules (they need GOOGLE_API_KEY)
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from document_loader import (
    load_and_index_document,
    delete_document_vectors,
    delete_group_vectors,
    UPLOAD_BASE_DIR,
)
from llm import query_documents


app = FastAPI(title="Chainling API", version="1.0.0")

# Allow the frontend (opened as a file or from any origin during dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# In-memory data stores
# ---------------------------------------------------------------------------

groups_db: dict = {}       # group_id -> group dict
documents_db: dict = {}    # doc_id -> document dict
chats_db: dict = {}        # chat_id -> chat dict
messages_db: dict = {}     # msg_id -> message dict


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class GroupCreate(BaseModel):
    name: str
    description: Optional[str] = ""

class ChatCreate(BaseModel):
    name: Optional[str] = None

class ChatRename(BaseModel):
    name: str

class MessageCreate(BaseModel):
    content: str


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Group endpoints
# ---------------------------------------------------------------------------

@app.get("/groups")
def list_groups():
    """List all groups with document and chat counts."""
    result = []
    for g in groups_db.values():
        doc_count = sum(1 for d in documents_db.values() if d["group_id"] == g["id"])
        chat_count = sum(1 for c in chats_db.values() if c["group_id"] == g["id"])
        result.append({**g, "doc_count": doc_count, "chat_count": chat_count})
    # Sort by created_at descending
    result.sort(key=lambda x: x["created_at"], reverse=True)
    return result


@app.post("/groups")
def create_group(body: GroupCreate):
    """Create a new group."""
    group_id = str(uuid.uuid4())
    group = {
        "id": group_id,
        "name": body.name,
        "description": body.description or "",
        "created_at": now_iso(),
    }
    groups_db[group_id] = group
    return {**group, "doc_count": 0, "chat_count": 0}


@app.delete("/groups/{group_id}")
def delete_group(group_id: str):
    """Delete a group and all its documents, chats, messages, and vectors."""
    if group_id not in groups_db:
        raise HTTPException(status_code=404, detail="Group not found")

    # Delete all documents in this group
    doc_ids = [d["id"] for d in documents_db.values() if d["group_id"] == group_id]
    for doc_id in doc_ids:
        del documents_db[doc_id]

    # Delete all chats and their messages
    chat_ids = [c["id"] for c in chats_db.values() if c["group_id"] == group_id]
    for chat_id in chat_ids:
        msg_ids = [m["id"] for m in messages_db.values() if m["chat_id"] == chat_id]
        for msg_id in msg_ids:
            del messages_db[msg_id]
        del chats_db[chat_id]

    # Delete uploaded files
    upload_dir = os.path.join(UPLOAD_BASE_DIR, group_id)
    if os.path.exists(upload_dir):
        shutil.rmtree(upload_dir)

    # Delete vectors
    delete_group_vectors(group_id)

    del groups_db[group_id]
    return {"ok": True}


# ---------------------------------------------------------------------------
# Document endpoints
# ---------------------------------------------------------------------------

@app.get("/groups/{group_id}/documents")
def list_documents(group_id: str):
    """List all documents in a group."""
    if group_id not in groups_db:
        raise HTTPException(status_code=404, detail="Group not found")
    docs = [d for d in documents_db.values() if d["group_id"] == group_id]
    docs.sort(key=lambda x: x["uploaded_at"], reverse=True)
    return docs


def _index_document_task(doc_id: str, file_path: str, group_id: str, doc_name: str):
    """Background task to index a document after upload."""
    success = load_and_index_document(file_path, group_id, doc_id, doc_name)
    if doc_id in documents_db:
        documents_db[doc_id]["status"] = "Indexed" if success else "Error"


@app.post("/groups/{group_id}/documents")
async def upload_documents(
    group_id: str,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
):
    """Upload one or more files to a group. Indexing happens in the background."""
    if group_id not in groups_db:
        raise HTTPException(status_code=404, detail="Group not found")

    upload_dir = os.path.join(UPLOAD_BASE_DIR, group_id)
    os.makedirs(upload_dir, exist_ok=True)

    uploaded = []
    for file in files:
        doc_id = str(uuid.uuid4())
        ext = os.path.splitext(file.filename)[1].lower()

        if ext not in (".pdf", ".docx", ".txt"):
            continue  # skip unsupported files silently

        file_path = os.path.join(upload_dir, f"{doc_id}{ext}")

        # Save file to disk
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        # Determine human-readable size
        size_bytes = len(content)
        if size_bytes < 1024:
            size_str = f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            size_str = f"{size_bytes / 1024:.1f} KB"
        else:
            size_str = f"{size_bytes / (1024 * 1024):.1f} MB"

        doc = {
            "id": doc_id,
            "group_id": group_id,
            "name": file.filename,
            "size": size_str,
            "type": ext.lstrip("."),
            "status": "Processing",
            "uploaded_at": now_iso(),
            "file_path": file_path,
        }
        documents_db[doc_id] = doc
        uploaded.append(doc)

        # Index in background
        background_tasks.add_task(
            _index_document_task, doc_id, file_path, group_id, file.filename
        )

    return uploaded


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    """Delete a document and its vectors."""
    if doc_id not in documents_db:
        raise HTTPException(status_code=404, detail="Document not found")

    doc = documents_db[doc_id]

    # Delete file from disk
    if os.path.exists(doc.get("file_path", "")):
        os.remove(doc["file_path"])

    # Delete vectors
    delete_document_vectors(doc["group_id"], doc_id)

    del documents_db[doc_id]
    return {"ok": True}


# ---------------------------------------------------------------------------
# Chat endpoints
# ---------------------------------------------------------------------------

@app.get("/groups/{group_id}/chats")
def list_chats(group_id: str):
    """List all chats in a group."""
    if group_id not in groups_db:
        raise HTTPException(status_code=404, detail="Group not found")
    chats = [c for c in chats_db.values() if c["group_id"] == group_id]
    chats.sort(key=lambda x: x["created_at"], reverse=True)
    return chats


@app.post("/groups/{group_id}/chats")
def create_chat(group_id: str, body: ChatCreate = None):
    """Create a new chat session in a group."""
    if group_id not in groups_db:
        raise HTTPException(status_code=404, detail="Group not found")

    chat_id = str(uuid.uuid4())
    # Auto-generate name if not provided
    existing_count = sum(1 for c in chats_db.values() if c["group_id"] == group_id)
    name = (body.name if body and body.name else f"Chat {existing_count + 1}")

    chat = {
        "id": chat_id,
        "group_id": group_id,
        "name": name,
        "created_at": now_iso(),
    }
    chats_db[chat_id] = chat
    return chat


@app.put("/chats/{chat_id}")
def rename_chat(chat_id: str, body: ChatRename):
    """Rename a chat."""
    if chat_id not in chats_db:
        raise HTTPException(status_code=404, detail="Chat not found")
    chats_db[chat_id]["name"] = body.name
    return chats_db[chat_id]


@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: str):
    """Delete a chat and all its messages."""
    if chat_id not in chats_db:
        raise HTTPException(status_code=404, detail="Chat not found")

    # Delete all messages
    msg_ids = [m["id"] for m in messages_db.values() if m["chat_id"] == chat_id]
    for msg_id in msg_ids:
        del messages_db[msg_id]

    del chats_db[chat_id]
    return {"ok": True}


# ---------------------------------------------------------------------------
# Message endpoints
# ---------------------------------------------------------------------------

@app.get("/chats/{chat_id}/messages")
def list_messages(chat_id: str):
    """Get all messages in a chat, in chronological order."""
    if chat_id not in chats_db:
        raise HTTPException(status_code=404, detail="Chat not found")
    msgs = [m for m in messages_db.values() if m["chat_id"] == chat_id]
    msgs.sort(key=lambda x: x["created_at"])
    return msgs


@app.post("/chats/{chat_id}/messages")
def send_message(chat_id: str, body: MessageCreate):
    """
    Send a user message and get an AI response.
    Both messages are persisted and returned.
    """
    if chat_id not in chats_db:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat = chats_db[chat_id]
    group_id = chat["group_id"]

    # Save user message
    user_msg_id = str(uuid.uuid4())
    user_msg = {
        "id": user_msg_id,
        "chat_id": chat_id,
        "role": "user",
        "content": body.content,
        "sources": [],
        "created_at": now_iso(),
    }
    messages_db[user_msg_id] = user_msg

    # Build chat history for context
    history = [m for m in messages_db.values() if m["chat_id"] == chat_id]
    history.sort(key=lambda x: x["created_at"])

    # Query LangChain RAG (scoped to this group's documents)
    result = query_documents(group_id, body.content, history)

    # Save AI response
    ai_msg_id = str(uuid.uuid4())
    ai_msg = {
        "id": ai_msg_id,
        "chat_id": chat_id,
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "created_at": now_iso(),
    }
    messages_db[ai_msg_id] = ai_msg

    return {"user_message": user_msg, "ai_message": ai_msg}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "groups": len(groups_db), "documents": len(documents_db)}
