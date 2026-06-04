"""
llm.py — LangChain RAG chain for document Q&A.

Builds a RetrievalQA chain scoped to a specific group's vector store,
ensuring chat queries only retrieve from that group's documents.

Includes intent classification: questions trigger RAG retrieval,
while statements are handled conversationally without retrieval.
"""

import os

from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from document_loader import get_vectorstore


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

# RAG prompt for question-answering with document context
QA_PROMPT_TEMPLATE = """You are Chainling, an AI legal document assistant. Use the following pieces of context from the user's uploaded documents to answer their question. 

If the answer is found in the documents, provide a clear, detailed response. Always reference which document and section/page the information comes from.

If the answer is NOT found in the provided context, say so clearly — do not make up information.

Context from documents:
{context}

Question: {question}

Answer:"""

QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)

# Conversational prompt for statements (no RAG retrieval)
CONVERSATIONAL_PROMPT_TEMPLATE = """You are Chainling, an AI legal document assistant. The user has made a statement or conversational remark (not a question requiring document lookup).

Respond naturally and helpfully. You may acknowledge what they said, ask clarifying questions, or offer guidance. Keep your tone professional yet friendly.

Conversation history:
{history}

User: {input}

Response:"""

CONVERSATIONAL_PROMPT = PromptTemplate(
    template=CONVERSATIONAL_PROMPT_TEMPLATE,
    input_variables=["history", "input"],
)

# Classification prompt
CLASSIFY_PROMPT = """Classify the following user input as either QUESTION or STATEMENT.

Rules:
- QUESTION: The input is seeking information, asking something, or requesting an action on documents. Includes direct questions, implicit questions, and commands like "summarize", "find", "list", "explain", "tell me about", "what is", "who is", "how does", etc.
- STATEMENT: The input is providing information, context, or making a conversational remark that does NOT require looking up documents. This includes:
  - Greetings: "hi", "hello", "hey"
  - Identity statements: "I am X", "My name is X", "I'm a lawyer"
  - Acknowledgements: "thanks", "ok", "got it", "I see", "that makes sense"
  - Affirmations/negations: "yes", "no", "correct", "exactly"
  - Context-setting: "I uploaded a new file", "I work at X company"

Important: "I am X" and "My name is X" are always STATEMENT, never QUESTION.

Respond with exactly one word: QUESTION or STATEMENT

User input: {input}

Classification:"""

CLASSIFY_PROMPT_TPL = PromptTemplate(
    template=CLASSIFY_PROMPT,
    input_variables=["input"],
)

# Conversation-history check prompt
HISTORY_CHECK_PROMPT = """You are Chainling, an AI assistant. The user has asked a question. Determine if this question can be fully answered using ONLY the conversation history below.

Conversation history:
{history}

User question: {question}

Rules:
- If the conversation history contains enough information to answer the question confidently (e.g., the user previously stated their name, preferences, or other facts), respond with: ANSWERABLE: <your answer>
- If the conversation history does NOT contain enough information to answer the question, respond with exactly: NOT_ANSWERABLE
- Do NOT guess or make up information. Only use what is explicitly stated in the conversation history.

Response:"""

HISTORY_CHECK_PROMPT_TPL = PromptTemplate(
    template=HISTORY_CHECK_PROMPT,
    input_variables=["history", "question"],
)


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def get_llm() -> ChatGroq:
    """Get the LLM instance."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.4,
    )


# ---------------------------------------------------------------------------
# Intent Classification
# ---------------------------------------------------------------------------

def classify_input(user_input: str) -> str:
    """
    Classify user input as 'QUESTION' or 'STATEMENT' using the LLM.

    Returns 'QUESTION' or 'STATEMENT'.
    """
    try:
        llm = get_llm()
        prompt_text = CLASSIFY_PROMPT_TPL.format(input=user_input)
        response = llm.invoke([HumanMessage(content=prompt_text)])
        classification = response.content.strip().upper()

        if "QUESTION" in classification:
            return "QUESTION"
        return "STATEMENT"
    except Exception as e:
        print(f"Error classifying input, defaulting to QUESTION: {e}")
        # Default to QUESTION so we don't accidentally skip retrieval
        return "QUESTION"


# ---------------------------------------------------------------------------
# Conversational Response (no retrieval)
# ---------------------------------------------------------------------------

def _respond_conversationally(user_input: str, chat_history: list = None) -> dict:
    """Generate a conversational response without RAG retrieval."""
    try:
        llm = get_llm()

        # Build a brief history string from the last few messages
        history_str = ""
        if chat_history:
            recent = chat_history[-6:]  # last 6 messages for context
            for msg in recent:
                role = "User" if msg.get("role") == "user" else "Chainling"
                history_str += f"{role}: {msg.get('content', '')}\n"

        prompt_text = CONVERSATIONAL_PROMPT.format(
            history=history_str or "(no prior messages)",
            input=user_input,
        )
        response = llm.invoke([HumanMessage(content=prompt_text)])

        return {
            "answer": response.content,
            "sources": [],
        }
    except Exception as e:
        print(f"Error in conversational response: {e}")
        return {
            "answer": f"An error occurred: {str(e)}",
            "sources": [],
        }


# ---------------------------------------------------------------------------
# Conversation History Check
# ---------------------------------------------------------------------------

def _check_history_for_answer(question: str, chat_history: list = None) -> dict | None:
    """
    Check if the question can be answered from conversation history alone.

    Returns a response dict if answerable, or None if RAG is needed.
    """
    if not chat_history or len(chat_history) < 2:
        return None

    try:
        llm = get_llm()

        # Build history string from recent messages
        history_str = ""
        recent = chat_history[-10:]  # last 10 messages for context
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Chainling"
            history_str += f"{role}: {msg.get('content', '')}\n"

        prompt_text = HISTORY_CHECK_PROMPT_TPL.format(
            history=history_str,
            question=question,
        )
        response = llm.invoke([HumanMessage(content=prompt_text)])
        result = response.content.strip()

        if result.startswith("ANSWERABLE:"):
            answer = result[len("ANSWERABLE:"):].strip()
            print(f"[history] Answered from conversation history")
            return {
                "answer": answer,
                "sources": [],
            }

        print(f"[history] Not answerable from history, falling through to RAG")
        return None

    except Exception as e:
        print(f"Error checking history, falling through to RAG: {e}")
        return None


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def query_documents(group_id: str, question: str, chat_history: list = None) -> dict:
    """
    Handle a user message in a group chat.

    Pipeline:
    1. Classify the input as QUESTION or STATEMENT.
    2. STATEMENT → respond conversationally (no retrieval).
    3. QUESTION → first check if answerable from conversation history.
    4. If history has the answer → return it (no retrieval).
    5. Otherwise → full RAG retrieval against the group's documents.

    Args:
        group_id: The group whose documents to search
        question: The user's message
        chat_history: Previous messages for context (optional)

    Returns:
        dict with 'answer' (str) and 'sources' (list of {document_name, page_or_section})
    """
    # Step 1: Classify the user's input
    intent = classify_input(question)
    print(f"[classify] \"{question[:60]}\" → {intent}")

    # Step 2: If it's a statement, respond conversationally
    if intent == "STATEMENT":
        return _respond_conversationally(question, chat_history)

    # Step 3: Check if the question can be answered from conversation history
    history_answer = _check_history_for_answer(question, chat_history)
    if history_answer is not None:
        return history_answer

    # Step 4: Otherwise, do full RAG retrieval
    try:
        vectorstore = get_vectorstore(group_id)
        
        # Check if the collection has any documents
        collection = vectorstore._collection
        if collection.count() == 0:
            return {
                "answer": "There are no documents indexed in this group yet. Please upload some documents first, then ask your question.",
                "sources": [],
            }
        
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )

        llm = get_llm()

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": QA_PROMPT},
        )

        result = qa_chain.invoke({"query": question})

        # Extract unique sources for citation chips
        seen_sources = set()
        sources = []
        for doc in result.get("source_documents", []):
            doc_name = doc.metadata.get("document_name", "Unknown")
            page_section = doc.metadata.get("page_or_section", "")
            key = f"{doc_name}:{page_section}"
            if key not in seen_sources:
                seen_sources.add(key)
                sources.append({
                    "document_name": doc_name,
                    "page_or_section": page_section,
                })

        return {
            "answer": result.get("result", "I couldn't generate a response."),
            "sources": sources,
        }

    except Exception as e:
        print(f"Error querying documents: {e}")
        return {
            "answer": f"An error occurred while processing your question: {str(e)}",
            "sources": [],
        }
