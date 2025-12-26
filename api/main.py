"""
File: main.py
Description:
This is the main entry point of the chatbot application built with FastAPI.
It defines all REST API endpoints that allow:
- Chatting with the hybrid agent (RAG + NL2SQL orchestrated by LangGraph)
- Uploading, indexing, and deleting documents for retrieval
- Listing available documents
- Persisting chat history and logs in the database

Purpose:
The main API server allows external clients (e.g., frontend apps) to interact
with the chatbot system in a structured way. It connects the orchestration logic
(hybrid agent) with document management (Chroma + SQLite) and conversation logging.
"""

import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic_models import QueryInput, QueryResponse, DocumentInfo, DeleteFileRequest
from langchain_utils import get_rag_chain
from db_utils import (
    insert_application_logs,
    get_chat_history,
    get_all_documents,
    insert_document_record,
    delete_document_record
)
from chroma_utils import index_document_to_chroma, delete_doc_from_chroma
from hybrid_utils import graph  # Import the hybrid LangGraph agent
from langchain_core.messages import HumanMessage, AIMessage
import os
import uuid
import logging

# ------------------- APP CONFIGURATION -------------------

# Configure logging (logs are written to app.log)
logging.basicConfig(filename='app.log', level=logging.INFO)

# Create FastAPI application instance
app = FastAPI()


# ------------------- CHAT ENDPOINT -------------------

@app.post("/chat", response_model=QueryResponse)
def chat(query_input: QueryInput):
    """
    Main chat endpoint.
    - Accepts a QueryInput containing: question, session_id, model
    - Retrieves conversation history from DB
    - Converts history into LangChain message objects
    - Runs the hybrid agent graph (RAG + NL2SQL)
    - Logs the interaction into DB
    - Returns the AI response, session_id, and model used
    """
    session_id = query_input.session_id
    logging.info(f"Session ID: {session_id}, User Query: {query_input.question}, Model: {query_input.model.value}")

    # If no session exists, create a new one
    if not session_id:
        session_id = str(uuid.uuid4())

    # Retrieve previous conversation history from DB
    chat_history = get_chat_history(session_id)

    # Convert history into LangChain message objects
    messages = []
    for msg in chat_history:
        if msg["role"] == "human":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "ai":
            messages.append(AIMessage(content=msg["content"]))

    # Add the new user query
    messages.append(HumanMessage(content=query_input.question))

    # Run the hybrid agent graph
    response = graph.invoke({"messages": messages})

    # Extract the last AI response
    answer = response["messages"][-1].content

    # Save interaction logs to DB
    insert_application_logs(session_id, query_input.question, answer, query_input.model.value)
    logging.info(f"Session ID: {session_id}, AI Response: {answer}")

    return QueryResponse(answer=answer, session_id=session_id, model=query_input.model)


# ------------------- DOCUMENT UPLOAD ENDPOINT -------------------

@app.post("/upload-doc")
def upload_and_index_document(file: UploadFile = File(...)):
    """
    Endpoint for uploading and indexing documents.
    - Accepts PDF, DOCX, or HTML files
    - Saves file temporarily, then indexes it into Chroma
    - Records document metadata in SQLite
    - Returns file_id and success message
    """
    allowed_extensions = ['.pdf', '.docx', '.html']
    file_extension = os.path.splitext(file.filename)[1].lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed types are: {', '.join(allowed_extensions)}"
        )

    temp_file_path = f"temp_{file.filename}"

    try:
        # Save uploaded file temporarily
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Insert document metadata into DB
        file_id = insert_document_record(file.filename)

        # Index the document in Chroma
        success = index_document_to_chroma(temp_file_path, file_id)

        if success:
            return {
                "message": f"File {file.filename} has been successfully uploaded and indexed.",
                "file_id": file_id
            }
        else:
            delete_document_record(file_id)
            raise HTTPException(status_code=500, detail=f"Failed to index {file.filename}.")
    finally:
        # Clean up temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


# ------------------- DOCUMENT LIST ENDPOINT -------------------

@app.get("/list-docs", response_model=list[DocumentInfo])
def list_documents():
    """
    Endpoint for listing all uploaded documents.
    - Retrieves document metadata from DB
    - Returns a list of DocumentInfo objects
    """
    return get_all_documents()


# ------------------- DOCUMENT DELETE ENDPOINT -------------------

@app.post("/delete-doc")
def delete_document(request: DeleteFileRequest):
    """
    Endpoint for deleting a document.
    - Deletes document chunks from Chroma
    - Removes corresponding record from SQLite
    - Returns success or error message
    """
    # Delete from Chroma
    chroma_delete_success = delete_doc_from_chroma(request.file_id)

    if chroma_delete_success:
        # Delete metadata from DB if Chroma deletion was successful
        db_delete_success = delete_document_record(request.file_id)
        if db_delete_success:
            return {"message": f"Successfully deleted document with file_id {request.file_id} from the system."}
        else:
            return {"error": f"Deleted from Chroma but failed to delete document with file_id {request.file_id} from the database."}
    else:
        return {"error": f"Failed to delete document with file_id {request.file_id} from Chroma."}
