"""
File: api_utils.py
Description:
This file contains utility functions for the frontend (Streamlit) that interact with
the backend FastAPI server. It abstracts all HTTP requests so that the Streamlit
UI only needs to call these functions without worrying about request details.

Purpose:
- Handle communication between the frontend (Streamlit) and backend (FastAPI).
- Provide reusable methods for:
  * Chatting with the AI agent
  * Uploading documents
  * Listing indexed documents
  * Deleting documents
  * Fetching chat history

This modular design makes the frontend cleaner and easier to maintain.
"""

import requests
import streamlit as st

# ------------------- CHAT FUNCTION -------------------

def get_api_response(question, session_id, model):
    """
    Sends a user query to the backend /chat endpoint.

    Args:
        question (str): The user's question or message.
        session_id (str): Unique session ID to maintain conversation context.
        model (str): The model to use (e.g., Google Gemini).

    Returns:
        dict | None: JSON response with AI answer, session_id, and model,
                     or None if an error occurred.
    """
    headers = {
        'accept': 'application/json',
        'Content-Type': 'application/json'
    }
    data = {
        "question": question,
        "model": model
    }
    if session_id:
        data["session_id"] = session_id

    try:
        response = requests.post("http://localhost:8000/chat", headers=headers, json=data)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API request failed with status code {response.status_code}: {response.text}")
            return None
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        return None


# ------------------- DOCUMENT UPLOAD FUNCTION -------------------

def upload_document(file):
    """
    Uploads a document to the backend for indexing (/upload-doc).

    Args:
        file: File object selected via Streamlit uploader.

    Returns:
        dict | None: Response JSON with file_id and message,
                     or None if upload failed.
    """
    try:
        files = {"file": (file.name, file, file.type)}
        response = requests.post("http://localhost:8000/upload-doc", files=files)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Failed to upload file. Error: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        st.error(f"An error occurred while uploading the file: {str(e)}")
        return None


# ------------------- DOCUMENT LIST FUNCTION -------------------

def list_documents():
    """
    Fetches a list of all documents stored in the backend (/list-docs).

    Returns:
        list: A list of document metadata (id, filename, upload timestamp).
              Returns empty list if the request fails.
    """
    try:
        response = requests.get("http://localhost:8000/list-docs")
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Failed to fetch document list. Error: {response.status_code} - {response.text}")
            return []
    except Exception as e:
        st.error(f"An error occurred while fetching the document list: {str(e)}")
        return []


# ------------------- DOCUMENT DELETE FUNCTION -------------------

def delete_document(file_id):
    """
    Deletes a document from the system (/delete-doc).

    Args:
        file_id (int): ID of the document to be deleted.

    Returns:
        dict | None: Response message from the backend,
                     or None if the deletion failed.
    """
    headers = {
        'accept': 'application/json',
        'Content-Type': 'application/json'
    }
    data = {"file_id": file_id}

    try:
        response = requests.post("http://localhost:8000/delete-doc", headers=headers, json=data)
        if response.status_code == 200:
            result = response.json()
            st.write(f"Deletion result: {result}")  # Log in Streamlit
            return result
        else:
            st.error(f"Failed to delete document. Error: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        st.error(f"An error occurred while deleting the document: {str(e)}")
        return None


# ------------------- CHAT HISTORY FUNCTION -------------------

def get_chat_history_from_api(session_id):
    """
    Retrieves chat history for a given session (/chat-history/{session_id}).

    Args:
        session_id (str): Unique identifier of the chat session.

    Returns:
        list | None: Chat history as a list of messages,
                     or None if request fails.
    """
    headers = {
        'accept': 'application/json',
        'Content-Type': 'application/json'
    }
    try:
        response = requests.get(f"http://localhost:8000/chat-history/{session_id}", headers=headers)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Failed to fetch history: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        st.error(f"Error fetching history: {str(e)}")
        return None
