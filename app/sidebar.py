# frontend/sidebar.py

"""
Sidebar Module
--------------
This module defines the Streamlit sidebar for the application.

Features:
- Model selection (choose which LLM to use).
- Session management (create new session, clear history).
- Document management (upload, list, refresh, and delete documents).
- Keeps document list synchronized with backend after operations.

Dependencies:
- streamlit (UI rendering)
- api_utils (custom helper functions for document API communication)
- dotenv (to load environment variables for model configuration)
"""

import streamlit as st
from api_utils import upload_document, list_documents, delete_document
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def display_sidebar():
    """
    Renders the application sidebar in Streamlit.

    Sections:
    1. Model Selection - User selects which model to use (currently only one from .env).
    2. Session Management - Start a new session and clear message history.
    3. Document Upload - Upload files (PDF, DOCX, HTML) to backend.
    4. Document List - View uploaded documents with metadata, refresh list, and delete documents.
    """

    # --- Model Selection ---
    model_options = [os.getenv("MODEL")]  # Loaded from environment
    st.sidebar.selectbox("Select Model", options=model_options, key="model")

    # --- Session Management ---
    st.sidebar.header("Session Management")
    if st.sidebar.button("New Session"):
        # Reset session state
        st.session_state.session_id = None
        st.session_state.messages = []  # Clear conversation history
        st.sidebar.success("New session created! Chat history has been reset.")

    # --- Upload Document ---
    st.sidebar.header("Upload Document")
    uploaded_file = st.sidebar.file_uploader("Choose a file", type=["pdf", "docx", "html"])
    if uploaded_file is not None:
        if st.sidebar.button("Upload"):
            with st.spinner("Uploading..."):
                upload_response = upload_document(uploaded_file)
                if upload_response:
                    st.sidebar.success(
                        f"File '{uploaded_file.name}' uploaded successfully with ID {upload_response['file_id']}."
                    )
                    # Refresh document list after upload
                    st.session_state.documents = list_documents()

    # --- List Documents ---
    st.sidebar.header("Uploaded Documents")
    if st.sidebar.button("Refresh Document List"):
        with st.spinner("Refreshing..."):
            st.session_state.documents = list_documents()

    # Initialize document list if not present in session state
    if "documents" not in st.session_state:
        st.session_state.documents = list_documents()

    documents = st.session_state.documents

    # Display document metadata (filename, ID, timestamp)
    if documents:
        for doc in documents:
            st.sidebar.text(f"{doc['filename']} (ID: {doc['id']}, Uploaded: {doc['upload_timestamp']})")

        # --- Delete Document ---
        selected_file_id = st.sidebar.selectbox(
            "Select a document to delete",
            options=[doc['id'] for doc in documents],
            format_func=lambda x: next(doc['filename'] for doc in documents if doc['id'] == x)
        )
        if st.sidebar.button("Delete Selected Document"):
            with st.spinner("Deleting..."):
                delete_response = delete_document(selected_file_id)
                if delete_response:
                    st.sidebar.success(f"Document with ID {selected_file_id} deleted successfully.")
                    # Refresh list after deletion
                    st.session_state.documents = list_documents()
                else:
                    st.sidebar.error(f"Failed to delete document with ID {selected_file_id}.")
