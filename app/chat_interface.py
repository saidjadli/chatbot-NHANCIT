# frontend/chat_interface.py

"""
Chat Interface Module
---------------------
This module defines the Streamlit-based chat interface for interacting with the backend API.

Features:
- Initializes and manages the Streamlit session state (messages, session ID, model).
- Loads conversation history from the API if available.
- Displays a chat-like interface where users can ask questions.
- Calls the backend API to generate answers and display detailed response metadata.

Dependencies:
- streamlit (UI rendering)
- api_utils (custom helper functions for API communication)
"""

import streamlit as st
from api_utils import get_api_response, get_chat_history_from_api


def display_chat_interface():
    """
    Renders the chat interface in Streamlit.

    - Initializes session variables (`messages`, `session_id`, `model`) if not already present.
    - Loads chat history from API if session exists but no local messages are stored.
    - Displays previous conversation messages in chat format.
    - Accepts new user input, forwards it to the backend API, and displays the response.
    """

    # --- Session State Initialization ---
    if "messages" not in st.session_state:
        st.session_state.messages = []  # Stores chat history (role + content)
    if "session_id" not in st.session_state:
        st.session_state.session_id = None  # Unique conversation/session identifier
    if "model" not in st.session_state:
        st.session_state.model = "openai/gpt-3.5-turbo"  # Default model used by API

    # --- Load Chat History (if available) ---
    # If session_id exists but no messages are loaded, fetch from API
    if st.session_state.session_id and not st.session_state.messages:
        history_response = get_chat_history_from_api(st.session_state.session_id)
        if history_response:
            st.session_state.messages = history_response.get('messages', [])

    # --- Render Chat History ---
    for message in st.session_state.messages:
        # Streamlit provides a "chat_message" context to render messages with role (user/assistant)
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # --- Handle User Input ---
    if prompt := st.chat_input("Query:"):
        # Save user message into session state
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Call API to generate assistant response
        with st.spinner("Generating response..."):
            response = get_api_response(prompt, st.session_state.session_id, st.session_state.model)

            if response:
                # Update session ID (in case API returns a new one)
                st.session_state.session_id = response.get('session_id')

                # Save assistant response to session state
                st.session_state.messages.append({"role": "assistant", "content": response['answer']})

                # Display assistant response
                with st.chat_message("assistant"):
                    st.markdown(response['answer'])

                    # --- Expandable Section for Debugging/Details ---
                    with st.expander("Details"):
                        st.subheader("Generated Answer")
                        st.code(response['answer'])
                        st.subheader("Model Used")
                        st.code(response['model'])
                        st.subheader("Session ID")
                        st.code(response['session_id'])
                        # Placeholder: API could specify which pipeline handled the query (RAG, NL2SQL, etc.)
                        st.subheader("Source")
                        st.code("RAG or NL2SQL (determined by supervisor)")
            else:
                st.error("Failed to get a response from the API. Please try again.")
