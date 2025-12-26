
"""
ENHANCIT Chatbot - Streamlit App
--------------------------------
This is the main entry point of the frontend application.

Responsibilities:
- Set up the page title.
- Initialize session state (chat history + session ID).
- Render the sidebar (model selection, session, and document management).
- Render the main chat interface (conversation with the chatbot).

Modules used:
- sidebar.py → handles model selection, sessions, and document management.
- chat_interface.py → handles chat messages, API calls, and displaying responses.
"""

import streamlit as st
from sidebar import display_sidebar
from chat_interface import display_chat_interface


# --- Page Title ---
st.title("ENHANCIT Chatbot")


# --- Initialize Session State ---
# These persist across reruns of Streamlit (important for chat continuity)
if "messages" not in st.session_state:
    st.session_state.messages = []  # Stores chat history
if "session_id" not in st.session_state:
    st.session_state.session_id = None  # Tracks conversation session with backend


# --- Sidebar ---
display_sidebar()  # Handles session mgmt + document upload/delete


# --- Chat Interface ---
display_chat_interface()  # Handles user input and assistant responses