"""
File: db_utils.py
Description:
This module manages the SQLite database for the chatbot application.
It provides utilities to:
- Store and retrieve application logs (user queries and GPT responses).
- Manage document records (tracking uploaded files).
- Maintain persistent chat history for each session.

The database file is: rag_app.db
"""

import sqlite3
from datetime import datetime

# ------------------- DATABASE CONFIGURATION -------------------

DB_NAME = "rag_app.db"  # SQLite database file


# ------------------- DATABASE CONNECTION -------------------

def get_db_connection():
    """
    Establish a connection to the SQLite database.

    Returns:
        sqlite3.Connection: Database connection object with Row factory enabled
                            (so results can be accessed as dictionaries).
    """
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row  # Enables dict-like row access
    return conn


# ------------------- APPLICATION LOGS -------------------

def create_application_logs():
    """
    Create the 'application_logs' table if it does not exist.
    This table stores chat history: user queries, GPT responses, and metadata.
    """
    conn = get_db_connection()
    conn.execute('''CREATE TABLE IF NOT EXISTS application_logs
                    (
                        id
                        INTEGER
                        PRIMARY
                        KEY
                        AUTOINCREMENT,
                        session_id
                        TEXT,
                        user_query
                        TEXT,
                        gpt_response
                        TEXT,
                        model
                        TEXT,
                        created_at
                        TIMESTAMP
                        DEFAULT
                        CURRENT_TIMESTAMP
                    )''')
    conn.close()


def insert_application_logs(session_id, user_query, gpt_response, model):
    """
    Insert a new log record into the application_logs table.

    Args:
        session_id (str): Unique identifier for the chat session.
        user_query (str): User's input query.
        gpt_response (str): Model's response.
        model (str): Name of the LLM model used.
    """
    conn = get_db_connection()
    conn.execute('INSERT INTO application_logs (session_id, user_query, gpt_response, model) VALUES (?, ?, ?, ?)',
                 (session_id, user_query, gpt_response, model))
    conn.commit()
    conn.close()


def get_chat_history(session_id):
    """
    Retrieve the chat history for a given session_id.

    Args:
        session_id (str): Unique identifier for the chat session.

    Returns:
        list: List of dictionaries formatted as {"role": "human"/"ai", "content": text}.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT user_query, gpt_response FROM application_logs WHERE session_id = ? ORDER BY created_at',
                   (session_id,))

    messages = []
    for row in cursor.fetchall():
        messages.extend([
            {"role": "human", "content": row['user_query']},
            {"role": "ai", "content": row['gpt_response']}
        ])
    conn.close()
    return messages


# ------------------- DOCUMENT STORE -------------------

def create_document_store():
    """
    Create the 'document_store' table if it does not exist.
    This table tracks uploaded documents (filename and timestamp).
    """
    conn = get_db_connection()
    conn.execute('''CREATE TABLE IF NOT EXISTS document_store
                    (
                        id
                        INTEGER
                        PRIMARY
                        KEY
                        AUTOINCREMENT,
                        filename
                        TEXT,
                        upload_timestamp
                        TIMESTAMP
                        DEFAULT
                        CURRENT_TIMESTAMP
                    )''')
    conn.close()


def insert_document_record(filename):
    """
    Insert a new document record into the document_store table.

    Args:
        filename (str): Name of the uploaded file.

    Returns:
        int: The ID of the newly inserted document record.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('INSERT INTO document_store (filename) VALUES (?)', (filename,))
    file_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return file_id


def delete_document_record(file_id):
    """
    Delete a document record from the document_store table.

    Args:
        file_id (int): ID of the document to delete.

    Returns:
        bool: True if deletion was successful.
    """
    conn = get_db_connection()
    conn.execute('DELETE FROM document_store WHERE id = ?', (file_id,))
    conn.commit()
    conn.close()
    return True


def get_all_documents():
    """
    Retrieve all stored documents from the document_store table.

    Returns:
        list: List of document records as dictionaries with keys: id, filename, upload_timestamp.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT id, filename, upload_timestamp FROM document_store ORDER BY upload_timestamp DESC')
    documents = cursor.fetchall()
    conn.close()
    return [dict(doc) for doc in documents]


# ------------------- INITIALIZATION -------------------

# Create tables at startup (ensures DB schema is ready)
create_application_logs()
create_document_store()
