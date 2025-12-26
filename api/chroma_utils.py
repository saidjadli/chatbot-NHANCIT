"""
File: chroma_utils.py
Description:
This file provides utility functions to interact with the Chroma vector database.
It includes:
- Document loaders for PDF, DOCX, and HTML files.
- Splitting long documents into smaller chunks.
- Indexing documents into Chroma with embeddings.
- Deleting documents from Chroma by file ID.

The goal is to manage a knowledge base that supports the chatbot's RAG pipeline.
"""

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from typing import List
from langchain_core.documents import Document
import os
from langchain_community.embeddings.sentence_transformer import SentenceTransformerEmbeddings

# ------------------- VECTORSTORE CONFIGURATION -------------------

# Split text into chunks of 1000 characters with 200 characters overlap.
# This ensures that each chunk has enough context for embeddings and retrieval.
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)

# Embedding function using a SentenceTransformer model
# all-MiniLM-L12-v2 is a lightweight and efficient embedding model.
embedding_function = SentenceTransformerEmbeddings(model_name="all-MiniLM-L12-v2")

# Initialize Chroma vectorstore where documents will be stored
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embedding_function)


# ------------------- DOCUMENT PROCESSING FUNCTIONS -------------------

def load_and_split_document(file_path: str) -> List[Document]:
    """
    Load a document (PDF, DOCX, HTML) and split it into chunks.

    Args:
        file_path (str): Path to the document file.

    Returns:
        List[Document]: A list of smaller document chunks.
    """
    # Select appropriate loader based on file type
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.docx'):
        loader = Docx2txtLoader(file_path)
    elif file_path.endswith('.html'):
        loader = UnstructuredHTMLLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    # Load the document into memory
    documents = loader.load()
    # Split into smaller chunks for vectorization
    return text_splitter.split_documents(documents)


def index_document_to_chroma(file_path: str, file_id: int) -> bool:
    """
    Load, split, and index a document into the Chroma vectorstore.

    Args:
        file_path (str): Path to the document file.
        file_id (int): Unique identifier for the document.

    Returns:
        bool: True if successful, False otherwise.
    """
    try:
        # Split document into smaller chunks
        splits = load_and_split_document(file_path)

        # Attach file_id metadata to each chunk for tracking
        for split in splits:
            split.metadata['file_id'] = file_id

        # Add chunks into Chroma vectorstore
        vectorstore.add_documents(splits)
        # vectorstore.persist()  # Uncomment if you want persistence after every insert
        return True
    except Exception as e:
        print(f"Error indexing document: {e}")
        return False


def delete_doc_from_chroma(file_id: int):
    """
    Delete all document chunks related to a given file_id from Chroma.

    Args:
        file_id (int): Identifier of the document to delete.

    Returns:
        bool: True if deletion was successful, False otherwise.
    """
    try:
        # Retrieve all document chunks associated with the file_id
        docs = vectorstore.get(where={"file_id": file_id})
        print(f"Found {len(docs['ids'])} document chunks for file_id {file_id}")

        # Delete from Chroma collection
        vectorstore._collection.delete(where={"file_id": file_id})
        print(f"Deleted all documents with file_id {file_id}")

        return True
    except Exception as e:
        print(f"Error deleting document with file_id {file_id} from Chroma: {str(e)}")
        return False
