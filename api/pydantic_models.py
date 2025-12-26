"""
File: models.py (Pydantic Models)
Description:
This file defines Pydantic models and enums used for input/output validation
in the chatbot application.

It ensures:
- Standardized request and response formats.
- Type safety and validation at runtime.
- Clear contracts for API communication.

The models include:
- ModelName (Enum): Defines available AI models.
- QueryInput: Represents a user query request.
- QueryResponse: Represents the chatbot's response.
- DocumentInfo: Metadata about an uploaded document.
- DeleteFileRequest: Request schema for document deletion.
"""

from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime
import os
from dotenv import load_dotenv

# ------------------- ENVIRONMENT SETUP -------------------

# Load environment variables from .env file
load_dotenv()


# ------------------- ENUMS -------------------

class ModelName(str, Enum):
    """
    Enum for supported model names.
    Values are loaded dynamically from environment variables.
    """
    google_gemini = os.getenv("MODEL")  # Default model defined in environment


# ------------------- REQUEST/RESPONSE SCHEMAS -------------------

class QueryInput(BaseModel):
    """
    Input schema for a chatbot query.
    Defines how a user request should be structured.
    """
    question: str                        # The actual question asked by the user
    session_id: str = Field(default=None)  # Unique session identifier
    model: ModelName = Field(default=ModelName.google_gemini)  # Selected model


class QueryResponse(BaseModel):
    """
    Output schema for chatbot response.
    Defines how the application responds back to the client.
    """
    answer: str       # Model-generated answer
    session_id: str   # Session identifier (links back to the user session)
    model: ModelName  # Model used to generate the response


class DocumentInfo(BaseModel):
    """
    Schema representing a stored document record.
    Matches structure of 'document_store' in the database.
    """
    id: int                     # Unique document identifier
    filename: str               # Name of the uploaded file
    upload_timestamp: datetime  # Timestamp when the file was uploaded


class DeleteFileRequest(BaseModel):
    """
    Input schema for deleting a document by ID.
    """
    file_id: int  # Identifier of the file to delete
