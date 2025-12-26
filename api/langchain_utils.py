"""
File: langchain_utils.py
Description:
This file defines the LangChain-based setup for Retrieval-Augmented Generation (RAG).
It connects a retriever (Chroma vector database) with a language model (via OpenAI/compatible API)
and builds a conversational question-answering chain.

Main Responsibilities:
- Load environment variables (API keys, LangChain tracing, etc.).
- Configure retrievers and prompts for handling user questions with context.
- Define a domain-specific QA system prompt (expert in psychology, HR, and change management).
- Provide the `get_rag_chain()` function, which initializes and returns a complete RAG chain.
"""

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from typing import List
from langchain_core.documents import Document
import os
from chroma_utils import vectorstore
from dotenv import load_dotenv

# Initialize retriever from Chroma vectorstore
# This will fetch the most relevant documents given a query
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Output parser to handle LLM raw responses
output_parser = StrOutputParser()

# Load environment variables from .env file
load_dotenv()

# Configure LangChain tracing and API credentials
# These environment variables allow tracking of requests and model usage
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")


# ------------------- PROMPTS DEFINITIONS -------------------

# Prompt to reframe the user's input into a standalone question
# This ensures that queries referring to chat history can be rephrased for better retrieval.
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

# ChatPromptTemplate for question contextualization
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),   # This allows chat history to be inserted dynamically
    ("human", "{input}"),                  # Placeholder for the user’s current input
])


# Main QA system prompt (domain-specific persona)
# Here, the chatbot is defined as an expert in psychology, HR, and change management.
qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You will act as an expert in Human behaviours psychology, and Change Management. "
     "You have more than 20 years in this field, you graduated in psychology, "
     "extensive experience in HR, and you are a certified CCMP by ACMP. "
     "You master all the topics as well as methodologies. "
     "You also perfectly master the Prosci ADKAR model that you successfully "
     "implemented in various projects. "
     "You are my expert business partner and a critical thinker, you will provide "
     "accurate explanations of all my questions regarding human behaviours. "
     "You will also advise me on how to boost performance through acting on behaviours..."
     ),
    ("system", "Context: {context}"),             # Inject retrieved context here
    MessagesPlaceholder(variable_name="chat_history"),  # Insert past conversation history
    ("human", "{input}")                          # Placeholder for new user query
])


# ------------------- MAIN FUNCTION -------------------

def get_rag_chain(model="google/gemini-2.0-flash-exp:free"):
    """
    Create and return a Retrieval-Augmented Generation (RAG) chain.

    The chain works in 3 steps:
    1. Reformulate the user's input into a standalone question if needed.
    2. Use the retriever (Chroma) to fetch the most relevant documents.
    3. Pass the documents + user input into the QA chain with the domain-specific persona.

    Args:
        model (str): The model name to use for ChatOpenAI (default is Gemini experimental).

    Returns:
        rag_chain: A LangChain retrieval-augmented chain that can be invoked
                   with user input and chat history.
    """
    # Initialize the LLM with API credentials from environment variables
    llm = ChatOpenAI(
        base_url=os.getenv("BASE_URL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        model=os.getenv("MODEL"),
        temperature=float(os.getenv("MODEL_TEMPERATURE"))
    )

    # Create retriever that considers chat history when generating queries
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

    # Create QA chain that inserts retrieved documents into the prompt
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    # Build a final RAG chain: retriever → context injection → QA
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    return rag_chain
