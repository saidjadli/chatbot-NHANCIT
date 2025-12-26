"""
File: hybrid_agent.py
Description:
This module defines the hybrid orchestration logic for the chatbot using LangGraph.
It integrates:
- Question reformulation for context-aware queries
- A supervisor that routes questions to the correct tool (RAG or NL2SQL)
- Execution nodes for document-based RAG queries and SQL-based structured queries
- A combiner node that merges multiple responses
- A LangGraph workflow that ensures robust and optimized routing

Purpose:
The hybrid agent ensures that the chatbot can handle:
- Natural language queries on structured SQL databases (NL2SQL)
- Queries on unstructured documents (RAG)
- Seamless switching between tools under the supervision of a controller

Key exported components:
- graph: The compiled LangGraph workflow
- rag_tool: The retrieval-augmented generation tool
- nl2sql_tool: The natural-language-to-SQL tool
"""

# ------------------- IMPORTS -------------------
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END, START
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_utils import get_rag_chain
from nl2sql_utils import nl2sql_chain, get_table_details
import os
from dotenv import load_dotenv

# ------------------- ENVIRONMENT CONFIGURATION -------------------

# Load environment variables from .env file
load_dotenv()

# LLM configuration for supervisor and reformulation
llm = ChatOpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    model=os.getenv("MODEL"),
    temperature=float(os.getenv("MODEL_TEMPERATURE"))
)

# ------------------- REFORMULATION PROMPT -------------------

# Prompt to reformulate the last user question into a self-contained query
reformulate_prompt = ChatPromptTemplate.from_messages([
    ("system", """Reformulate ONLY the last user question into a clear and standalone version,
using context from previous turns only if necessary.
⚠️ Do not include answers, numbers, or calculations.
⚠️ Do not explain, only return the reformulated question.
"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Chain: prompt + LLM
reformulate_chain = reformulate_prompt | llm

# ------------------- TOOLS -------------------

@tool
def rag_tool(question: str, chat_history: list):
    """
    Tool for handling questions related to unstructured documents.
    Uses a Retrieval-Augmented Generation (RAG) pipeline.
    """
    try:
        rag_chain = get_rag_chain()
        response = rag_chain.invoke({
            "input": question,
            "chat_history": chat_history
        })['answer']
        return response
    except Exception as e:
        return f"Error in RAG: {str(e)}. Check indexed documents."


@tool
def nl2sql_tool(question: str, messages: list):
    """
    Tool for handling questions on structured relational data (MySQL).
    Uses an NL2SQL chain that generates SQL queries based on natural language.
    """
    try:
        table_details = get_table_details()
        response = nl2sql_chain.invoke({
            "input": question,
            "table_details": table_details,
            "messages": messages
        })
        return response
    except Exception as e:
        return f"Error in NL2SQL: {str(e)}. Check the database or query."

# ------------------- SUPERVISOR PROMPT -------------------

# Defines routing rules for deciding which tool to use
supervisor_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a supervisor that decides the best routing for a query.
Strict rules:
- Use 'nl2sql' for structured data queries (scores, averages, counts, categories).
- Use 'rag' for unstructured document queries (PDF, DOCX, HTML).
- Use 'finish' if a complete answer already exists or no further action is required.
Return ONLY: 'nl2sql', 'rag', or 'finish'. No extra text.
"""),
    MessagesPlaceholder("messages"),
    ("human", "{input}")
])

# Supervisor chain (prompt + LLM)
supervisor_chain = supervisor_prompt | llm

# ------------------- GRAPH STATE -------------------

class AgentState(TypedDict):
    """
    Defines the state of the graph at each step.
    - messages: Sequence of chat messages exchanged
    - next: Routing decision from supervisor
    """
    messages: Annotated[Sequence[BaseMessage], "add_messages"]
    next: str

# ------------------- GRAPH NODES -------------------

def reformulate_node(state):
    """
    Reformulates the last user query into a standalone version.
    Ensures clarity for the downstream tools (RAG or NL2SQL).
    """
    chat_history = state["messages"][:-1]
    last_message = state["messages"][-1]
    if len(chat_history) > 0:
        reformulated = reformulate_chain.invoke({
            "chat_history": chat_history,
            "input": last_message.content
        }).content
        state["messages"][-1] = HumanMessage(content=reformulated)
    return state


def rag_node(state):
    """
    Executes the RAG tool for unstructured document queries.
    """
    chat_history = state["messages"][:-1]
    question = state["messages"][-1].content
    response = rag_tool.invoke({"question": question, "chat_history": chat_history})
    return {"messages": state["messages"] + [AIMessage(content=response)]}


def nl2sql_node(state):
    """
    Executes the NL2SQL tool for structured data queries.
    """
    messages = state["messages"][:-1]
    question = state["messages"][-1].content
    response = nl2sql_tool.invoke({"question": question, "messages": messages})
    return {"messages": state["messages"] + [AIMessage(content=response)]}


def supervisor_node(state):
    """
    Uses supervisor LLM to decide the next action:
    - 'rag' for document-based queries
    - 'nl2sql' for structured database queries
    - 'finish' if no further processing is required
    """
    try:
        response = supervisor_chain.invoke({
            "messages": state["messages"][:-1],
            "input": state["messages"][-1].content
        })
        next_steps = response.content.strip().lower().split(',')
        valid_steps = [s for s in next_steps if s in ["rag", "nl2sql", "finish"]]
        return {"next": valid_steps[0] if valid_steps else "finish"}
    except Exception as e:
        print(f"Error in supervisor_node: {e}")
        return {"next": "finish"}  # Fallback


def combine_node(state):
    """
    Combines multiple responses into a unified answer.
    Prevents fragmented outputs by merging previous answers.
    """
    if len(state["messages"]) > 2:
        combine_prompt = ChatPromptTemplate.from_messages([
            ("system", "Combine the previous answers into a single response without drawing new conclusions."),
            MessagesPlaceholder("messages"),
        ])
        combined = (combine_prompt | llm).invoke({"messages": state["messages"]}).content
        return {"messages": state["messages"] + [AIMessage(content=combined)]}
    return state

# ------------------- WORKFLOW DEFINITION -------------------

# Initialize state graph
workflow = StateGraph(state_schema=AgentState)

# Register nodes
workflow.add_node("reformulate", reformulate_node)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("rag", rag_node)
workflow.add_node("nl2sql", nl2sql_node)
workflow.add_node("combine", combine_node)

# Define edges
workflow.add_edge(START, "reformulate")
workflow.add_edge("reformulate", "supervisor")
workflow.add_conditional_edges(
    "supervisor",
    lambda state: state["next"],
    {"rag": "rag", "nl2sql": "nl2sql", "finish": "combine"}
)
workflow.add_edge("rag", "supervisor")
workflow.add_edge("nl2sql", "supervisor")
workflow.add_edge("combine", END)

# Compile final graph
graph = workflow.compile()

# ------------------- EXPORTS -------------------
__all__ = ['graph', 'rag_tool', 'nl2sql_tool']

# ------------------- OPTIONAL TEST -------------------
# messages = [HumanMessage(content="When was GreenGrow Innovations founded?")]
# response = graph.invoke({"messages": messages})
# print("Answer:", response["messages"][-1].content)
