"""
File: nl2sql_utils.py
Description:
This module implements the Natural Language to SQL (NL2SQL) pipeline using LangChain.
It connects a MySQL database, reformulates user questions into SQL queries, validates
and executes them, and finally generates natural language answers.

Purpose:
- Connect to a MySQL database and fetch schema details.
- Use an LLM (via OpenRouter/OpenAI) to generate SQL queries from natural language.
- Select relevant tables dynamically using few-shot + semantic similarity.
- Ensure queries are safe (filtering out destructive operations).
- Execute validated queries and return structured results.
- Maintain conversational context (chat history) to support follow-up queries.

Exports:
- nl2sql_chain: The main LangChain pipeline (input = natural question, output = answer).
- get_table_details(): Loads human-readable table descriptions from CSV.
- db: The SQL database connection object.
- contextualize_sql_prompt: Prompt for contextual question reformulation.
"""

import os
import re
import json
import logging
import pandas as pd
from typing import List
from operator import itemgetter
from dotenv import load_dotenv

# LangChain & Pydantic components
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain.chains import create_sql_query_chain
from langchain_community.tools import QuerySQLDatabaseTool
from langchain_chroma import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import (
    ChatPromptTemplate, MessagesPlaceholder,
    FewShotChatMessagePromptTemplate, PromptTemplate
)
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain.memory import ChatMessageHistory
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# ------------------- ENV & LOGGING CONFIG -------------------

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------- DATABASE CONNECTION -------------------

db_user = os.getenv("DB_USER")
db_password = os.getenv("DB_PASSWORD")
db_host = os.getenv("DB_HOST")
db_name = os.getenv("DB_NAME")

# Ensure password is URL-safe
from urllib.parse import quote_plus
encoded_password = quote_plus(db_password)

try:
    db = SQLDatabase.from_uri(
        f"mysql+pymysql://{db_user}:{encoded_password}@{db_host}/{db_name}"
    )
except Exception as e:
    error_message = f"Database connection error: {str(e)}. Check your credentials."
    logger.error(error_message)
    raise Exception(error_message)

# ------------------- LLM CONFIG -------------------

llm = ChatOpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    model=os.getenv("MODEL"),
    temperature=float(os.getenv("MODEL_TEMPERATURE"))
)

# ------------------- TABLE DETAILS -------------------

def get_table_details():
    """
    Load table descriptions from a CSV file to help the LLM generate better queries.
    Returns:
        str: Concatenated descriptions of all tables, or an error message.
    """
    try:
        table_description = pd.read_csv(
            r"C:\Users\Gigabyte\PycharmProjects\final version\api\database_table_descriptions.csv"
        )
        table_details = ""
        for _, row in table_description.iterrows():
            table_details += f"Table Name: {row['Table']}\nTable Description: {row['Description']}\n\n"
        if not table_details.strip():
            logger.warning("No table details found in CSV.")
            return "No table information available."
        return table_details
    except Exception as e:
        logger.error(f"Error in get_table_details: {str(e)}")
        return f"Error retrieving table details: {str(e)}"

# ------------------- TABLE SELECTION -------------------

class Table(BaseModel):
    """Pydantic model for table selection output validation."""
    name: List[str] = Field(description="List of relevant table names in the SQL database.")

# -------------------------------------------------------------------
# Few-shot Examples (helps the LLM learn)
# -------------------------------------------------------------------
# For table selection
table_examples = [
    {
        "question": "Quelles sont toutes les catégories disponibles ?",
        "output": {"name": ["categories"]}
    },
    {
        "question": "Combien de questions y a-t-il dans chaque catégorie ?",
        "output": {"name": ["questions", "categories"]}
    },
    {
        "question": "Quelle est la note moyenne globale ?",
        "output": {"name": ["ratings"]}
    },
    {
        "question": "Liste toutes les questions avec leur catégorie.",
        "output": {"name": ["questions", "categories"]}
    }
]

# For generating SQL queries
examples = [
    {"input": "Quelles sont toutes les catégories disponibles ?", "query": "SELECT category_id, category_name FROM categories;"},
    {"input": "Combien de questions y a-t-il au total ?", "query": "SELECT COUNT(*) AS total_questions FROM questions;"},
    {"input": "Combien de questions y a-t-il dans chaque catégorie ?", "query": "SELECT category_id, COUNT(*) AS total_questions FROM questions GROUP BY category_id;"},
    {"input": "Liste toutes les questions avec leur catégorie (nom de catégorie).", "query": "SELECT q.question_id, q.question_text, c.category_name FROM questions q JOIN categories c ON q.category_id = c.category_id;"},
    {"input": "Quelle est la note moyenne globale (toutes questions confondues) ?", "query": "SELECT AVG(rating) AS average_rating FROM ratings;"},
    {"input": "Quelle est la note moyenne par question ?", "query": "SELECT q.question_id, AVG(r.rating) AS average_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id;"},
    {"input": "Quelle est la note moyenne par catégorie ?", "query": "SELECT c.category_id, c.category_name, AVG(r.rating) AS average_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_id, c.category_name;"},
    {"input": "Quelle question a la meilleure moyenne ?", "query": "SELECT q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id, q.question_text ORDER BY avg_rating DESC LIMIT 1;"},
    {"input": "Quelle question a la pire moyenne ?", "query": "SELECT q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id, q.question_text ORDER BY avg_rating ASC LIMIT 1;"},
    {"input": "Afficher la distribution des notes (1..5) pour une question donnée (ex: 'AD01').", "query": "SELECT rating, COUNT(*) AS count FROM ratings WHERE question_id = 'AD01' GROUP BY rating ORDER BY rating;"},
    {"input": "Afficher la distribution des notes pour la catégorie 'Collaboration'.", "query": "SELECT r.rating, COUNT(*) AS count FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id WHERE c.category_name = 'Collaboration' GROUP BY r.rating ORDER BY r.rating;"},
    {"input": "Combien de répondants uniques avons-nous ?", "query": "SELECT COUNT(DISTINCT respondent_id) AS unique_respondents FROM ratings;"},
    {"input": "Donne toutes les réponses (question_id + note) d'un participant (respondent_id = 1).", "query": "SELECT question_id, rating FROM ratings WHERE respondent_id = 1;"},
    {"input": "Quelle est la moyenne de notes du participant 1 ?", "query": "SELECT respondent_id, AVG(rating) AS avg_rating FROM ratings WHERE respondent_id = 1 GROUP BY respondent_id;"},
    {"input": "Pour chaque participant, calcule la moyenne et le nombre de réponses.", "query": "SELECT respondent_id, COUNT(*) AS answers_count, AVG(rating) AS avg_rating FROM ratings GROUP BY respondent_id;"},
    {"input": "Quelles questions n'ont jamais reçu la note 5 ?", "query": "SELECT q.question_id, q.question_text FROM questions q WHERE q.question_id NOT IN (SELECT DISTINCT question_id FROM ratings WHERE rating = 5);"},
    {"input": "Quelles questions ont reçu au moins une note 1 ?", "query": "SELECT DISTINCT question_id FROM ratings WHERE rating = 1;"},
    {"input": "Liste les 10 questions les mieux notées par moyenne.", "query": "SELECT q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id, q.question_text ORDER BY avg_rating DESC LIMIT 10;"},
    {"input": "Liste les 10 questions les moins bien notées par moyenne.", "query": "SELECT q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id, q.question_text ORDER BY avg_rating ASC LIMIT 10;"},
    {"input": "Pour chaque catégorie, combien de réponses ont été collectées ?", "query": "SELECT c.category_id, c.category_name, COUNT(r.rating) AS total_responses FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_id, c.category_name;"},
    {"input": "Quelle est la variance/écart-type des notes pour chaque question ?", "query": "SELECT q.question_id, STDDEV_POP(r.rating) AS stddev_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id;"},
    {"input": "Quels participants ont une moyenne > 4 ?", "query": "SELECT respondent_id, AVG(rating) AS avg_rating FROM ratings GROUP BY respondent_id HAVING AVG(rating) > 4;"},
    {"input": "Quels participants ont une moyenne < 3 ?", "query": "SELECT respondent_id, AVG(rating) AS avg_rating FROM ratings GROUP BY respondent_id HAVING AVG(rating) < 3;"},
    {"input": "Quelles catégories ont une moyenne inférieure à 3 ?", "query": "SELECT c.category_name, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name HAVING AVG(r.rating) < 3;"},
    {"input": "Quelles catégories ont une moyenne supérieure ou égale à 4.5 ?", "query": "SELECT c.category_name, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name HAVING AVG(r.rating) >= 4.5;"},
    {"input": "Pour une question donnée, quel est le nombre total de réponses ?", "query": "SELECT question_id, COUNT(*) AS total_answers FROM ratings WHERE question_id = 'CI01' GROUP BY question_id;"},
    {"input": "Pour chaque question, affiche le nombre de réponses et la moyenne.", "query": "SELECT q.question_id, COUNT(r.rating) AS total_answers, AVG(r.rating) AS avg_rating FROM questions q LEFT JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id;"},
    {"input": "Donne la médiane des notes pour la question 'AD01'.", "query": "-- médiane approximative via percentile_disc (si disponible) ; sinon utiliser client-side\nSELECT question_id, percentile_disc(0.5) WITHIN GROUP (ORDER BY rating) AS median_rating FROM ratings WHERE question_id = 'AD01' GROUP BY question_id;"},
    {"input": "Quels sont les top 3 participants par moyenne de notes ?", "query": "SELECT respondent_id, AVG(rating) AS avg_rating FROM ratings GROUP BY respondent_id ORDER BY avg_rating DESC LIMIT 3;"},
    {"input": "Quels sont les bottom 3 participants par moyenne de notes ?", "query": "SELECT respondent_id, AVG(rating) AS avg_rating FROM ratings GROUP BY respondent_id ORDER BY avg_rating ASC LIMIT 3;"},
    {"input": "Quelles questions ont reçu le plus de réponses ?", "query": "SELECT q.question_id, q.question_text, COUNT(r.rating) AS response_count FROM questions q LEFT JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id, q.question_text ORDER BY response_count DESC;"},
    {"input": "Quelles questions ont le moins de réponses ?", "query": "SELECT q.question_id, q.question_text, COUNT(r.rating) AS response_count FROM questions q LEFT JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id, q.question_text ORDER BY response_count ASC;"},
    {"input": "Pour chaque catégorie, quelle est la question la mieux notée (par moyenne) ?", "query": "SELECT c.category_id, c.category_name, q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_id, c.category_name, q.question_id, q.question_text HAVING AVG(r.rating) = (SELECT MAX(sub.avg_rating) FROM (SELECT q2.question_id, AVG(r2.rating) AS avg_rating FROM ratings r2 JOIN questions q2 ON r2.question_id = q2.question_id WHERE q2.category_id = c.category_id GROUP BY q2.question_id) sub);"},
    {"input": "Pour chaque catégorie, quelle est la question la moins bien notée (par moyenne) ?", "query": "SELECT c.category_id, c.category_name, q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_id, c.category_name, q.question_id, q.question_text HAVING AVG(r.rating) = (SELECT MIN(sub.avg_rating) FROM (SELECT q2.question_id, AVG(r2.rating) AS avg_rating FROM ratings r2 JOIN questions q2 ON r2.question_id = q2.question_id WHERE q2.category_id = c.category_id GROUP BY q2.question_id) sub);"},
    {"input": "Quels répondants ont donné la même note à toutes les questions qu'ils ont répondues ?", "query": "SELECT respondent_id FROM (SELECT respondent_id, MIN(rating) AS min_r, MAX(rating) AS max_r FROM ratings GROUP BY respondent_id) t WHERE min_r = max_r;"},
    {"input": "Afficher les questions et la moyenne triées par ordre alphabétique du question_id.", "query": "SELECT q.question_id, AVG(r.rating) AS avg_rating FROM questions q LEFT JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id ORDER BY q.question_id;"},
    {"input": "Y a-t-il des questions sans aucune réponse ?", "query": "SELECT q.question_id, q.question_text FROM questions q LEFT JOIN ratings r ON q.question_id = r.question_id WHERE r.rating IS NULL;"},
    {"input": "Quelle est la somme totale des notes pour chaque catégorie ?", "query": "SELECT c.category_name, SUM(r.rating) AS sum_ratings FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name;"},
    {"input": "Quels participants n'ont répondu qu'à une seule question ?", "query": "SELECT respondent_id FROM ratings GROUP BY respondent_id HAVING COUNT(*) = 1;"},
    {"input": "Pour le participant 1, quelle est sa plus haute et sa plus basse note ?", "query": "SELECT respondent_id, MAX(rating) AS max_rating, MIN(rating) AS min_rating FROM ratings WHERE respondent_id = 1 GROUP BY respondent_id;"},
    {"input": "Trouve les questions où la variance des notes est la plus élevée (top 5).", "query": "SELECT q.question_id, STDDEV_POP(r.rating) AS stddev_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id ORDER BY stddev_rating DESC LIMIT 5;"},
    {"input": "Combien de notes 5, 4, 3, 2, 1 avons-nous en tout ?", "query": "SELECT rating, COUNT(*) AS count FROM ratings GROUP BY rating ORDER BY rating DESC;"},
    {"input": "Pour chaque catégorie, donne le nombre de notes 1 et 5.", "query": "SELECT c.category_name, SUM(CASE WHEN r.rating = 1 THEN 1 ELSE 0 END) AS count_1, SUM(CASE WHEN r.rating = 5 THEN 1 ELSE 0 END) AS count_5 FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name;"},
    {"input": "Quelles questions ont une moyenne entre 3 et 4 inclus ?", "query": "SELECT q.question_id, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id HAVING AVG(r.rating) BETWEEN 3 AND 4;"},
    {"input": "Quelles catégories ont un écart moyen par question élevé (top 3 par écart-type moyen) ?", "query": "SELECT c.category_id, c.category_name, AVG(sub.stddev) AS avg_stddev FROM (SELECT q.question_id, STDDEV_POP(r.rating) AS stddev FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id) sub JOIN questions q2 ON sub.question_id = q2.question_id JOIN categories c ON q2.category_id = c.category_id GROUP BY c.category_id, c.category_name ORDER BY avg_stddev DESC LIMIT 3;"},
    {"input": "Quelle est la progression de la moyenne d'une question si on a des timestamps ? (placeholder)", "query": "-- Requête dépend du champ timestamp qui n'existe pas encore ; exemple:\nSELECT date_trunc('month', rated_at) AS month, AVG(rating) FROM ratings WHERE question_id = 'AD01' GROUP BY month ORDER BY month;"},
    {"input": "Quel est le pourcentage de réponses égales à 5 pour chaque catégorie ?", "query": "SELECT c.category_name, 100.0 * SUM(CASE WHEN r.rating = 5 THEN 1 ELSE 0 END) / COUNT(*) AS pct_5 FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name;"},
    {"input": "Donne la liste des questions d'une catégorie par nom (ex: 'Adaptability').", "query": "SELECT q.question_id, q.question_text FROM questions q JOIN categories c ON q.category_id = c.category_id WHERE c.category_name = 'Adaptability';"},
    {"input": "Combien de catégories existe-t-il ?", "query": "SELECT COUNT(*) AS total_categories FROM categories;"},
    {"input": "Liste des catégories triées par moyenne des notes décroissante.", "query": "SELECT c.category_name, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name ORDER BY avg_rating DESC;"},
    {"input": "Pour chaque question, affiche la proportion de notes 4 et 5.", "query": "SELECT q.question_id, SUM(CASE WHEN r.rating IN (4,5) THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS pct_4_5 FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id;"},
    {"input": "Donne les 5 questions qui ont le plus augmenté de notes (placeholder si timestamps disponibles).", "query": "-- Besoin d'un champ timestamp dans ratings pour mesurer l'évolution; exemple:\nSELECT question_id, (AVG(CASE WHEN rated_at > now() - interval '30 days' THEN rating END) - AVG(CASE WHEN rated_at <= now() - interval '30 days' THEN rating END)) AS delta FROM ratings GROUP BY question_id ORDER BY delta DESC LIMIT 5;"},
    {"input": "Pour un respondent donné, afficher sa question la mieux notée.", "query": "SELECT r.respondent_id, r.question_id, r.rating FROM ratings r WHERE r.respondent_id = 1 ORDER BY r.rating DESC LIMIT 1;"},
    {"input": "Pour chaque respondent, affiche la question avec la note minimale.", "query": "SELECT respondent_id, question_id, rating FROM (SELECT respondent_id, question_id, rating, ROW_NUMBER() OVER (PARTITION BY respondent_id ORDER BY rating ASC) AS rn FROM ratings) t WHERE rn = 1;"},
    {"input": "Existe-t-il des doublons (même respondent_id & question_id) ?", "query": "SELECT respondent_id, question_id, COUNT(*) AS cnt FROM ratings GROUP BY respondent_id, question_id HAVING COUNT(*) > 1;"},
    {"input": "Liste des questions commençant par 'AD' (Adaptability).", "query": "SELECT question_id, question_text FROM questions WHERE question_id LIKE 'AD%';"},
    {"input": "Liste des questions commençant par 'CI' (Continuous improvement).", "query": "SELECT question_id, question_text FROM questions WHERE question_id LIKE 'CI%';"},
    {"input": "Afficher les questions et la catégorie pour une liste de question_ids donnée.", "query": "SELECT q.question_id, q.question_text, c.category_name FROM questions q JOIN categories c ON q.category_id = c.category_id WHERE q.question_id IN ('AD01','AD02','CI01');"},
    {"input": "Combien d'enregistrements dans la table ratings ?", "query": "SELECT COUNT(*) AS total_ratings FROM ratings;"},
    {"input": "Quelles sont les 5 catégories avec le plus grand nombre de réponses ?", "query": "SELECT c.category_name, COUNT(r.rating) AS total_responses FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name ORDER BY total_responses DESC LIMIT 5;"},
    {"input": "Quelles questions ont reçu uniquement des notes >=4 ?", "query": "SELECT q.question_id FROM questions q WHERE NOT EXISTS (SELECT 1 FROM ratings r WHERE r.question_id = q.question_id AND r.rating < 4);"},
    {"input": "Quelles questions ont reçu toutes les notes possibles (1..5) au moins une fois ?", "query": "SELECT q.question_id FROM questions q WHERE (SELECT COUNT(DISTINCT rating) FROM ratings r WHERE r.question_id = q.question_id) = 5;"},
    {"input": "Pour chaque catégorie, affiche la question avec le plus grand nombre de notes 1.", "query": "SELECT c.category_name, q.question_id, COUNT(*) AS count_1 FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id WHERE r.rating = 1 GROUP BY c.category_name, q.question_id ORDER BY c.category_name, count_1 DESC;"},
    {"input": "Quelle est la proportion de réponses par note (1..5) sur l'ensemble de la base ?", "query": "SELECT rating, COUNT(*) * 1.0 / (SELECT COUNT(*) FROM ratings) AS proportion FROM ratings GROUP BY rating ORDER BY rating;"},
    {"input": "Pour une catégorie donnée ('Continuous improvement'), quel est le Top 5 des questions par moyenne ?", "query": "SELECT q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id WHERE c.category_name = 'Continuous improvement' GROUP BY q.question_id, q.question_text ORDER BY avg_rating DESC LIMIT 5;"},
    {"input": "Récupère les 20 dernières réponses (si ordre d'insertion disponible placeholder).", "query": "-- Si ratings a un champ created_at :\nSELECT * FROM ratings ORDER BY created_at DESC LIMIT 20;"},
    {"input": "Quels respondents ont répondu à toutes les questions ?", "query": "SELECT respondent_id FROM ratings GROUP BY respondent_id HAVING COUNT(DISTINCT question_id) = (SELECT COUNT(*) FROM questions);"},
    {"input": "Pour chaque question, affiche le nombre de répondants distincts.", "query": "SELECT question_id, COUNT(DISTINCT respondent_id) AS distinct_respondents FROM ratings GROUP BY question_id;"},
    {"input": "Quel est l'ID de question le plus utilisé (par nombre de réponses) ?", "query": "SELECT question_id, COUNT(*) AS cnt FROM ratings GROUP BY question_id ORDER BY cnt DESC LIMIT 1;"},
    {"input": "Pour chaque catégorie, calcule le score moyen pondéré si chaque question a le même poids.", "query": "SELECT c.category_id, c.category_name, AVG(r.rating) AS category_avg FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_id, c.category_name;"},
    {"input": "Donne le nombre de questions par préfixe (AD, CI, CO, OP, PR).", "query": "SELECT SUBSTRING(question_id FROM 1 FOR 2) AS prefix, COUNT(*) AS count FROM questions GROUP BY prefix;"},
    {"input": "Identifier les questions qui ont une moyenne égale à 4 exactement.", "query": "SELECT q.question_id, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id HAVING ROUND(AVG(r.rating)::numeric,2) = 4.00;"},
    {"input": "Afficher pour chaque participant la question à laquelle il a donné 1 (s'il en a).", "query": "SELECT respondent_id, question_id, rating FROM ratings WHERE rating = 1 ORDER BY respondent_id;"},
    {"input": "Pour chaque question, calcule le pourcentage de notes 3 (neutre).", "query": "SELECT q.question_id, 100.0 * SUM(CASE WHEN r.rating = 3 THEN 1 ELSE 0 END) / COUNT(*) AS pct_3 FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id;"},
    {"input": "Donne les questions dont la moyenne est strictement supérieure à la moyenne globale.", "query": "SELECT q.question_id, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id HAVING AVG(r.rating) > (SELECT AVG(rating) FROM ratings);"},
    {"input": "Quelles questions montrent une forte polarisation (beaucoup de 1 et de 5) ?", "query": "SELECT q.question_id, SUM(CASE WHEN r.rating IN (1,5) THEN 1 ELSE 0 END) AS extreme_count, COUNT(*) AS total FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id HAVING SUM(CASE WHEN r.rating IN (1,5) THEN 1 ELSE 0 END) * 1.0 / COUNT(*) > 0.5;"},
    {"input": "Pour chaque catégorie, quelle est la question qui a reçu le plus de 5 ?", "query": "SELECT c.category_name, q.question_id, COUNT(*) AS count_5 FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id WHERE r.rating = 5 GROUP BY c.category_name, q.question_id ORDER BY c.category_name, count_5 DESC;"},
    {"input": "Quels respondents ont une variance de notes élevée (top 5) ?", "query": "SELECT respondent_id, STDDEV_POP(rating) AS stddev FROM ratings GROUP BY respondent_id ORDER BY stddev DESC LIMIT 5;"},
    {"input": "Quelle est la note moyenne pour les questions PR% (Proactivity) ?", "query": "SELECT AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id WHERE q.question_id LIKE 'PR%';"},
    {"input": "Quelle est la note moyenne pour les questions OP% (Openness to feedback) ?", "query": "SELECT AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id WHERE q.question_id LIKE 'OP%';"},
    {"input": "Donne la liste des respondents et leur nombre de réponses triée par ordre décroissant.", "query": "SELECT respondent_id, COUNT(*) AS cnt FROM ratings GROUP BY respondent_id ORDER BY cnt DESC;"},
    {"input": "Combien de questions ont une moyenne supérieure à 4 ?", "query": "SELECT COUNT(*) FROM (SELECT question_id, AVG(rating) AS avg_rating FROM ratings GROUP BY question_id HAVING AVG(rating) > 4) sub;"},
    {"input": "Combien de catégories ont une moyenne supérieure à 4 ?", "query": "SELECT COUNT(*) FROM (SELECT c.category_id, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_id HAVING AVG(r.rating) > 4) sub;"},
    {"input": "Donne le top 5 des questions avec le plus grand écart entre le max et le min de notes.", "query": "SELECT q.question_id, (MAX(r.rating)-MIN(r.rating)) AS range_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id ORDER BY range_rating DESC LIMIT 5;"},
    {"input": "Pour la catégorie 'Proactivity', donne la moyenne par question.", "query": "SELECT q.question_id, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id WHERE c.category_name = 'Proactivity' GROUP BY q.question_id;"},
    {"input": "Pour chaque question, retourne le pourcentage de notes >=4.", "query": "SELECT q.question_id, 100.0 * SUM(CASE WHEN r.rating >= 4 THEN 1 ELSE 0 END) / COUNT(*) AS pct_ge_4 FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id;"},
    {"input": "Liste des questions dont le texte contient le mot 'feedback'.", "query": "SELECT question_id, question_text FROM questions WHERE question_text ILIKE '%feedback%';"},
    {"input": "Toutes les questions et leur catégorie pour lesquelles la moyenne est inférieure à la moyenne globale.", "query": "SELECT q.question_id, q.question_text, c.category_name, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY q.question_id, q.question_text, c.category_name HAVING AVG(r.rating) < (SELECT AVG(rating) FROM ratings);"},
    {"input": "Pour chaque catégorie, montre moyenne, min et max des notes.", "query": "SELECT c.category_name, AVG(r.rating) AS avg_rating, MIN(r.rating) AS min_rating, MAX(r.rating) AS max_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name;"},
    {"input": "Quelles questions ont au moins 50 réponses ?", "query": "SELECT q.question_id, COUNT(r.rating) AS cnt FROM questions q JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id HAVING COUNT(r.rating) >= 50;"},
    {"input": "Pour un respondent donné, calcule le pourcentage de notes 5 qu'il a données.", "query": "SELECT respondent_id, 100.0 * SUM(CASE WHEN rating = 5 THEN 1 ELSE 0 END) / COUNT(*) AS pct_5 FROM ratings WHERE respondent_id = 1 GROUP BY respondent_id;"},
    {"input": "Donne la liste des questions et la première réponse enregistrée (placeholder si ordered).", "query": "-- Si created_at existe:\nSELECT DISTINCT ON (q.question_id) q.question_id, r.respondent_id, r.rating, r.created_at FROM questions q JOIN ratings r ON q.question_id = r.question_id ORDER BY q.question_id, r.created_at ASC;"},
    {"input": "Quels respondents n'ont répondu qu'à certaines catégories (ex: uniquement 'Adaptability') ?", "query": "SELECT respondent_id FROM (SELECT respondent_id, ARRAY_AGG(DISTINCT c.category_name) AS cats FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY respondent_id) t WHERE array_length(cats,1)=1 AND cats[1] = 'Adaptability';"},
    {"input": "Donne les questions avec un coefficient d'asymétrie (skew) élevé (placeholder).", "query": "-- Skewness calculation dépend du SGBD ; exemple PostgreSQL avec extension stats:\nSELECT q.question_id, skewness(r.rating) AS skew FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id ORDER BY skew DESC;"},
    {"input": "Quels respondents ont une moyenne très proche de la moyenne globale (±0.05) ?", "query": "SELECT respondent_id, AVG(rating) AS avg_rating FROM ratings GROUP BY respondent_id HAVING ABS(AVG(rating) - (SELECT AVG(rating) FROM ratings)) <= 0.05;"},
    {"input": "Donne la liste des categories et le nombre de questions par catégorie.", "query": "SELECT c.category_id, c.category_name, COUNT(q.question_id) AS questions_count FROM categories c LEFT JOIN questions q ON q.category_id = c.category_id GROUP BY c.category_id, c.category_name;"},
    {"input": "Donne les questions pour lesquelles la note maximale enregistrée est 3 ou moins.", "query": "SELECT q.question_id, MAX(r.rating) AS max_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id HAVING MAX(r.rating) <= 3;"},
    {"input": "Pour une liste de participants, comparer leurs moyennes (ex: 1,2,3).", "query": "SELECT respondent_id, AVG(rating) AS avg_rating FROM ratings WHERE respondent_id IN (1,2,3) GROUP BY respondent_id;"},
    {"input": "Donne les questions dont le texte est vide ou NULL.", "query": "SELECT question_id FROM questions WHERE question_text IS NULL OR TRIM(question_text) = '';"},
    {"input": "Créer un tableau récapitulatif: category, questions_count, avg_rating.", "query": "SELECT c.category_id, c.category_name, COUNT(q.question_id) AS questions_count, AVG(r.rating) AS avg_rating FROM categories c LEFT JOIN questions q ON q.category_id = c.category_id LEFT JOIN ratings r ON q.question_id = r.question_id GROUP BY c.category_id, c.category_name;"},
    {"input": "Pour chaque question prefixée PR, affiche moyenne et nombre de réponses.", "query": "SELECT q.question_id, AVG(r.rating) AS avg_rating, COUNT(r.rating) AS cnt FROM questions q LEFT JOIN ratings r ON q.question_id = r.question_id WHERE q.question_id LIKE 'PR%' GROUP BY q.question_id;"},
    {"input": "Quels respondents ont donné moins de 5 réponses ?", "query": "SELECT respondent_id FROM ratings GROUP BY respondent_id HAVING COUNT(*) < 5;"},
    {"input": "Identifier les questions dont le texte dépasse 200 caractères.", "query": "SELECT question_id, LENGTH(question_text) AS len FROM questions WHERE LENGTH(question_text) > 200;"},
    {"input": "Pour chaque catégorie, afficher la proportion de réponses par note 1..5.", "query": "SELECT c.category_name, r.rating, COUNT(*) * 1.0 / (SELECT COUNT(*) FROM ratings rr JOIN questions qq ON rr.question_id = qq.question_id WHERE qq.category_id = c.category_id) AS proportion FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name, r.rating ORDER BY c.category_name, r.rating;"},
    {"input": "Trouve les questions avec moyenne proche de la médiane globale.", "query": "-- Exemple utilisant percentile_disc pour médiane globale (si disponible):\nSELECT q.question_id, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id HAVING ABS(AVG(r.rating) - (SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY rating) FROM ratings)) < 0.1;"},
    {"input": "Donne les top 5 catégories par moyenne de rating.", "query": "SELECT c.category_name, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name ORDER BY avg_rating DESC LIMIT 5;"},
    {"input": "Donne les 5 catégories avec la plus faible moyenne.", "query": "SELECT c.category_name, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name ORDER BY avg_rating ASC LIMIT 5;"},
    {"input": "Pour chaque respondent, combien de catégories a-t-il évaluées ?", "query": "SELECT respondent_id, COUNT(DISTINCT q.category_id) AS categories_count FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY respondent_id;"},
    {"input": "Quels respondents ont évalué toutes les catégories ?", "query": "SELECT respondent_id FROM (SELECT respondent_id, COUNT(DISTINCT q.category_id) AS categories_count FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY respondent_id) t WHERE categories_count = (SELECT COUNT(*) FROM categories);"},
    {"input": "Génère un rapport: category_name, avg_rating, pct_of_total_responses.", "query": "SELECT c.category_name, AVG(r.rating) AS avg_rating, COUNT(r.rating) * 1.0 / (SELECT COUNT(*) FROM ratings) AS pct_of_total_responses FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name;"},
    {"input": "Pour chaque question, affiche max, min, avg.", "query": "SELECT question_id, MIN(rating) AS min_rating, MAX(rating) AS max_rating, AVG(rating) AS avg_rating FROM ratings GROUP BY question_id;"},
    {"input": "Donne les questions dont la moyenne est un entier.", "query": "SELECT question_id, AVG(rating) AS avg_rating FROM ratings GROUP BY question_id HAVING AVG(rating) = FLOOR(AVG(rating));"},
    {"input": "Combien de réponses ont été données par note et par catégorie ?", "query": "SELECT c.category_name, r.rating, COUNT(*) AS cnt FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name, r.rating ORDER BY c.category_name, r.rating;"},
    {"input": "Pour chaque question, calcule la part des réponses supérieures à la moyenne de cette question.", "query": "SELECT q.question_id, SUM(CASE WHEN r.rating > (SELECT AVG(r2.rating) FROM ratings r2 WHERE r2.question_id = q.question_id) THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS pct_above_avg FROM questions q JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id;"},
    {"input": "Affiche les questions avec leur catégorie et le nombre de notes 2.", "query": "SELECT q.question_id, c.category_name, SUM(CASE WHEN r.rating = 2 THEN 1 ELSE 0 END) AS count_2 FROM questions q JOIN categories c ON q.category_id = c.category_id LEFT JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id, c.category_name;"},
    {"input": "Pour tous les respondents, quelle est la question la plus fréquemment notée 1 ?", "query": "SELECT question_id, COUNT(*) AS count_1 FROM ratings WHERE rating = 1 GROUP BY question_id ORDER BY count_1 DESC LIMIT 1;"},
    {"input": "Donne un échantillon aléatoire de 50 réponses.", "query": "SELECT * FROM ratings TABLESAMPLE SYSTEM_ROWS(50);"},
    {"input": "Pour chaque catégorie, donne la question la plus répondue.", "query": "SELECT c.category_name, q.question_id, COUNT(r.rating) AS cnt FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name, q.question_id ORDER BY c.category_name, cnt DESC;"},
    {"input": "Donne les questions avec une moyenne très stable (stddev < 0.2).", "query": "SELECT q.question_id, STDDEV_POP(r.rating) AS stddev FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id HAVING STDDEV_POP(r.rating) < 0.2;"},
    {"input": "Liste les respondents et leur question la mieux notée (si plusieurs garder une).", "query": "SELECT respondent_id, question_id, rating FROM (SELECT respondent_id, question_id, rating, ROW_NUMBER() OVER (PARTITION BY respondent_id ORDER BY rating DESC) rn FROM ratings) t WHERE rn = 1;"},
    {"input": "Donne le nombre de questions qui ont une moyenne entre 2.5 et 3.5.", "query": "SELECT COUNT(*) FROM (SELECT question_id, AVG(rating) AS avg_rating FROM ratings GROUP BY question_id HAVING AVG(rating) BETWEEN 2.5 AND 3.5) sub;"},
    {"input": "Quels respondents ont une moyenne identique (groupe par moyenne arrondie à 2 décimales) ?", "query": "SELECT ROUND(AVG(rating)::numeric,2) AS avg_rounded, ARRAY_AGG(respondent_id) AS respondents FROM ratings GROUP BY avg_rounded HAVING COUNT(*) > 1;"},
    {"input": "Pour la catégorie 'Openness to feedback', donne le top 3 des questions par moyenne.", "query": "SELECT q.question_id, q.question_text, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id WHERE c.category_name = 'Openness to feedback' GROUP BY q.question_id, q.question_text ORDER BY avg_rating DESC LIMIT 3;"},
    {"input": "Combien de réponses par jour (placeholder si created_at existe).", "query": "-- Si created_at existe\nSELECT DATE(created_at) AS day, COUNT(*) AS cnt FROM ratings GROUP BY day ORDER BY day;"},
    {"input": "Liste les questions et les 3 réponses les plus fréquentes pour chacune (mode).", "query": "-- Exemple approximatif dépend du SGBD; approche simplifiée:\nSELECT question_id, rating, COUNT(*) AS cnt FROM ratings GROUP BY question_id, rating ORDER BY question_id, cnt DESC;"},
    {"input": "Pour chaque question, calcule le ratio (count of 5) / (count of 1).", "query": "SELECT q.question_id, SUM(CASE WHEN r.rating = 5 THEN 1 ELSE 0 END) * 1.0 / NULLIF(SUM(CASE WHEN r.rating = 1 THEN 1 ELSE 0 END),0) AS ratio_5_to_1 FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id;"},
    {"input": "Donne les top 10 questions en volume de réponses dans la catégorie 'Collaboration'.", "query": "SELECT q.question_id, q.question_text, COUNT(r.rating) AS cnt FROM questions q JOIN ratings r ON q.question_id = r.question_id JOIN categories c ON q.category_id = c.category_id WHERE c.category_name = 'Collaboration' GROUP BY q.question_id, q.question_text ORDER BY cnt DESC LIMIT 10;"},
    {"input": "Identifier les questions qui ont une moyenne très proche (diff < 0.01).", "query": "SELECT a.question_id AS q1, b.question_id AS q2, ABS(a.avg_rating - b.avg_rating) AS diff FROM (SELECT question_id, AVG(rating) AS avg_rating FROM ratings GROUP BY question_id) a JOIN (SELECT question_id, AVG(rating) AS avg_rating FROM ratings GROUP BY question_id) b ON a.question_id < b.question_id WHERE ABS(a.avg_rating - b.avg_rating) < 0.01;"},
    {"input": "Quelle proportion des réponses d'un respondent sont supérieures à la moyenne globale ?", "query": "SELECT respondent_id, 100.0 * SUM(CASE WHEN rating > (SELECT AVG(rating) FROM ratings) THEN 1 ELSE 0 END) / COUNT(*) AS pct_above_global_avg FROM ratings GROUP BY respondent_id;"},
    {"input": "Pour la question 'CI01', donne la moyenne et le nombre de réponses par note.", "query": "SELECT rating, COUNT(*) AS cnt, AVG(rating) OVER () AS global_avg FROM ratings WHERE question_id = 'CI01' GROUP BY rating;"},
    {"input": "Donne les 10 questions avec la plus grande différence entre mediane et moyenne (indicateur d'asymétrie).", "query": "-- Requires median calculation; placeholder:\nSELECT q.question_id, AVG(r.rating)-percentile_disc(0.5) WITHIN GROUP (ORDER BY r.rating) AS diff FROM ratings r JOIN questions q ON r.question_id = q.question_id GROUP BY q.question_id ORDER BY ABS(diff) DESC LIMIT 10;"},
    {"input": "Pour chaque catégorie, afficher la note minimale et le nombre de fois qu'elle apparaît.", "query": "SELECT c.category_name, MIN(r.rating) AS min_rating, SUM(CASE WHEN r.rating = MIN(r.rating) OVER (PARTITION BY c.category_name) THEN 1 ELSE 0 END) AS cnt_min FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name;"},
    {"input": "Que vaut la moyenne globale arrondie à 2 décimales ?", "query": "SELECT ROUND(AVG(rating)::numeric,2) AS global_avg_2dec FROM ratings;"},
    {"input": "Donne la liste des questions et les 5 répondants qui y ont le mieux noté (top responders).", "query": "SELECT question_id, respondent_id, rating FROM (SELECT question_id, respondent_id, rating, ROW_NUMBER() OVER (PARTITION BY question_id ORDER BY rating DESC) rn FROM ratings) t WHERE rn <= 5;"},
    {"input": "Identifier les questions où la note la plus fréquente est 4.", "query": "SELECT q.question_id FROM (SELECT question_id, rating, COUNT(*) cnt FROM ratings GROUP BY question_id, rating) t JOIN (SELECT question_id, MAX(cnt) AS maxcnt FROM (SELECT question_id, rating, COUNT(*) cnt FROM ratings GROUP BY question_id, rating) s GROUP BY question_id) m ON t.question_id = m.question_id AND t.cnt = m.maxcnt WHERE t.rating = 4;"},
    {"input": "Donne le top 5 des respondents qui utilisent majoritairement la note 5.", "query": "SELECT respondent_id, SUM(CASE WHEN rating = 5 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS pct_5 FROM ratings GROUP BY respondent_id ORDER BY pct_5 DESC LIMIT 5;"},
    {"input": "Donne la liste des questions triées par catégorie puis par moyenne décroissante.", "query": "SELECT c.category_name, q.question_id, AVG(r.rating) AS avg_rating FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name, q.question_id ORDER BY c.category_name, avg_rating DESC;"},
    {"input": "Quelles questions ont reçu exactement X réponses (ex: 10).", "query": "SELECT q.question_id, COUNT(r.rating) AS cnt FROM questions q JOIN ratings r ON q.question_id = r.question_id GROUP BY q.question_id HAVING COUNT(r.rating) = 10;"},
    {"input": "Pour la catégorie 'Continuous improvement', calcule le pourcentage de réponses >=4.", "query": "SELECT 100.0 * SUM(CASE WHEN r.rating >= 4 THEN 1 ELSE 0 END) / COUNT(*) AS pct_ge_4 FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id WHERE c.category_name = 'Continuous improvement';"},
    {"input": "Donne pour chaque question la liste des respondents qui ont mis 1.", "query": "SELECT question_id, STRING_AGG(respondent_id::text, ',') AS respondents_with_1 FROM ratings WHERE rating = 1 GROUP BY question_id;"},
    {"input": "Pour chaque catégorie, affiche le nombre total de notes 2 et 3 combinées.", "query": "SELECT c.category_name, SUM(CASE WHEN r.rating IN (2,3) THEN 1 ELSE 0 END) AS cnt_2_3 FROM ratings r JOIN questions q ON r.question_id = q.question_id JOIN categories c ON q.category_id = c.category_id GROUP BY c.category_name;"},
    {"input": "Quel est le nombre total de répondants dans la table respondent ?",
     "query": "SELECT COUNT(*) AS total_respondents FROM respondent"},
    {"input": "Combien de répondants sont des hommes et combien sont des femmes ?",
     "query": "SELECT Gender, COUNT(*) AS count FROM respondent GROUP BY Gender"},
    {"input": "Quelle est la répartition des répondants par tranche d'âge (par exemple, 35-45, 45-55) ?",
     "query": "SELECT Age, COUNT(*) AS count FROM respondent GROUP BY Age"},
    {"input": "Quels sont les départements les plus représentés parmi les répondants ?",
     "query": "SELECT Department, COUNT(*) AS count FROM respondent GROUP BY Department ORDER BY count DESC"},
    {"input": "Combien de répondants occupent un poste de gestion (Management) ?",
     "query": "SELECT COUNT(*) AS management_count FROM respondent WHERE Department = 'Management'"},
    {"input": "Quelle est la distribution des répondants par secteur (par exemple, Manufacturing, Other, etc.) ?",
     "query": "SELECT Sector, COUNT(*) AS count FROM respondent GROUP BY Sector"},
    {"input": "Combien de répondants se trouvent dans la phase 'Pre-change' par rapport à 'Post-change' ?",
     "query": "SELECT Phase, COUNT(*) AS count FROM respondent WHERE Phase IN ('Pre-change', 'Post-change') GROUP BY Phase"},
    {"input": "Quelle est la maturité organisationnelle la plus courante parmi les répondants (Mature Organization, Growth Phase, etc.) ?",
     "query": "SELECT Maturity, COUNT(*) AS count FROM respondent GROUP BY Maturity ORDER BY count DESC LIMIT 1"},
    {"input": "Y a-t-il une corrélation entre le genre et la participation à la gestion ?",
     "query": "SELECT Gender, Management, COUNT(*) AS count FROM respondent GROUP BY Gender, Management"},
    {"input": "Quelle est la moyenne d'âge des répondants qui travaillent dans le secteur de la construction ?",
     "query": "SELECT AVG(Age) AS average_age FROM respondent WHERE Sector = 'Construction'"},
    {"input": "Quel est le score moyen de Score_Pr pour l’ensemble des répondants ?",
     "query": "SELECT AVG(Score_Pr) AS avg_score_pr FROM analyse;"},
    {"input": "Quel est le score moyen de Score_Co ?",
     "query": "SELECT AVG(Score_Co) AS avg_score_co FROM analyse;"},
    {"input": "Quel est le score moyen de Score_Op par rapport aux autres scores ?",
     "query": "SELECT AVG(Score_Op) AS avg_score_op, AVG(Score_Pr) AS avg_score_pr, AVG(Score_Co) AS avg_score_co, AVG(Score_Ad) AS avg_score_ad, AVG(Score_Ci) AS avg_score_ci FROM analyse;"},
    {"input": "Quel est le score moyen de KBICONSO ?",
     "query": "SELECT AVG(KBICONSO) AS avg_kbiconso FROM analyse;"},

    # Questions par cluster
    {"input": "Combien de répondants appartiennent au Cluster_Q = 1 ?",
     "query": "SELECT COUNT(*) FROM analyse WHERE Cluster_Q = 1;"},
    {"input": "Quel est le score moyen de chaque dimension dans le Cluster_Q = 2 ?",
     "query": "SELECT AVG(Score_Pr) AS avg_pr, AVG(Score_Co) AS avg_co, AVG(Score_Op) AS avg_op, AVG(Score_Ad) AS avg_ad, AVG(Score_Ci) AS avg_ci FROM analyse WHERE Cluster_Q = 2;"},
    {"input": "Quels sont les clusters existants et combien de répondants dans chacun ?",
     "query": "SELECT Cluster_Q, COUNT(*) AS nb_repondants FROM analyse GROUP BY Cluster_Q;"},
    {"input": "Quels sont les libellés NCluster_Q associés aux clusters ?",
     "query": "SELECT DISTINCT Cluster_Q, NCluster_Q FROM analyse;"},
    {
        "input": "Quels répondants appartiennent au Cluster_Q marqué comme 'Outlier' ?",
        "query": "SELECT * FROM analyse WHERE Cluster_Q = 'Outlier';"
    },
    {
        "input": "Combien de répondants sont considérés comme Outliers dans l'échantillon ?",
        "query": "SELECT COUNT(*) AS outlier_count FROM analyse WHERE Cluster_Q = 'Outlier';"
    },

    # Questions sur les déciles et quartiles
    {"input": "Combien de répondants sont dans le 1er décile de Score_Pr ?",
     "query": "SELECT COUNT(*) FROM analyse WHERE Score_Pr_decile = 1;"},
    {"input": "Quels répondants appartiennent au 4ème quartile de Score_Ad ?",
     "query": "SELECT respondent_id FROM analyse WHERE Score_Ad_quartiles = 4;"},
    {"input": "Quelle est la distribution des répondants par quartiles de KBICONSO ?",
     "query": "SELECT KBICONSO_quartiles, COUNT(*) AS nb_repondants FROM analyse GROUP BY KBICONSO_quartiles;"},
    {"input": "Quel est le score moyen de Score_Ci pour les répondants du décile 10 ?",
     "query": "SELECT AVG(Score_Ci) AS avg_score_ci FROM analyse WHERE Score_Ci_decile = 10;"},

    # Questions de comparaison
    {"input": "Quel est le score le plus élevé parmi Score_Pr, Score_Co, Score_Op, Score_Ad, Score_Ci ?",
     "query": "SELECT GREATEST(AVG(Score_Pr), AVG(Score_Co), AVG(Score_Op), AVG(Score_Ad), AVG(Score_Ci)) AS max_avg_score FROM analyse;"},
    {"input": "Quel est le score le plus bas de KBICONSO ?",
     "query": "SELECT MIN(KBICONSO) AS min_kbiconso FROM analyse;"},
    {"input": "Qui sont les top 5 répondants avec le score le plus élevé en Score_Pr ?",
     "query": "SELECT respondent_id, Score_Pr FROM analyse ORDER BY Score_Pr DESC LIMIT 5;"},
    {"input": "Quels répondants ont des scores supérieurs à 0.85 en Score_Ad ?",
     "query": "SELECT respondent_id, Score_Ad FROM analyse WHERE Score_Ad > 0.85;"},

    # Questions sur les probabilités
    {"input": "Quel est le taux minimal low_rate_pc moyen par cluster ?",
     "query": "SELECT Cluster_Q, AVG(low_rate_pc) AS avg_low_rate FROM analyse GROUP BY Cluster_Q;"},
    {"input": "Quel est le taux maximal high_rate_pc moyen des répondants ?",
     "query": "SELECT AVG(high_rate_pc) AS avg_high_rate FROM analyse;"},
    {"input": "Quels sont les répondants avec high_rate_pc > 95% ?",
     "query": "SELECT respondent_id, high_rate_pc FROM analyse WHERE high_rate_pc > 95;"},

    # Questions globales
    {"input": "Quel est le nombre total de répondants dans la table analyse ?",
     "query": "SELECT COUNT(*) AS total_repondants FROM analyse;"},
    {"input": "Quelle est la répartition des scores par dimension Score_Pr, Score_Co, Score_Op, Score_Ad, Score_Ci ?",
     "query": "SELECT AVG(Score_Pr) AS avg_pr, AVG(Score_Co) AS avg_co, AVG(Score_Op) AS avg_op, AVG(Score_Ad) AS avg_ad, AVG(Score_Ci) AS avg_ci FROM analyse;"},
    {"input": "Quelle est la distribution des clusters dans l’échantillon ?",
     "query": "SELECT Cluster_Q, COUNT(*) AS nb_repondants FROM analyse GROUP BY Cluster_Q;"},
    {"input": "quel est le kbiconso pour le dernier respondent",
     "query": "SELECT KBICONSO FROM analyse ORDER BY respondent_id DESC LIMIT 1;"},
    {"input": "donner moi le score moyen en adaptabilite",
     "query": "SELECT AVG(Score_Ad) AS moyenne_score_ad FROM analyse"},
    {"input": "donner moi le score moyen en proactivite",
     "query": "SELECT AVG(Score_Pr) AS moyenne_score_ad FROM analyse"},
    {"input": "donner moi le score moyen en Collaboration",
     "query": "SELECT AVG(Score_Co) AS moyenne_score_ad FROM analyse"},
    {"input": "donner moi le score moyen en Openness to feedback",
     "query": "SELECT AVG(Score_Op) AS moyenne_score_ad FROM analyse"},
    {"input": "donner moi le score moyen en Continuous improvement",
     "query": "SELECT AVG(Score_Ci) AS moyenne_score_ad FROM analyse"}

]

# Prompt setup with semantic similarity selector
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}\nSQLQuery:"), ("ai", "{query}")
])
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L12-v2")
example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples, embeddings=embeddings, vectorstore_cls=Chroma, k=2, input_keys=["input"]
)
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt, example_selector=example_selector, input_variables=["input", "top_k"]
)

# Final SQL generation prompt
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a MySQL expert. From a natural question, generate a syntactically correct MySQL query. "
               "Here are the table details: {table_info}. Below are some example mappings."),
    few_shot_prompt,
    MessagesPlaceholder(variable_name="messages"),
    ("human", "{input}")
])

# ------------------- SQL CLEANUP -------------------

def clean_sql_query(raw: str) -> str:
    """
    Clean raw LLM output into a valid SQL query.
    - Removes markdown/code fences.
    - Strips unwanted prefixes.
    - Extracts the first valid SELECT query.

    Args:
        raw (str): Raw output from LLM.

    Returns:
        str: Clean SQL query or error message.
    """
    try:
        if not isinstance(raw, str):
            return ""
        raw = re.sub(r"```sql|```", "", raw)  # remove markdown fences
        raw = re.sub(r"^(AI:|Human:|SQLQuery:)\s*", "", raw, flags=re.IGNORECASE | re.MULTILINE)
        match = re.search(r"SELECT.*?(?=;|$)", raw, re.IGNORECASE | re.DOTALL)
        if not match:
            raise ValueError("No valid SQL query found in output.")
        return match.group(0).strip()
    except Exception as e:
        return f"Query cleanup error: {str(e)}"

# ------------------- TABLE PROMPT & VALIDATION -------------------

table_example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{question}"),
    ("ai", "{output}")
])
table_few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=table_examples, example_prompt=table_example_prompt, input_variables=["question"]
)

table_details = get_table_details()
table_details_prompt = ChatPromptTemplate.from_messages([
    ("system", """Return ALL SQL table names that might be relevant for the user question.
The tables are:
{table_details}
Return in valid JSON format: { "name": ["table1", "table2"] }
Output ONLY JSON, nothing else."""),
    table_few_shot_prompt,
    ("human", "{question}")
])

def validate_table_output(raw_output):
    """
    Validate and normalize the raw LLM output for table selection.
    Ensures proper JSON format with a 'name' field.
    """
    try:
        parsed = json.loads(raw_output) if isinstance(raw_output, str) else {}
        if not isinstance(parsed, dict) or "name" not in parsed:
            return '{"name": []}'
        return raw_output
    except json.JSONDecodeError:
        return '{"name": []}'

parser = PydanticOutputParser(pydantic_object=Table)
table_chain = (
    table_details_prompt
    | llm
    | RunnableLambda(validate_table_output)
    | RunnableLambda(lambda x: parser.parse(x))
)

def get_tables(table_response: Table) -> List[str]:
    """Extract list of table names from a parsed Table object."""
    return table_response.name

select_table = {
    "question": itemgetter("input"),
    "table_details": itemgetter("table_details")
} | table_chain | get_tables

# ------------------- QUESTION REFORMULATION -------------------

contextualize_sql_prompt = ChatPromptTemplate.from_messages([
    ("system", "Based on chat history and the last user question, reformulate into a standalone SQL-ready question. "
               "If the question refers to a previous response (e.g., 'do the same for the previous one'), "
               "include the prior context. Do NOT execute, only reformulate."),
    MessagesPlaceholder("messages"),
    ("human", "{input}"),
])
reformulate_sql = contextualize_sql_prompt | llm

# ------------------- MAIN NL2SQL CHAIN -------------------

generate_query = (
    {
        "input": itemgetter("input"),
        "messages": itemgetter("messages"),
        "table_details": lambda x: x["table_details"]
    }
    | RunnablePassthrough.assign(reformulated_input=reformulate_sql)
    | {
        "question": lambda x: x["reformulated_input"].content,
        "messages": itemgetter("messages"),
        "table_details": itemgetter("table_details")
    }
    | create_sql_query_chain(llm, db, final_prompt)
)

execute_query = QuerySQLDatabaseTool(db=db)

def safe_execute_query(query):
    """
    Execute SQL query safely.
    - Blocks destructive queries (DROP, DELETE, UPDATE, INSERT).
    - Executes only SELECT queries.

    Args:
        query (str): SQL query.

    Returns:
        str | list: Query result or error message.
    """
    try:
        if re.search(r"\b(DROP|DELETE|UPDATE|INSERT)\b", query, re.IGNORECASE):
            raise ValueError("Destructive query detected.")
        result = execute_query.invoke(query)
        return result if result else "No results returned."
    except Exception as e:
        logger.error(f"safe_execute_query error: {str(e)}")
        return f"SQL execution error: {str(e)}"

answer_prompt = PromptTemplate.from_template(
    """
    Given the following:
    - Chat history: {messages}
    - User question: {question}
    - SQL query: {query}
    - SQL result: {result}

    Provide a natural language answer to the user.
    Answer:
    """
)

def validate_response(output):
    """Ensure a final response is returned; fallback to error message if empty."""
    if not output:
        return "Error: No valid answer generated. Please rephrase your question."
    return output

nl2sql_chain = (
    RunnablePassthrough.assign(table_names_to_use=select_table)
    | RunnablePassthrough.assign(query=generate_query | RunnableLambda(clean_sql_query))
        .assign(result=itemgetter("query") | RunnableLambda(safe_execute_query))
    | RunnablePassthrough.assign(
        question=itemgetter("input"),
        messages=itemgetter("messages")
    )
    | answer_prompt | llm | StrOutputParser() | RunnableLambda(validate_response)
)

# ------------------- CONVERSATION MEMORY -------------------

history = ChatMessageHistory()

# ------------------- EXPORTS -------------------

__all__ = ['nl2sql_chain', 'get_table_details', 'db', 'contextualize_sql_prompt']