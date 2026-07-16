"""
app.py
------
Terminal-based Context-Aware Customer Support RAG Bot.

Flow:
    1. Accept user_id and user_query.
    2. Look up the user in SQLite (users.db).
    3. Retrieve the most relevant chunks from the local Chroma vector store.
    4. Build the specified prompt (persona + context + question).
    5. Call Groq API (llama3-8b-8192) to generate the answer.
    6. Print the response, with error handling at every stage.

Run:
    python app.py
"""

import os
import sqlite3
import sys
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from groq import Groq, APIError, APIConnectionError, RateLimitError

load_dotenv()

DB_PATH = "users.db"
PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-20b"
TOP_K = 3
RELEVANCE_DISTANCE_THRESHOLD = 1.3  # lower cosine distance = more relevant

NOT_ENOUGH_INFO_MSG = (
    "I do not have enough information in the provided knowledge base to answer this."
)


# ---------------------------------------------------------------------------
# User lookup
# ---------------------------------------------------------------------------
def get_user(user_id):
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(
            f"'{DB_PATH}' not found. Run `python create_db.py` first."
        )

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT name, membership_tier FROM users WHERE user_id = ?", (user_id,)
    )
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return None
    return {"name": row[0], "membership_tier": row[1]}


# ---------------------------------------------------------------------------
# Vector store retrieval
# ---------------------------------------------------------------------------
def load_vector_store():
    if not os.path.isdir(PERSIST_DIR):
        raise FileNotFoundError(
            f"Vector store '{PERSIST_DIR}' not found. Run `python ingest.py` first."
        )
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)


def retrieve_context(vector_store, user_query, k=TOP_K):
    results = vector_store.similarity_search_with_score(user_query, k=k)
    if not results:
        return None

    # Filter out chunks that are too dissimilar to be actually relevant.
    relevant_chunks = [doc.page_content for doc, score in results if score <= RELEVANCE_DISTANCE_THRESHOLD]

    if not relevant_chunks:
        return None

    return "\n\n".join(relevant_chunks)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
def build_prompt(name, membership_tier, retrieved_chunks, user_query):
    return f"""You are an AI customer support assistant.

You are speaking with:
Name: {name}
Membership Tier: {membership_tier}

Answer the user's question using only the context provided below.
If the answer is not available in the context, say:
"I do not have enough information in the provided knowledge base to answer this."

Context:
{retrieved_chunks}

User Question:
{user_query}

Answer:"""


# ---------------------------------------------------------------------------
# Groq LLM call
# ---------------------------------------------------------------------------
def generate_answer(prompt):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return (
            "ERROR: GROQ_API_KEY is not set. "
            "Please set it in your .env file (see .env.example)."
        )

    client = Groq(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    except RateLimitError:
        return "ERROR: Groq API rate limit reached. Please wait a moment and try again."
    except APIConnectionError:
        return "ERROR: Could not connect to Groq API. Please check your internet connection."
    except APIError as e:
        return f"ERROR: Groq API returned an error: {e}"
    except Exception as e:
        return f"ERROR: An unexpected error occurred while generating the answer: {e}"


# ---------------------------------------------------------------------------
# Core pipeline (used by both terminal loop and can be imported for tests)
# ---------------------------------------------------------------------------
def answer_query(vector_store, user_id, user_query):
    # 1. Validate user
    try:
        user = get_user(user_id)
    except FileNotFoundError as e:
        return str(e)

    if user is None:
        return "User not found. Please enter a valid user_id."

    # 2. Retrieve context
    retrieved_chunks = retrieve_context(vector_store, user_query)
    if not retrieved_chunks:
        return NOT_ENOUGH_INFO_MSG

    # 3. Build prompt
    prompt = build_prompt(
        user["name"], user["membership_tier"], retrieved_chunks, user_query
    )

    # 4. Generate answer
    return generate_answer(prompt)


# ---------------------------------------------------------------------------
# Terminal chatbot loop
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("NimbusCart RAG Customer Support Bot")
    print("Type 'exit' at any prompt to quit.")
    print("=" * 60)

    try:
        vector_store = load_vector_store()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    while True:
        user_id_input = input("\nEnter user_id: ").strip()
        if user_id_input.lower() == "exit":
            break
        if not user_id_input.isdigit():
            print("Please enter a numeric user_id.")
            continue
        user_id = int(user_id_input)

        user_query = input("Enter your question: ").strip()
        if user_query.lower() == "exit":
            break
        if not user_query:
            print("Please enter a non-empty question.")
            continue

        answer = answer_query(vector_store, user_id, user_query)
        print("\n--- Response ---")
        print(answer)
        print("----------------")


if __name__ == "__main__":
    main()
