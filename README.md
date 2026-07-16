# NimbusCart RAG Customer Support Bot

A Retrieval-Augmented Generation (RAG) chatbot that answers customer
support questions using a company FAQ document, personalized with each
user's name and membership tier stored in SQLite.
\*\*Note:\*\* The assessment specified `llama3-8b-8192`, but Groq has since

decommissioned this model. It has been replaced with `openai/gpt-oss-20b`,

Groq's currently recommended lightweight model, with no other pipeline

changes required.

## Tech Stack

* Python 3.10+
* LangChain
* Groq API (`openai/gpt-oss-20b`)
* SQLite
* Chroma (local vector store)
* HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (free, local embeddings)

## Project Structure

```
.
├── ingest.py          # Chunks company\_faq.txt and builds the Chroma vector store
├── app.py              # Main chatbot (terminal loop)
├── create\_db.py         # Creates and seeds users.db
├── company\_faq.txt       # Sample knowledge base
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1\. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\\Scripts\\activate
```

### 2\. Install dependencies

```bash
pip install -r requirements.txt
```

### 3\. Set your Groq API key

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
```

Edit `.env`:

```
GROQ\_API\_KEY=your\_actual\_groq\_api\_key
```

Get a free key at https://console.groq.com

### 4\. Create and seed the database

```bash
python create\_db.py
```

This creates `users.db` with three sample users:

|user\_id|name|membership\_tier|
|-|-|-|
|101|Riya Sharma|Gold|
|102|Aman Verma|Silver|
|103|Neha Iyer|Platinum|

### 5\. Build the vector store

```bash
python ingest.py
```

This reads `company\_faq.txt`, splits it into \~500-character overlapping
chunks, embeds them locally with a HuggingFace model, and saves the
result into a `chroma\_db/` folder. The first run will download the
embedding model (\~90MB), which requires internet access once.

### 6\. Run the chatbot

```bash
python app.py
```

You'll be prompted for a `user\_id` and a question, in a loop. Type
`exit` at either prompt to quit.

## Sample Test Cases

```
user\_id: 101
question: What is the refund policy?
-> Answers using the refund policy section, mentioning Riya's Gold-tier
   extended return window.

user\_id: 103
question: Do I get premium customer support?
-> Answers using the Premium Customer Support section, confirming
   Neha's Platinum-tier eligibility.

user\_id: 999
question: What are my benefits?
-> User not found. Please enter a valid user\_id.

user\_id: 102
question: Can I cancel my account?
-> Answers using only the Account Cancellation section.
```

## Error Handling

* **Invalid user\_id** → `"User not found. Please enter a valid user\_id."`
* **No relevant context retrieved** → `"I do not have enough information in the provided knowledge base to answer this."`
* **Missing GROQ\_API\_KEY** → clear message telling you to set it in `.env`
* **Groq API errors / rate limits** → caught and shown as a readable
message instead of crashing the app

## Notes on Design Choices

* **Chunking**: `RecursiveCharacterTextSplitter` with 500-character chunks
and 100-character overlap balances retrieval precision with enough
surrounding context per chunk.
* **Relevance filtering**: retrieved chunks are filtered by a distance
threshold so that off-topic questions correctly trigger the
"not enough information" response instead of hallucinating from
loosely related chunks.
* **Personalization**: the user's name and membership tier are injected
directly into the system-style instructions, so the model naturally
tailors tier-specific details (e.g., only Platinum users are told
about Premium Support) based on what's actually in the retrieved FAQ
context — not from tier logic hardcoded in Python.

