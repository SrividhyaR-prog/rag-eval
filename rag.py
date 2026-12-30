import os
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from openai import OpenAI

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "data" / "contract.txt"
DB_DIR = BASE_DIR / "chroma_db"
GROK_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")


def load_chunks(path=DATA_FILE):
    """Split the contract into paragraph chunks with ids p1, p2, ..."""
    paragraphs = [p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if p.strip()]
    return {f"p{i}": text for i, text in enumerate(paragraphs, start=1)}


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = client.get_or_create_collection("contract", embedding_function=embed_fn)
    if collection.count() == 0:
        chunks = load_chunks()
        collection.add(ids=list(chunks), documents=list(chunks.values()))
    return collection


@lru_cache(maxsize=1)
def get_llm():
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    if not key.startswith("gsk_"):
        raise RuntimeError("GROQ_API_KEY does not look like a Groq key.")
    # wrap_openai records every call (including token usage) in LangSmith
    return wrap_openai(OpenAI(api_key=key, base_url=GROQ_BASE_URL))


def check_llm():
    """One tiny call so a bad key fails before the experiment starts."""
    get_llm().chat.completions.create(
        model=GROK_MODEL,
        messages=[{"role": "user", "content": "ping"}],
        max_tokens=5,
    )


def retrieve(question, k=3):
    res = get_collection().query(query_texts=[question], n_results=k)
    return res["ids"][0], res["documents"][0]


@traceable(name="rag_answer")
def answer(question, k=3):
    """Returns (answer_text, retrieved_ids, retrieved_docs, total_tokens)."""
    ids, docs = retrieve(question, k)
    context = "\n\n".join(f"[{i}] {d}" for i, d in zip(ids, docs))
    resp = get_llm().chat.completions.create(
        model=GROK_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": "Answer only from the context. If the context does not contain the answer, say so. Cite chunk ids in brackets, like [p1]."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    tokens = resp.usage.total_tokens if resp.usage else 0
    return resp.choices[0].message.content, ids, docs, tokens
