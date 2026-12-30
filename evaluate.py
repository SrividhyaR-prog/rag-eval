"""Run the RAG app over the LangSmith dataset as an experiment.

Scores per example:
  retrieval:  precision@K, recall@K, MRR
  generation: faithfulness, correctness, completeness, answer relevance (Grok as judge)
  system:     latency (ms), total tokens
Results appear in LangSmith under Datasets & Experiments and are saved to results.db.
"""
import json
import sqlite3
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langsmith import evaluate

from rag import GROK_MODEL, answer, check_llm, get_llm

K = 3
DATASET_NAME = "contract-rag-eval"
DB_PATH = Path(__file__).parent / "results.db"

JUDGE_PROMPT = """Grade this RAG answer. Return ONLY a JSON object with boolean keys:
"faithful": every claim in the answer is supported by the context.
"correct": the answer matches the reference answer in meaning.
"complete": the answer covers all key points of the reference answer.
"relevant": the answer addresses the question that was asked.

Question: {question}
Context: {context}
Answer: {answer}
Reference answer: {reference}"""


@lru_cache(maxsize=512)
def judge_all(question, context, answer_text, reference):
    """One Grok judge call per example; cached so each metric reuses it."""
    if not answer_text.strip():
        return {k: False for k in ("faithful", "correct", "complete", "relevant")}
    resp = get_llm().chat.completions.create(
        model=GROK_MODEL,
        temperature=0,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, context=context, answer=answer_text, reference=reference)}],
    )
    text = resp.choices[0].message.content
    try:
        parsed = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        parsed = {}
    return {k: bool(parsed.get(k, False)) for k in ("faithful", "correct", "complete", "relevant")}


def rag_target(inputs):
    start = time.perf_counter()
    error = None
    try:
        ans, ids, docs, tokens = answer(inputs["question"], K)
    except Exception as exc:
        ans, ids, docs, tokens = "", [], [], 0
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "answer": ans,
        "retrieved_ids": ids,
        "context": "\n".join(docs),
        "latency_ms": latency_ms,
        "total_tokens": tokens,
        "error": error,
    }


# ---- Retrieval evaluators ----
def _relevant(example):
    return set(example.outputs.get("relevant_ids") or [])


def precision_at_k(run, example):
    relevant = _relevant(example)
    if not relevant:
        return {"key": f"precision_at_{K}", "score": None}
    top = run.outputs["retrieved_ids"][:K]
    return {"key": f"precision_at_{K}", "score": sum(i in relevant for i in top) / K}


def recall_at_k(run, example):
    relevant = _relevant(example)
    if not relevant:
        return {"key": f"recall_at_{K}", "score": None}
    top = run.outputs["retrieved_ids"][:K]
    return {"key": f"recall_at_{K}", "score": sum(i in relevant for i in top) / len(relevant)}


def mrr(run, example):
    relevant = _relevant(example)
    if not relevant:
        return {"key": "mrr", "score": None}
    score = 0.0
    for rank, rid in enumerate(run.outputs["retrieved_ids"], start=1):
        if rid in relevant:
            score = 1 / rank
            break
    return {"key": "mrr", "score": score}


# ---- Generation evaluators (LLM as judge) ----
def _judge(run, example, metric):
    o = run.outputs
    verdict = judge_all(example.inputs["question"], o["context"], o["answer"],
                        example.outputs["reference_answer"])
    return {"key": metric, "score": int(verdict[metric_field[metric]])}


metric_field = {"faithfulness": "faithful", "correctness": "correct",
                "completeness": "complete", "answer_relevance": "relevant"}


def faithfulness(run, example):
    return _judge(run, example, "faithfulness")


def correctness(run, example):
    return _judge(run, example, "correctness")


def completeness(run, example):
    return _judge(run, example, "completeness")


def answer_relevance(run, example):
    return _judge(run, example, "answer_relevance")


# ---- Storage ----
def save_to_db(experiment, rows):
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS eval_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment TEXT, created_at TEXT, question TEXT, retrieved_ids TEXT,
        precision_at_3 REAL, recall_at_3 REAL, mrr REAL,
        faithfulness REAL, correctness REAL, completeness REAL, answer_relevance REAL,
        latency_ms REAL, total_tokens INTEGER)""")
    con.executemany("""INSERT INTO eval_results (experiment, created_at, question, retrieved_ids,
        precision_at_3, recall_at_3, mrr, faithfulness, correctness, completeness,
        answer_relevance, latency_ms, total_tokens)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
    con.commit()
    con.close()


def main():
    try:
        check_llm()
    except Exception as exc:
        raise SystemExit(f"Groq API check failed, nothing was run: {exc}")

    experiment = f"contract-rag-{datetime.now():%Y%m%d-%H%M%S}"
    results = evaluate(
        rag_target,
        data=DATASET_NAME,
        evaluators=[precision_at_k, recall_at_k, mrr,
                    faithfulness, correctness, completeness, answer_relevance],
        experiment_prefix=experiment,
        max_concurrency=1,  # keep requests gentle on rate limits
    )

    rows = []
    created = datetime.now().isoformat(timespec="seconds")
    for item in results:
        run, example = item["run"], item["example"]
        scores = {r.key: r.score for r in item["evaluation_results"]["results"]}
        if run.outputs.get("error"):
            print(f"Target error for '{example.inputs['question'][:40]}': {run.outputs['error']}")
        rows.append((
            experiment, created, example.inputs["question"],
            json.dumps(run.outputs["retrieved_ids"]),
            scores.get(f"precision_at_{K}"), scores.get(f"recall_at_{K}"), scores.get("mrr"),
            scores.get("faithfulness"), scores.get("correctness"),
            scores.get("completeness"), scores.get("answer_relevance"),
            run.outputs["latency_ms"], run.outputs["total_tokens"],
        ))
    save_to_db(experiment, rows)
    print(f"Experiment '{experiment}': {len(rows)} examples scored.")
    print("Saved to results.db. View with: python show_results.py")
    print("Or open LangSmith > Datasets & Experiments > contract-rag-eval.")


if __name__ == "__main__":
    main()
