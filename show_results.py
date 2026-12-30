"""Print the latest experiment from results.db: per-question scores and averages."""
import sqlite3
import sys
from pathlib import Path

DB_PATH = Path(__file__).parent / "results.db"


def fmt(v):
    if v is None:
        return "  -  "
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def main():
    if not DB_PATH.exists():
        sys.exit("No results.db yet. Run evaluate.py first.")
    con = sqlite3.connect(DB_PATH)
    latest = con.execute("SELECT experiment FROM eval_results ORDER BY id DESC LIMIT 1").fetchone()
    if not latest:
        sys.exit("results.db is empty. Run evaluate.py first.")
    experiment = latest[0]

    rows = con.execute("""SELECT question, precision_at_3, recall_at_3, mrr, faithfulness,
        correctness, completeness, answer_relevance, latency_ms, total_tokens
        FROM eval_results WHERE experiment = ? ORDER BY id""", (experiment,)).fetchall()

    print(f"Experiment: {experiment}\n")
    print(f"{'question':42} {'P@3':>5} {'R@3':>5} {'MRR':>5} {'faith':>5} {'corr':>5} "
          f"{'compl':>5} {'relev':>5} {'ms':>8} {'tokens':>7}")
    for r in rows:
        print(f"{r[0][:42]:42} " + " ".join(f"{fmt(v):>5}" for v in r[1:8])
              + f" {fmt(r[8] and round(r[8])):>8} {fmt(r[9]):>7}")

    avg = con.execute("""SELECT AVG(precision_at_3), AVG(recall_at_3), AVG(mrr), AVG(faithfulness),
        AVG(correctness), AVG(completeness), AVG(answer_relevance), AVG(latency_ms), AVG(total_tokens)
        FROM eval_results WHERE experiment = ?""", (experiment,)).fetchone()
    labels = ["precision@3", "recall@3", "MRR", "faithfulness", "correctness",
              "completeness", "answer relevance", "avg latency (ms)", "avg tokens"]
    print("\nAverages")
    for label, value in zip(labels, avg):
        print(f"  {label:20} {fmt(round(value, 3)) if value is not None else '-'}")
    con.close()


if __name__ == "__main__":
    main()
