"""Compare two evaluation experiments stored in results.db."""
import sqlite3
import sys
from pathlib import Path

DB_PATH = Path(__file__).parent / "results.db"
METRICS = [
    ("precision@3", "precision_at_3", True),
    ("recall@3", "recall_at_3", True),
    ("MRR", "mrr", True),
    ("faithfulness", "faithfulness", True),
    ("correctness", "correctness", True),
    ("completeness", "completeness", True),
    ("answer relevance", "answer_relevance", True),
    ("avg latency (ms)", "latency_ms", False),
    ("avg tokens", "total_tokens", False),
]
QUALITY_COLUMNS = [
    "recall_at_3", "mrr", "faithfulness", "correctness",
    "completeness", "answer_relevance",
]


def experiments(con):
    return [r[0] for r in con.execute(
        "SELECT experiment FROM eval_results GROUP BY experiment ORDER BY MIN(id)"
    )]


def averages(con, experiment):
    cols = ", ".join(f"AVG({col})" for _, col, _ in METRICS)
    values = con.execute(
        f"SELECT {cols} FROM eval_results WHERE experiment = ?", (experiment,)
    ).fetchone()
    return {label: value for (label, _, _), value in zip(METRICS, values)}


def per_question(con, experiment):
    cols = ", ".join(QUALITY_COLUMNS)
    rows = con.execute(
        f"SELECT question, {cols} FROM eval_results WHERE experiment = ?", (experiment,)
    ).fetchall()
    return {r[0]: dict(zip(QUALITY_COLUMNS, r[1:])) for r in rows}


def fmt(value):
    return "-" if value is None else f"{value:.2f}"


def main():
    if not DB_PATH.exists():
        sys.exit("No results.db yet. Run evaluate.py first.")
    con = sqlite3.connect(DB_PATH)
    names = experiments(con)
    if len(names) < 2:
        sys.exit("Need at least two experiments to compare.")

    base, candidate = (sys.argv[1], sys.argv[2]) if len(sys.argv) == 3 else names[-2:]
    print(f"Baseline:  {base}\nCandidate: {candidate}\n")
    baseline, candidate_avg = averages(con, base), averages(con, candidate)
    print(f"{'metric':18} {'baseline':>10} {'candidate':>10} {'change':>10}  verdict")
    for label, _, higher_better in METRICS:
        old, new = baseline[label], candidate_avg[label]
        if old is None or new is None:
            print(f"{label:18} {fmt(old):>10} {fmt(new):>10} {'-':>10}")
            continue
        diff = new - old
        verdict = "same" if abs(diff) < 1e-9 else (
            "better" if (diff > 0) == higher_better else "worse"
        )
        print(f"{label:18} {old:>10.2f} {new:>10.2f} {diff:>+10.2f}  {verdict}")

    old_rows, new_rows = per_question(con, base), per_question(con, candidate)
    regressions, fixes = [], []
    for question in old_rows:
        if question not in new_rows:
            continue
        for column in QUALITY_COLUMNS:
            old, new = old_rows[question][column], new_rows[question][column]
            if old is None or new is None or old == new:
                continue
            (regressions if new < old else fixes).append((question, column, old, new))

    print("\nFixed:" if fixes else "\nFixed: none")
    for question, column, old, new in fixes:
        print(f"  {question[:55]:55} {column:18} {fmt(old)} -> {fmt(new)}")
    print("\nRegressions:" if regressions else "\nRegressions: none")
    for question, column, old, new in regressions:
        print(f"  {question[:55]:55} {column:18} {fmt(old)} -> {fmt(new)}")
    con.close()


if __name__ == "__main__":
    main()
