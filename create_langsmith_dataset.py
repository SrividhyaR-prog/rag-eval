"""Upload the test set from dataset_examples.py to LangSmith.

Requires LANGSMITH_API_KEY in the environment.
Optional: LANGSMITH_DATASET to choose the dataset name.
Optional: LANGSMITH_WORKSPACE_ID for org-scoped API keys.
"""
import os

from dotenv import load_dotenv
from langsmith import Client
from langsmith.utils import LangSmithError

from dataset_examples import EXAMPLES

DATASET_NAME = "contract-rag-eval"

load_dotenv()


def main():
    client = Client(workspace_id=os.getenv("LANGSMITH_WORKSPACE_ID"))
    try:
        dataset_exists = client.has_dataset(dataset_name=DATASET_NAME)
    except LangSmithError as exc:
        if "403" in str(exc) or "Forbidden" in str(exc):
            raise SystemExit(
                "LangSmith denied the request. Verify that LANGSMITH_API_KEY is active "
                "and has dataset read/write access, and that LANGSMITH_ENDPOINT points "
                "to the region hosting the account."
            ) from exc
        raise

    if dataset_exists:
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
        existing = {ex.inputs["question"] for ex in client.list_examples(dataset_id=dataset.id)}
        new_examples = [e for e in EXAMPLES if e["question"] not in existing]
        if not new_examples:
            print(f"Dataset '{DATASET_NAME}' is already up to date.")
            return
    else:
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="Q&A pairs over the sample contract, with labeled relevant chunks.",
        )
        new_examples = EXAMPLES

    client.create_examples(
        dataset_id=dataset.id,
        inputs=[{"question": e["question"]} for e in new_examples],
        outputs=[{"reference_answer": e["reference_answer"],
                  "relevant_ids": e["relevant_ids"]} for e in new_examples],
    )
    print(f"Added {len(new_examples)} example(s) to '{DATASET_NAME}'.")


if __name__ == "__main__":
    main()
