# RAG Evaluation with Groq, ChromaDB, and LangSmith

A Python RAG evaluation project for answering questions about a sample contract. It measures retrieval quality, generation quality, latency, and token usage, records experiments in LangSmith, and saves results to a local SQLite database.

## Prerequisites

- Python 3.10 or newer
- A Groq API key
- A LangSmith API key

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_TRACING=true
```

`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-20b`. The model can be changed to one available on your Groq account.

## Run the evaluation

1. Upload the contract Q&A examples to LangSmith:

   ```bash
   python create_langsmith_dataset.py
   ```

2. Run the RAG evaluation experiment:

   ```bash
   python evaluate.py
   ```

3. Print the latest experiment from the local database:

   ```bash
   python show_results.py
   ```

4. Open LangSmith under **Datasets & Experiments > contract-rag-eval** to inspect traces and experiment results.

## Project flow

- `data/contract.txt` contains the source contract.
- `rag.py` splits the contract into paragraph chunks, creates a persistent ChromaDB collection, retrieves relevant chunks, and generates answers with Groq.
- `dataset_examples.py` provides labeled questions, reference answers, and relevant chunk IDs.
- `create_langsmith_dataset.py` uploads the examples to LangSmith.
- `evaluate.py` runs the experiment and calculates retrieval, generation, latency, and token metrics.
- `show_results.py` prints the latest experiment and averages from `results.db`.

## Metrics

- Retrieval: precision@3, recall@3, and MRR against labeled relevant chunk IDs.
- Generation: faithfulness, correctness, completeness, and answer relevance, scored by an LLM judge.
- System: latency in milliseconds and total tokens per question.

## Where the results are stored

- LangSmith stores each experiment with per-example scores and traces.
- `results.db` stores the `eval_results` table, with one row per question per experiment.
- `chroma_db/` stores the persistent local vector database.

Local runtime files and virtual environments are excluded from Git by `.gitignore`.

## Improving the loop

Change one thing at a time (chunk size, K, the prompt, or the model), rerun evaluate.py, and compare experiments.
