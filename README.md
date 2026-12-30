# RAG Evaluation with Grok API, Chroma, and LangSmith

A RAG app over a sample contract, with a full evaluation pack: retrieval, generation, and system metrics, tracked in LangSmith and stored in a local database.

## Setup
    pip install -r requirements.txt
    export XAI_API_KEY=your_xai_key
    export GROK_MODEL=grok-4.3                 # confirm the current model name at docs.x.ai
    export LANGSMITH_API_KEY=your_langsmith_key
    export LANGSMITH_TRACING=true

## Steps
1. Upload the test set to LangSmith:
       python create_langsmith_dataset.py
2. Run the evaluation experiment:
       python evaluate.py
3. See the results in the terminal:
       python show_results.py
4. See the results in LangSmith: Datasets & Experiments > contract-rag-eval.

## Metrics
- Retrieval: precision@3, recall@3, MRR (against labeled relevant chunk IDs)
- Generation (LLM judge, Grok): faithfulness, correctness, completeness, answer relevance
- Hallucination rate: 1 minus the average faithfulness score
- System: latency (ms) and total tokens per question

## Where the results are stored
- LangSmith: each experiment, with per-example scores and traces.
- results.db (SQLite): table `eval_results`, one row per question per experiment. Open it with DB Browser for SQLite, or run `python show_results.py`.

## Improving the loop
Change one thing at a time (chunk size, K, the prompt, or the model), rerun evaluate.py, and compare experiments.
