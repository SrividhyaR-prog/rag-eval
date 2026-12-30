"""Labeled test set for the contract RAG app.

Each example has a question, a reference answer, and the IDs of the
chunks that should be retrieved (see data/contract.txt, paragraphs p1 to p6).
"""

EXAMPLES = [
    {
        "question": "How many days does the client have to pay an invoice?",
        "reference_answer": "Within 30 days of receipt.",
        "relevant_ids": ["p1"],
    },
    {
        "question": "What interest applies to late payments?",
        "reference_answer": "1.5% per month.",
        "relevant_ids": ["p1"],
    },
    {
        "question": "How long does confidentiality last after termination?",
        "reference_answer": "Three years after termination.",
        "relevant_ids": ["p2"],
    },
    {
        "question": "How much notice is required to terminate the agreement?",
        "reference_answer": "60 days written notice.",
        "relevant_ids": ["p3"],
    },
    {
        "question": "What caps the provider's liability?",
        "reference_answer": "The fees paid by the client in the twelve months before the claim.",
        "relevant_ids": ["p4"],
    },
    {
        "question": "Which state's law governs the agreement?",
        "reference_answer": "The State of Delaware.",
        "relevant_ids": ["p5"],
    },
    {
        "question": "What uptime is guaranteed, and what happens if it is missed?",
        "reference_answer": "99.5% monthly uptime; a service credit of 5% of that month's fees for each missed target.",
        "relevant_ids": ["p6"],
    },
    {
        "question": "Does the contract mention a non-compete clause?",
        "reference_answer": "No. The contract does not mention a non-compete clause.",
        "relevant_ids": [],
    },
    {
        "question": "What is the warranty period for the services?",
        "reference_answer": "The contract does not specify a warranty period.",
        "relevant_ids": [],
    },
    {
        "question": "Which law governs the agreement, and how long does confidentiality last?",
        "reference_answer": "Delaware law governs the agreement. Confidentiality lasts for the term and three years after termination.",
        "relevant_ids": ["p5", "p2"],
    },
    {
        "question": "How quickly must the client pay an invoice after receiving it?",
        "reference_answer": "Within 30 days of receipt.",
        "relevant_ids": ["p1"],
    },
]
