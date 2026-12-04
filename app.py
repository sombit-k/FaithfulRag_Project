import json
import pandas as pd
import matplotlib.pyplot as plt

from src.document_loader import (
    load_documents,
    split_documents
)

from src.retrieval import Retriever

from src.rag_pipeline import (
    baseline_rag,
    context_only_rag,
    proposed_rag
)

from src.evaluate import (
    exact_match,
    token_f1
)


# 1. Load documents

documents = load_documents(
    "data/documents"
)

chunks = split_documents(documents)


# 2. Build retrieval index

retriever = Retriever()

retriever.build_index(chunks)


# 3. Load test questions

with open(
    "data/test_questions.json",
    "r",
    encoding="utf-8"
) as f:

    questions = json.load(f)


results = []


# 4. Run experiments

for item in questions:

    question = item["question"]

    expected = item["answer"]

    contexts = retriever.retrieve(
        question,
        top_k=5
    )

    print("\nQUESTION:", question)

    baseline = baseline_rag(
        question,
        contexts
    )

    context_only = context_only_rag(
        question,
        contexts
    )

    proposed = proposed_rag(
        question,
        contexts
    )

    print("\nBASELINE:", baseline)

    print("\nCONTEXT ONLY:", context_only)

    print("\nPROPOSED:", proposed)

    for method, prediction in [
        ("Baseline RAG", baseline),
        ("Context-Only RAG", context_only),
        ("Proposed FaithfulRAG", proposed)
    ]:

        results.append({

            "Question": question,

            "Method": method,

            "Expected Answer": expected,

            "Prediction": prediction,

            "Exact Match": exact_match(
                prediction,
                expected
            ),

            "F1 Score": token_f1(
                prediction,
                expected
            ),

            "Conflict": item["conflict"]

        })


# 5. Save results

df = pd.DataFrame(results)

df.to_csv(
    "results/evaluation_results.csv",
    index=False
)


# 6. Calculate average metrics

summary = df.groupby("Method")[
    ["Exact Match", "F1 Score"]
].mean() * 100

print("\nFINAL RESULTS")

print(summary)


# 7. Generate comparison graph

summary.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title(
    "Comparison of RAG Approaches"
)

plt.ylabel("Score (%)")

plt.xlabel("RAG Method")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "results/comparison_graph.png"
)

plt.show()