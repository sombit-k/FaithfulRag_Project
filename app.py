
import os
import json
import pandas as pd
import matplotlib.pyplot as plt

from src.document_loader import (
    load_documents,
    split_documents
)

from src.retrieval import Retriever

from src.rag_pipeline import (
    experiment_rag,
    EXPERIMENTS
)

from src.evaluate import (
    exact_match,
    answer_match,
    token_metrics,
    conflict_accuracy,
    detect_conflict_label,
    temporal_coverage,
    provenance_coverage,
    citation_coverage
)

# =========================================
# SETTINGS
# =========================================

RESULTS_DIR = "results"

TOP_K = 6

# Start with 2 questions because your laptop
# has 8 GB RAM and an Intel i5.
#
# After testing, change this to None
# to run all questions.

MAX_QUESTIONS = 2

os.makedirs(RESULTS_DIR, exist_ok=True)

# =========================================
# 1. LOAD DOCUMENTS
# =========================================

print("\nLoading documents...")

documents = load_documents("data")

chunks = split_documents(documents)

print("Documents loaded:", len(documents))

print("Chunks created:", len(chunks))

# =========================================
# 2. BUILD VECTOR INDEX
# =========================================

print("\nBuilding retrieval index...")

retriever = Retriever()

retriever.build_index(chunks)

print("Retrieval index ready.")

# =========================================
# 3. LOAD TEST DATASET
# =========================================

with open(
    "data/test_questions.json",
    "r",
    encoding="utf-8"
) as file:

    questions = json.load(file)

if MAX_QUESTIONS is not None:
    questions = questions[:MAX_QUESTIONS]

print("\nQuestions selected:", len(questions))

# =========================================
# 4. EXPERIMENT CONFIGURATIONS
# =========================================

results = []

experiment_ids = list(EXPERIMENTS.keys())

# =========================================
# 5. RUN E1 TO E5
# =========================================

for question_number, item in enumerate(
    questions,
    start=1
):

    question = item["question"]

    expected = item["answer"]

    print("\n" + "=" * 65)

    print(
        f"QUESTION {question_number}: {question}"
    )

    print("=" * 65)

    # Same retrieved context for every experiment

    contexts = retriever.retrieve(
        question,
        top_k=TOP_K
    )

    for experiment_id in experiment_ids:

        config = EXPERIMENTS[experiment_id]

        print(
            f"\nRunning {experiment_id}: "
            f"{config['name']}"
        )

        output = experiment_rag(
            question,
            contexts,
            experiment_id
        )

        prediction = output["prediction"]

        # Answer metrics

        token_result = token_metrics(
            prediction,
            expected
        )

        # Conflict metrics

        conflict_label = detect_conflict_label(
            prediction
        )

        if config["conflict"]:

            conflict_score = conflict_accuracy(
                prediction,
                item["conflict"]
            )

        else:

            conflict_score = None

        # Temporal metrics

        temporal_score = temporal_coverage(
            prediction,
            item.get("expected_temporal_terms", [])
        )

        # Provenance metrics

        provenance_score = provenance_coverage(
            prediction,
            item.get("expected_source_ids", [])
        )

        # Citation metrics

        citation_score = citation_coverage(
            prediction,
            contexts
        )

        row = {

            "Question": question,

            "Case Type": item.get(
                "case_type",
                "Unspecified"
            ),

            "Experiment": experiment_id,

            "Configuration": config["name"],

            "Expected Answer": expected,

            "Prediction": prediction,

            "Exact Match": exact_match(
                prediction,
                expected
            ),

            "Answer Match": answer_match(
                prediction,
                expected
            ),

            "Token Precision": token_result["precision"],

            "Token Recall": token_result["recall"],

            "Token F1": token_result["f1"],

            "Conflict Detection Accuracy": conflict_score,

            "Conflict Label": conflict_label,

            "Temporal Coverage": temporal_score,

            "Provenance Coverage": provenance_score,

            "Citation Coverage": citation_score,

            "Response Time (seconds)": output["response_time"]

        }

        results.append(row)

        print("\nFinal Answer:")

        print(prediction)

        print(
            "Response time:",
            output["response_time"],
            "seconds"
        )

# =========================================
# 6. SAVE INDIVIDUAL RESULTS
# =========================================

df = pd.DataFrame(results)

df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "ablation_results.csv"
    ),
    index=False
)

# =========================================
# 7. CALCULATE EXPERIMENT SUMMARY
# =========================================

metric_columns = [

    "Exact Match",

    "Answer Match",

    "Token Precision",

    "Token Recall",

    "Token F1",

    "Conflict Detection Accuracy",

    "Temporal Coverage",

    "Provenance Coverage",

    "Citation Coverage",

    "Response Time (seconds)"

]

summary = df.groupby(
    ["Experiment", "Configuration"]
)[metric_columns].mean()

# Convert scores to percentage.
# Keep response time in seconds.

percentage_columns = [

    "Exact Match",

    "Answer Match",

    "Token Precision",

    "Token Recall",

    "Token F1",

    "Conflict Detection Accuracy",

    "Temporal Coverage",

    "Provenance Coverage",

    "Citation Coverage"

]

summary[percentage_columns] = (
    summary[percentage_columns] * 100
)

summary = summary.reset_index()

summary.to_csv(
    os.path.join(
        RESULTS_DIR,
        "ablation_summary.csv"
    ),
    index=False
)

# =========================================
# 8. DISPLAY RESULTS
# =========================================

print("\n\nFINAL EXPERIMENTAL COMPARISON")

print(
    summary.to_string(
        index=False
    )
)

# =========================================
# 9. GRAPH 1: ANSWER QUALITY
# =========================================

answer_metrics = [

    "Exact Match",

    "Answer Match",

    "Token F1"

]

answer_plot = summary.set_index(
    "Experiment"
)[answer_metrics]

ax = answer_plot.plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title(
    "Answer Quality Across Experimental Configurations"
)

ax.set_ylabel("Score (%)")

ax.set_xlabel("Experiment")

ax.set_ylim(0, 100)

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "answer_quality_comparison.png"
    ),
    dpi=300
)

plt.close()

# =========================================
# 10. GRAPH 2: CONFLICT AND EVIDENCE
# =========================================

feature_metrics = [

    "Conflict Detection Accuracy",

    "Temporal Coverage",

    "Provenance Coverage",

    "Citation Coverage"

]

feature_plot = summary.set_index(
    "Experiment"
)[feature_metrics]

ax = feature_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title(
    "Conflict, Temporal and Provenance Evaluation"
)

ax.set_ylabel("Score (%)")

ax.set_xlabel("Experiment")

ax.set_ylim(0, 100)

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "feature_comparison.png"
    ),
    dpi=300
)

plt.close()

# =========================================
# 11. GRAPH 3: RESPONSE TIME
# =========================================

latency_plot = summary.set_index(
    "Experiment"
)["Response Time (seconds)"]

ax = latency_plot.plot(
    kind="bar",
    figsize=(9, 5)
)

ax.set_title(
    "Average Response Time Across Experiments"
)

ax.set_ylabel("Seconds")

ax.set_xlabel("Experiment")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "response_time_comparison.png"
    ),
    dpi=300
)

plt.close()

print("\n" + "=" * 60)

print("EXPERIMENTS COMPLETED SUCCESSFULLY")

print("\nGenerated files:")

print("results/ablation_results.csv")

print("results/ablation_summary.csv")

print("results/answer_quality_comparison.png")

print("results/feature_comparison.png")

print("results/response_time_comparison.png")

print("=" * 60)