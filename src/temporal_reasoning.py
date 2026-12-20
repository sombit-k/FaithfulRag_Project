
from datetime import datetime


def unique_documents(contexts):

    documents = {}

    for item in contexts:

        doc_id = item.get("document_id")

        if doc_id:
            documents[doc_id] = item

    return list(documents.values())


def analyze_temporal_evidence(contexts):

    documents = unique_documents(contexts)

    findings = []

    for i in range(len(documents)):

        for j in range(i + 1, len(documents)):

            doc_a = documents[i]
            doc_b = documents[j]

            period_a = str(
                doc_a.get("reference_period", "")
            )

            period_b = str(
                doc_b.get("reference_period", "")
            )

            status_a = str(
                doc_a.get("status", "")
            ).lower()

            status_b = str(
                doc_b.get("status", "")
            ).lower()

            id_a = doc_a.get("document_id")
            id_b = doc_b.get("document_id")

            relation = None

            # Same reference period, different publication periods

            if period_a == period_b and period_a:

                if doc_a.get("supersedes") == id_b:

                    relation = (
                        f"{id_a} supersedes {id_b}"
                    )

                elif doc_b.get("supersedes") == id_a:

                    relation = (
                        f"{id_b} supersedes {id_a}"
                    )

                elif (
                    status_a == "provisional"
                    and status_b == "final"
                ):

                    relation = (
                        f"{id_b} is a final release "
                        f"following provisional evidence {id_a}"
                    )

                elif (
                    status_b == "provisional"
                    and status_a == "final"
                ):

                    relation = (
                        f"{id_a} is a final release "
                        f"following provisional evidence {id_b}"
                    )

                elif status_a == "requires_verification" or \
                     status_b == "requires_verification":

                    relation = (
                        "Same reference period but different reported "
                        "values require source-level investigation. "
                        "Do not automatically choose the newer publication."
                    )

                else:

                    relation = (
                        "Same reference period. Check whether "
                        "the reported facts are genuinely contradictory."
                    )

            elif period_a != period_b:

                relation = (
                    f"Different reference periods: "
                    f"{period_a} versus {period_b}. "
                    "Do not treat them as a direct contradiction."
                )

            if relation:

                findings.append({
                    "document_a": id_a,
                    "document_b": id_b,
                    "temporal_relation": relation
                })

    return findings


def get_temporal_instructions(contexts):

    findings = analyze_temporal_evidence(contexts)

    if not findings:

        return (
            "No temporal relationship could be established "
            "from the retrieved document metadata."
        )

    instructions = []

    for finding in findings:

        instructions.append(
            f"Documents: {finding['document_a']} and "
            f"{finding['document_b']}\n"
            f"Temporal analysis: {finding['temporal_relation']}"
        )

    return "\n\n".join(instructions)
