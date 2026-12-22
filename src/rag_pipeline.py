
import time

from src.llm import generate_response
from src.temporal_reasoning import get_temporal_instructions
from src.provenance import format_provenance

EXPERIMENTS = {
    "E1": {
        "name": "Conventional RAG",
        "conflict": False,
        "provenance": False,
        "temporal": False
    },

    "E2": {
        "name": "RAG + Conflict Detection",
        "conflict": True,
        "provenance": False,
        "temporal": False
    },

    "E3": {
        "name": "RAG + Conflict Detection + Provenance",
        "conflict": True,
        "provenance": True,
        "temporal": False
    },

    "E4": {
        "name": "RAG + Conflict Detection + Temporal",
        "conflict": True,
        "provenance": False,
        "temporal": True
    },

    "E5": {
        "name": "Complete Proposed Framework",
        "conflict": True,
        "provenance": True,
        "temporal": True
    }
}

def format_context(contexts):

    output = []

    for c in contexts:

        output.append(f"""
Document ID: {c.get('document_id', 'Unknown')}
Publisher: {c.get('publisher', 'Unknown')}
Publication date: {c.get('publication_date', 'Unknown')}
Reference period: {c.get('reference_period', 'Unknown')}
Status: {c.get('status', 'Unknown')}
Source family: {c.get('source_family', 'Unknown')}

Content:
{c.get('text', '')[:1200]}
""")

    return "\n\n".join(output)

def experiment_rag(question, contexts, experiment_id):

    config = EXPERIMENTS[experiment_id]

    context = format_context(contexts)

    conflict_instructions = ""

    provenance_information = ""

    temporal_information = ""

    # E2, E3, E4 and E5

    if config["conflict"]:

        conflict_instructions = """
        CONFLICT DETECTION:

        Identify facts that agree or disagree across documents.

        Distinguish genuine contradictions from differences
        caused by publication status, measurement methods,
        reference periods or definitions.

        Output:

        CONFLICT_STATUS: YES, NO, or UNCERTAIN

        Explain the detected conflicts.
        """

    # E3 and E5

    if config["provenance"]:

        provenance_information = format_provenance(
            contexts
        )

    # E4 and E5

    if config["temporal"]:

        temporal_information = get_temporal_instructions(
            contexts
        )

    prompt = f"""
    You are a document-based Retrieval-Augmented Generation system.

    EXPERIMENT:
    {experiment_id} - {config['name']}

    QUESTION:
    {question}

    RETRIEVED DOCUMENTS:
    {context}

    {conflict_instructions}

    PROVENANCE INFORMATION:
    {provenance_information}

    TEMPORAL INFORMATION:
    {temporal_information}

    INSTRUCTIONS:

    1. Answer using the retrieved documents.

    2. Preserve exact numerical values.

    3. Distinguish provisional and final figures.

    4. Do not invent information.

    5. Do not automatically prefer the newest publication.

    6. Identify unresolved disagreements when evidence
       does not establish which figure is correct.

    7. When provenance is available, identify publishers,
       source families and potential dependencies.

    8. When temporal information is available, distinguish
       publication date from reference period.

    9. Cite the document IDs used.

    10. If evidence is insufficient, say so.

    Use this output format:

    CONFLICT_STATUS: YES / NO / UNCERTAIN
    (For E1, write NOT ASSESSED.)

    FINAL ANSWER:
    Give a concise answer.

    TEMPORAL ANALYSIS:
    Explain relevant dates and reference periods.

    PROVENANCE ANALYSIS:
    Explain source origins when available.

    SUPPORTING SOURCES:
    List document IDs.

    UNCERTAINTY:
    Mention unresolved issues.
    """

    start_time = time.time()

    prediction = generate_response(prompt)

    elapsed = time.time() - start_time

    return {
        "prediction": prediction,
        "response_time": round(elapsed, 2),
        "experiment": experiment_id,
        "configuration": config["name"]
    }