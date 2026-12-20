
from src.llm import generate_response

from src.conflict_detector import (
    extract_self_facts,
    detect_conflicts
)


def format_context(contexts):

    formatted = []

    for c in contexts:

        formatted.append(
            f"""
            Document ID: {c.get('document_id', 'Unknown')}
            Source: {c.get('source', 'Unknown')}
            Publisher: {c.get('publisher', 'Unknown')}
            Publication Date: {c.get('publication_date', 'Unknown')}
            Reference Period: {c.get('reference_period', 'Unknown')}
            Status: {c.get('status', 'Unknown')}

            Content:
            {c['text']}
            """
        )

    return "\n\n".join(formatted)


# --------------------------------
# 1. BASELINE RAG
# --------------------------------

def baseline_rag(question, contexts):

    context = format_context(contexts)

    prompt = f"""
    Answer the question using the retrieved context.

    Context:
    {context}

    Question:
    {question}

    Provide a concise answer.
    """

    return generate_response(prompt)


# --------------------------------
# 2. CONTEXT-ONLY RAG
# --------------------------------

def context_only_rag(question, contexts):

    context = format_context(contexts)

    prompt = f"""
    Answer strictly using the retrieved documents.

    Do not use your internal knowledge.

    If the evidence is insufficient, acknowledge it.

    Context:
    {context}

    Question:
    {question}

    Provide a concise answer with supporting sources.
    """

    return generate_response(prompt)


# --------------------------------
# 3. PROPOSED TEMPORAL AND
#    PROVENANCE-AWARE RAG
# --------------------------------

def proposed_rag(question, contexts):

    from src.temporal_reasoning import (
        get_temporal_instructions
    )

    from src.provenance import (
        format_provenance
    )

    # Extract model's initial knowledge

    self_facts = extract_self_facts(question)

    # Detect conflicts

    conflict_analysis = detect_conflicts(
        question,
        self_facts,
        contexts
    )

    # Format retrieved evidence

    context = format_context(contexts)

    # Temporal reasoning

    temporal = get_temporal_instructions(
        contexts
    )

    # Provenance analysis

    provenance = format_provenance(
        contexts
    )

    prompt = f"""
    You are a Temporal and Provenance-Aware RAG system.

    QUESTION:
    {question}

    RETRIEVED EVIDENCE:
    {context}

    INITIAL MODEL KNOWLEDGE:
    {self_facts}

    CONFLICT ANALYSIS:
    {conflict_analysis}

    TEMPORAL INFORMATION:
    {temporal}

    PROVENANCE INFORMATION:
    {provenance}

    ANSWERING RULES:

    1. Identify the reference period of each fact.

    2. If a provisional release is superseded by
       a final release for the same reference period,
       use the final figure when the question asks
       for the final result.

    3. Preserve provisional figures as historical evidence.

    4. Do not automatically prefer the newest publication.

    5. If two sources report different values for
       the same period and no explanation is available,
       report both and state that the discrepancy
       remains unresolved.

    6. Distinguish census enumeration from estimates
       and projections.

    7. Do not count dependent sources as independent
       confirmations.

    8. Never invent missing dates, figures or explanations.

    9. Cite document IDs and publishers.

    10. Acknowledge insufficient evidence.

    OUTPUT FORMAT:

    FINAL ANSWER:

    TEMPORAL ANALYSIS:

    PROVENANCE ANALYSIS:

    SUPPORTING SOURCES:

    UNCERTAINTY:
    """

    return generate_response(prompt)
