from src.llm import generate_response

from src.conflict_detector import (
    extract_self_facts,
    detect_conflicts
)


def format_context(contexts):

    return "\n\n".join(
        [
            f"Source: {c['source']}\n{c['text']}"
            for c in contexts
        ]
    )


def baseline_rag(question, contexts):

    context = format_context(contexts)

    prompt = f"""
    Answer the question using the following context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return generate_response(prompt)


def context_only_rag(question, contexts):

    context = format_context(contexts)

    prompt = f"""
    Answer strictly using the retrieved documents.

    Do not use information from your internal knowledge.

    If the documents do not provide enough information,
    say that the evidence is insufficient.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    return generate_response(prompt)


def proposed_rag(question, contexts):

    self_facts = extract_self_facts(question)

    conflict_analysis = detect_conflicts(
        question,
        self_facts,
        contexts
    )

    context = format_context(contexts)

    prompt = f"""
    You are a context-faithful question answering system.

    QUESTION:
    {question}

    RETRIEVED CONTEXT:
    {context}

    INITIAL MODEL KNOWLEDGE:
    {self_facts}

    CONFLICT ANALYSIS:
    {conflict_analysis}

    Instructions:

    1. Examine the conflicting facts.
    2. Distinguish agreement from disagreement.
    3. Do not blindly trust internal model knowledge.
    4. Do not blindly trust every retrieved statement.
    5. Consider source information and evidence quality.
    6. If evidence is insufficient, acknowledge uncertainty.
    7. Provide the final answer with source references.

    FINAL ANSWER:
    """

    return generate_response(prompt)