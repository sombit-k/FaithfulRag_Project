from src.llm import generate_response


def extract_self_facts(question):

    prompt = f"""
    Answer the question using your existing knowledge.

    Do not use external documents.

    Question:
    {question}

    List the important facts you believe are relevant.
    """

    return generate_response(prompt)


def detect_conflicts(question, self_facts, contexts):

    context_text = "\n\n".join(
        [
            f"Source: {c['source']}\n{c['text']}"
            for c in contexts
        ]
    )

    prompt = f"""
    You are a fact-level conflict detection system.

    QUESTION:
    {question}

    MODEL'S INITIAL KNOWLEDGE:
    {self_facts}

    RETRIEVED DOCUMENTS:
    {context_text}

    Tasks:

    1. Identify the important facts in the documents.
    2. Compare these facts with the model's initial knowledge.
    3. Identify supporting information.
    4. Identify contradictory information.
    5. Identify missing or uncertain information.
    6. Explain which evidence is more appropriate
       for answering the question.

    Do not assume that the model's initial knowledge
    is automatically correct.

    Return a structured explanation.
    """

    return generate_response(prompt)