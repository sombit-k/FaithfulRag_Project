
from src.llm import generate_response

from src.temporal_reasoning import (
    get_temporal_instructions
)

from src.provenance import (
    format_provenance
)


def extract_self_facts(question):

    prompt = f"""
    Answer the following question using your existing knowledge.

    Do not use external documents.

    Question:
    {question}

    List the relevant facts and mention uncertainty.
    """

    return generate_response(prompt)


def detect_conflicts(question, self_facts, contexts):

    # context_text = "\n\n".join(
    #     [
    #         f"""
    #         Document ID: {c['document_id']}
    #         Publisher: {c['publisher']}
    #         Publication Date: {c['publication_date']}
    #         Reference Period: {c['reference_period']}
    #         Status: {c['status']}
    #         Source: {c['source']}
    #         Content: {c['text']}
    #         """
    #         for c in contexts
    #     ]
    # )


    context_text = "\n\n".join(
        [
            f"""
            Document ID: {c['document_id']}
            Publisher: {c['publisher']}
            Publication Date: {c['publication_date']}
            Reference Period: {c['reference_period']}
            Status: {c['status']}
            Source: {c['source']}

            Evidence:
            {c['text'][:1200]}
            """
            for c in contexts
        ]
    )


    temporal_analysis = get_temporal_instructions(
        contexts
    )

    provenance_analysis = format_provenance(
        contexts
    )

    prompt = f"""
    You are an evidence conflict detection system.

    QUESTION:
    {question}

    MODEL'S INITIAL KNOWLEDGE:
    {self_facts}

    RETRIEVED DOCUMENTS:
    {context_text}

    TEMPORAL ANALYSIS:
    {temporal_analysis}

    PROVENANCE ANALYSIS:
    {provenance_analysis}

    YOUR TASK:

    1. Extract the important facts from each document.

    2. Identify differences between the facts.

    3. Check whether the documents refer to the same
       reference period.

    4. Check whether a later document explicitly
       supersedes an earlier document.

    5. Distinguish provisional figures from final figures.

    6. Identify unresolved discrepancies.

    7. Examine publisher and source lineage.

    8. Do not treat potentially dependent sources
       as independent confirmation.

    9. Never invent an explanation for a discrepancy.

    10. Preserve the original figures, dates and
        document identifiers.

    Return your analysis in the following structure:

    TEMPORAL RELATIONSHIP:
    ...

    CONFLICTS:
    ...

    SOURCE RELIABILITY AND PROVENANCE:
    ...

    UNRESOLVED ISSUES:
    ...

    RECOMMENDED ANSWER STRATEGY:
    ...

    Be precise and use only the retrieved evidence.
    """

    return generate_response(prompt)
