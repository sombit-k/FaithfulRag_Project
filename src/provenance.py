
from src.temporal_reasoning import unique_documents


def analyze_provenance(contexts):

    documents = unique_documents(contexts)

    findings = []

    for document in documents:

        findings.append({

            "document_id": document.get("document_id"),

            "publisher": document.get("publisher"),

            "source_url": document.get("source_url"),

            "source_family": document.get("source_family"),

            "provenance_notes": document.get("provenance_notes")

        })

    # Identify possible source dependencies

    world_bank_docs = [
        d for d in documents
        if d.get("document_id") == "WB-SP-POP-TOTL-METADATA"
    ]

    un_docs = [
        d for d in documents
        if str(d.get("source_family", "")).upper() == "UN_WPP"
    ]

    dependency_warnings = []

    if world_bank_docs and un_docs:

        dependency_warnings.append(
            "World Bank metadata lists UN WPP among its "
            "source families. Therefore, World Bank and UN WPP "
            "evidence should not automatically be counted as "
            "independent corroboration. A specific observation's "
            "actual lineage must be verified."
        )

    return {

        "sources": findings,

        "dependency_warnings": dependency_warnings

    }


def format_provenance(contexts):

    result = analyze_provenance(contexts)

    output = []

    for source in result["sources"]:

        output.append(
            f"Document: {source['document_id']}\n"
            f"Publisher: {source['publisher']}\n"
            f"Source family: {source['source_family']}\n"
            f"URL: {source['source_url']}\n"
            f"Notes: {source['provenance_notes']}"
        )

    for warning in result["dependency_warnings"]:

        output.append(
            "PROVENANCE WARNING: " + warning
        )

    return "\n\n".join(output)
