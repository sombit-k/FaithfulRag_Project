
import re
from collections import Counter

def normalize(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        "",
        text
    )

    return " ".join(text.split())

def extract_final_answer(prediction):

    match = re.search(
        r"FINAL ANSWER:\s*(.*?)(?=\n[A-Z][A-Z _]+:|\Z)",
        str(prediction),
        re.IGNORECASE | re.DOTALL
    )

    if match:
        return match.group(1).strip()

    return str(prediction).strip()

def exact_match(prediction, reference):

    pred = normalize(
        extract_final_answer(prediction)
    )

    ref = normalize(reference)

    return int(pred == ref)

def answer_match(prediction, reference):

    pred = normalize(
        extract_final_answer(prediction)
    )

    ref = normalize(reference)

    return int(ref in pred)

def token_metrics(prediction, reference):

    pred = normalize(
        extract_final_answer(prediction)
    ).split()

    ref = normalize(reference).split()

    if not pred or not ref:

        return {
            "precision": 0,
            "recall": 0,
            "f1": 0
        }

    common = Counter(pred) & Counter(ref)

    overlap = sum(common.values())

    precision = overlap / len(pred)

    recall = overlap / len(ref)

    if precision + recall == 0:
        f1 = 0
    else:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

def detect_conflict_label(prediction):

    match = re.search(
        r"CONFLICT_STATUS:\s*(YES|NO|UNCERTAIN)",
        str(prediction),
        re.IGNORECASE
    )

    if not match:
        return None

    return match.group(1).upper()

def conflict_accuracy(prediction, expected):

    predicted = detect_conflict_label(prediction)

    if predicted not in ["YES", "NO"]:
        return 0

    expected_label = "YES" if expected else "NO"

    return int(predicted == expected_label)

def temporal_coverage(prediction, expected_terms):

    if not expected_terms:
        return None

    text = normalize(prediction)

    matched = sum(
        1 for term in expected_terms
        if normalize(term) in text
    )

    return matched / len(expected_terms)

def provenance_coverage(prediction, expected_sources):

    if not expected_sources:
        return None

    text = str(prediction).lower()

    matched = sum(
        1 for source in expected_sources
        if str(source).lower() in text
    )

    return matched / len(expected_sources)

def citation_coverage(prediction, contexts):

    text = str(prediction).lower()

    source_ids = list(set(
        c.get("document_id", "")
        for c in contexts
        if c.get("document_id")
    ))

    if not source_ids:
        return 0

    cited = sum(
        1 for source in source_ids
        if source.lower() in text
    )

    return int(cited > 0)