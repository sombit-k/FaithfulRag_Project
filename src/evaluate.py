import re


def normalize(text):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        "",
        text
    )

    return " ".join(text.split())


def exact_match(prediction, reference):

    return int(
        normalize(reference)
        in normalize(prediction)
    )


def token_f1(prediction, reference):

    pred = normalize(prediction).split()

    ref = normalize(reference).split()

    common = set(pred) & set(ref)

    if not common:
        return 0

    precision = len(common) / len(pred)

    recall = len(common) / len(ref)

    return (
        2 * precision * recall
        / (precision + recall)
    )