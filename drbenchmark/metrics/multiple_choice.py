"""Scores of the questions whose answers are chosen among the ones that they give: an answer is the letters that are taken for right, e.g. `ab`.

Questions that have several right answers have a Hamming score and an exact match ratio. The
ones that have one have their accuracy, the proportion of the questions whose answer is the right
one: it is their exact match ratio, and their Hamming score too when each question is given one
answer, as an encoder gives. A decoder may name several answers to such a question: it is a
wrong answer for the accuracy, and counts for a part in the Hamming score.
"""


def exact_match(preds, refs):
    """Exact match ratio: the proportion of the questions whose answers are all found, and no other one."""
    exact_score = []
    for p, r in zip(preds, refs):
        exact_score.append(sorted(p) == sorted(r))
    return sum(exact_score) / len(exact_score)


def hamming(preds, refs):
    """Hamming score of one question: the right answers that are found, among the ones that are right or predicted."""
    corrects = [True for p in preds if p in refs]
    corrects = sum(corrects)
    total_refs = len(list(set(preds + refs)))
    return corrects / total_refs


def scores(references, predictions, one_answer=False):
    """The scores of a run: the average of the Hamming scores of the questions, and the exact match ratio.

    `one_answer`: the questions have one right answer. Their accuracy comes first: it is their
    exact match ratio, under the name that it has for them.
    """
    hamming_scores = [
        hamming(sorted(list(prediction)), sorted(list(reference)))
        for reference, prediction in zip(references, predictions)
    ]

    hamming_score = sum(hamming_scores) / len(hamming_scores)
    exact = exact_match(references, predictions)

    return {
        **({"accuracy": float(exact)} if one_answer else {}),
        "hamming_score": float(hamming_score),
        "exact_match": float(exact),
    }
