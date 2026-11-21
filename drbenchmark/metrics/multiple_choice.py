"""Scores of the questions with several right answers among five: an answer is the letters that are taken for right, e.g. `ab`."""

import logging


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


def scores(references, predictions):
    """The scores of a run: the average of the Hamming scores of the questions, and the exact match ratio."""
    hamming_scores = [
        hamming(sorted(list(prediction)), sorted(list(reference)))
        for reference, prediction in zip(references, predictions)
    ]

    logging.info(">> Hamming Score")
    hamming_score = sum(hamming_scores) / len(hamming_scores)
    logging.info(hamming_score)

    logging.info(">> Exact Match Ratio (EMR)")
    exact = exact_match(references, predictions)
    logging.info(exact)

    return {
        "hamming_score": float(hamming_score),
        "exact_match": float(exact),
    }
