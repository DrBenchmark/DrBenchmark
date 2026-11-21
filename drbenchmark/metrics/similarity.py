"""Scores of the tasks that give a similarity score, between 0 and 5, to a pair of sentences."""

import logging

from scipy import stats
from sklearn.metrics import root_mean_squared_error


def validation(labels, predictions):
    """The score that a training computes on the validation set: the root of the mean squared error."""
    rmse = root_mean_squared_error(labels, predictions)
    return {"rmse": rmse}


def edrm(ref, systm, debug=False):
    """EDRM: how close the scores of a system are to the references, each distance being divided by the largest one it could be.

    `ref` and `systm` have the score of each example, by its identifier.
    """
    maxVal = 5
    dsum = 0

    for id in ref.keys():
        if id in systm and systm[id] >= 0 and systm[id] <= 5:
            d = abs(ref[id] - systm[id])
            if debug:
                logging.info(f"d: {d}")
            if abs(0 - systm[id]) > abs(maxVal - systm[id]):
                dmax = abs(0 - systm[id])
            else:
                dmax = abs(maxVal - systm[id])
        else:
            logging.info(f"{id} not in system answers!!!")
            d = maxVal
            dmax = maxVal
        if debug:
            logging.info(f"dmax: {dmax}")
        dsum += 1 - d / dmax
        if debug:
            logging.info(f"dsum: {dsum}")
    edrm = dsum / len(ref)
    return edrm


def spearman_correlation(ref, systm, alpha=0.05):
    """Spearman correlation between the references and the scores of a system, and its p-value."""
    r = [v for k, v in sorted(ref.items())]
    s = [v for k, v in sorted(systm.items())]

    if len(r) == len(s):
        c, p = stats.spearmanr(r, s)
        if p > alpha:
            logging.info("Spearman Correlation: reference and system result are NOT correlated")
        else:
            logging.info("Spearman Correlation: reference and system result are correlated")
        return [c, p]
    else:
        return ["error", "error"]


def scores(identifiers, references, predictions):
    """The scores of a run, from the similarity scores of the examples and their identifiers."""
    predictions = {id: p for id, p in zip(identifiers, predictions)}
    labels = {id: p for id, p in zip(identifiers, references)}

    value = edrm(labels, predictions)
    logging.info(f">> EDRM: {value}")

    coeff, p = spearman_correlation(labels, predictions)
    logging.info(f">> Spearman Correlation: {coeff} ({p})")

    return {
        "EDRM": float(value),
        "spearman_correlation_coef": float(coeff),
        "spearman_correlation_p": float(p),
    }
