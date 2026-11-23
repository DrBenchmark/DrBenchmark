"""Scores of the tasks that give a similarity score, between 0 and 5, to a pair of sentences."""

import logging

from scipy import stats
from sklearn.metrics import root_mean_squared_error

# The lowest and the highest similarity scores
LOWEST, HIGHEST = 0, 5


def validation(labels, predictions):
    """The score that a training computes on the validation set: the root of the mean squared error."""
    rmse = root_mean_squared_error(labels, predictions)
    return {"rmse": rmse}


def edrm(ref, systm):
    """EDRM: how close the scores of a system are to the references, each distance being divided by the largest one it could be.

    `ref` and `systm` have the score of each example, by its identifier.
    """
    maxVal = 5
    dsum = 0

    for id in ref.keys():
        if id in systm and systm[id] >= 0 and systm[id] <= 5:
            d = abs(ref[id] - systm[id])
            if abs(0 - systm[id]) > abs(maxVal - systm[id]):
                dmax = abs(0 - systm[id])
            else:
                dmax = abs(maxVal - systm[id])
        else:
            if id not in systm or systm[id] == systm[id]:
                # An example that has no prediction is counted by what read the answers: it is not said once more
                logging.info(f"{id} not in system answers!!!")
            d = maxVal
            dmax = maxVal
        dsum += 1 - d / dmax
    edrm = dsum / len(ref)
    return edrm


def spearman_correlation(ref, systm):
    """Spearman correlation between the references and the scores of a system, and its p-value."""
    r = [v for k, v in sorted(ref.items())]
    s = [v for k, v in sorted(systm.items())]

    if len(r) == len(s):
        c, p = stats.spearmanr(r, s)
        return [c, p]
    else:
        return ["error", "error"]


def farthest(reference):
    """The score that is the farthest from the one of an example: the lowest or the highest one."""
    return HIGHEST if reference - LOWEST < HIGHEST - reference else LOWEST


def scores(identifiers, references, predictions):
    """The scores of a run, from the similarity scores of the examples and their identifiers.

    An example that has no prediction, whose score is not a number, is as wrong as an example can
    be: the EDRM counts it as an example without an answer, and the correlation is computed with
    the score that is the farthest from its reference.
    """
    predictions = {id: p for id, p in zip(identifiers, predictions)}
    labels = {id: p for id, p in zip(identifiers, references)}

    value = edrm(labels, predictions)
    coeff, p = spearman_correlation(labels, {id: farthest(labels[id]) if p != p else p for id, p in predictions.items()})

    return {
        "EDRM": float(value),
        "spearman_correlation_coef": float(coeff),
        "spearman_correlation_p": float(p),
    }
