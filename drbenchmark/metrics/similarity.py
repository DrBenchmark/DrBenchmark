"""Scores of the tasks that give a similarity score, between 0 and 5, to a pair of sentences."""

import logging

import numpy as np
from scipy import stats
from sklearn.metrics import root_mean_squared_error

# The lowest and the highest similarity scores
LOWEST, HIGHEST = 0, 5


def validation(labels, predictions):
    """The scores that a training computes on the validation set: the EDRM, which chooses the model that a run keeps, and the root of the mean squared error.

    The EDRM is the one of the test set, see `edrm`, computed with the numbers of 32 bits of a run.
    """
    expected, predicted = (np.asarray(values, dtype=np.float32).reshape(-1) for values in (labels, predictions))
    pairs = range(len(expected))
    return {"edrm": float(edrm(dict(zip(pairs, expected)), dict(zip(pairs, predicted)))), "rmse": float(root_mean_squared_error(expected, predicted))}


def bounded(score):
    """A similarity score, brought back between the lowest and the highest ones when it is outside of them."""
    return min(HIGHEST, max(LOWEST, score))


def edrm(ref, systm):
    """EDRM: how close the scores of a system are to the references, each distance being divided by the largest one it could be.

    `ref` and `systm` have the score of each example, by its identifier.

    A score of the system that is below the lowest score, or above the highest one, is brought back
    to it: a model that predicts a number is not held between them, and 5.1 for a pair whose score is
    5 is close to it. Such a score was counted as an answer that is missing, the farthest that an
    answer can be, as the script of DEFT 2020 does for what a participant sends.
    """
    maxVal = HIGHEST
    dsum = 0

    for id in ref.keys():
        # An example that has no prediction has a score that is not a number
        if id in systm and systm[id] == systm[id]:
            predicted = bounded(systm[id])
            d = abs(ref[id] - predicted)
            if abs(LOWEST - predicted) > abs(maxVal - predicted):
                dmax = abs(LOWEST - predicted)
            else:
                dmax = abs(maxVal - predicted)
        else:
            if id not in systm:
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
    the score that is the farthest from its reference. A score that is outside of the scores is
    only brought back to them for the EDRM, see `edrm`: the correlation is the one of the scores as
    they are predicted, and they are written as they are in the results of a run.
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
