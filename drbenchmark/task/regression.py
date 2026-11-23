#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""The semantic textual similarity tasks: a score between 0 and 5 for a pair of sentences."""

import numpy as np

from . import base
from ..metrics import similarity


class Task(base.Task):
    """A task that gives a similarity score to a pair of sentences.

    Args:
        dataset: name of the dataset on the HuggingFace Hub.
        text_columns: the two columns with the sentences to compare.
        label_column: column with the similarity score.
    """

    kind = "semantic textual similarity"
    encoder = "regression"
    decoder = "regression"

    def __init__(self, dataset, text_columns, label_column):
        self.dataset = dataset
        self.text_columns = text_columns
        self.inputs = {column: "text" for column in text_columns}
        self.label_column = label_column
        self.reference_column = label_column

    def reference(self, example, labels, features=None):
        return float(example[self.label_column])

    def metrics(self, references, predictions, labels, identifiers=None):
        if identifiers is None:
            identifiers = range(len(references))
        # The numbers of a run have 32 bits: its scores are computed with them. An example that has no prediction has no number
        predicted = [np.nan if prediction is None else prediction for prediction in predictions]
        return similarity.scores(list(identifiers), np.asarray(references, dtype=np.float32), np.asarray(predicted, dtype=np.float32))
