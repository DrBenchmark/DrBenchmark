#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""The multi-label classification tasks: several labels per example.

The datasets give the labels of an example in the column `specialities`, and as a vector
of 0 and 1 in the column `specialities_one_hot`.
"""

import numpy as np

from . import base
from ..metrics import multi_label


class Task(base.Task):
    """A task that gives several labels to a text.

    Args:
        dataset: name of the dataset on the HuggingFace Hub.
        text_column: column with the text given to the model.
    """

    kind = "multi-label classification"
    encoder = "multi_label_classification"
    decoder = "multi_label_classification"
    reference_column = "specialities"

    def __init__(self, dataset, text_column):
        self.dataset = dataset
        self.text_column = text_column
        self.inputs = {text_column: "text"}

    def label_names(self, dataset):
        """Names of the classes: the outputs of the model, in their order."""
        return dataset["train"].features["specialities"].feature.names

    def reference(self, example, labels, features=None):
        specialities = example.get("specialities")
        if specialities is None:
            return [label for label, expected in zip(labels, example["specialities_one_hot"]) if expected]
        if isinstance(specialities, str):
            specialities = [name.strip() for name in specialities.split(base.SEPARATOR) if name.strip()]
        names = base.class_names(features, "specialities") or labels
        return [base.name_of(speciality, names) for speciality in specialities]

    def metrics(self, references, predictions, labels, identifiers=None):
        def vectors(examples):
            # An example that has no prediction is given no class
            return np.array([[float(label in (example or ())) for label in labels] for example in examples])

        return multi_label.scores(vectors(references), vectors(predictions))
