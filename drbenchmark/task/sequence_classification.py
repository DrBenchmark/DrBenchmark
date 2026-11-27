#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""The multi-class classification tasks: one label per example."""

from . import base
from ..metrics import classification, registry
from ..train import display


class Task(base.Task):
    """A task that gives one class to an example.

    Args:
        dataset: name of the dataset on the HuggingFace Hub.
        build_text: function `(example, tokenizer) -> str` that returns the text given to the model.
        inputs: the columns of an example that `build_text` reads: {column: "text" or "words"}.
        label_column: column with the class of the examples.
        id_column: column with the identifier of the examples.
    """

    kind = "classification"
    encoder = "sequence_classification"
    decoder = "sequence_classification"
    #: The score of the validation set that chooses the checkpoint of a run: one of the scores that `validation` computes
    metric_for_best_model = registry.CLASSIFICATION.checkpoint

    def __init__(self, dataset, build_text, inputs, label_column="label", id_column="id"):
        self.dataset = dataset
        self.build_text = build_text
        self.inputs = inputs
        self.label_column = label_column
        self.reference_column = label_column
        self.id_column = id_column

    def label_names(self, dataset):
        """Names of the classes: the outputs of the model, in their order."""
        return dataset["train"].features[self.label_column].names

    def target(self, example, labels, features):
        """Number of the class of an example of the dataset: what the model learns."""
        return example[self.label_column]

    def reference(self, example, labels, features=None):
        return base.name_of(example[self.label_column], base.class_names(features, self.label_column) or labels)

    def metrics(self, references, predictions, labels, identifiers=None):
        # An example that has no prediction has no class: see `classification.NO_CLASS`
        predicted = [classification.NO_CLASS if prediction is None else labels.index(prediction) for prediction in predictions]
        return classification.scores([labels.index(reference) for reference in references], predicted)

    def validation(self, labels):
        """The function that a training calls at each epoch, with what the model gives for the validation set: its scores, {name: score}."""
        from ..model.encoders import sequence_classification as encoder

        return encoder.compute_metrics

    def results(self, references, predictions, labels):
        """What a run writes, from the classes of the test set given by their numbers: its scores, the references and the predictions."""
        display.report(classification.report(references, predictions, labels))
        return classification.scores(references, predictions), references.tolist(), predictions.tolist()
