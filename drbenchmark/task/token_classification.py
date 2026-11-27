#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""The token classification tasks: part-of-speech tagging and named-entity recognition."""

from . import base
from ..metrics import registry, seqeval

# The names that the scores of the validation set had before they had the ones of the test set, `f1` for `overall_f1`: the
# script of a task that names its checkpoint with one of them still chooses it with this score
EARLIER_NAMES = {name[len("overall_"):]: name for name in seqeval.OVERALL}


class Task(base.Task):
    """A task that gives a label to each word of a sentence.

    Args:
        dataset: name of the corpus: the one of its dataset on the HuggingFace Hub.
        tag_column: column with the tags of the tokens.
        metric_for_best_model: metric computed on the validation set to choose the best
            checkpoint: "overall_f1", "overall_accuracy", "overall_precision", "overall_recall"
            or "macro_f1". The first four were named without `overall_`: these names are still read.
    """

    kind = "token classification"
    encoder = "token_classification"
    decoder = "token_classification"
    inputs = {"tokens": "words"}
    word_labels = True

    def __init__(self, dataset, tag_column="ner_tags", metric_for_best_model=registry.TOKEN_CLASSIFICATION.checkpoint):
        self.dataset = dataset
        self.tag_column = tag_column
        self.reference_column = tag_column
        self.metric_for_best_model = EARLIER_NAMES.get(metric_for_best_model, metric_for_best_model)

    def label_names(self, dataset):
        """Names of the labels of the words: the outputs of the model, in their order."""
        return base.class_names(dataset["train"].features, self.tag_column)

    def reference(self, example, labels, features=None):
        names = base.class_names(features, self.tag_column) or labels
        return [base.name_of(tag, names) for tag in example[self.tag_column]]

    def metrics(self, references, predictions, labels, identifiers=None):
        # A sentence that has no prediction has no entity: each of its words is outside of everything
        predicted = [["O"] * len(reference) if prediction is None else prediction for reference, prediction in zip(references, predictions)]
        return seqeval.scores(references, predicted)
