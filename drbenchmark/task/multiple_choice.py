#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""The questions whose answers are chosen among the ones that they give: one class per question, the set of its right answers.

Questions have several right answers, as the ones of FrenchMedMCQA, or one: a task says which by
its classes. The ones that have several are scored by their Hamming score and their exact match
ratio, and the ones that have one by their accuracy.
"""

import itertools

from . import base, sequence_classification
from ..metrics import multiple_choice, registry

# The letters of the answers of a question that gives five
LETTERS = ("a", "b", "c", "d", "e")


def sets_of_answers(letters=LETTERS, least=1):
    """The sets of right answers that a question may have, each written with its letters: `a`, `b`, ..., `ab`, ..., `abcde`.

    The smallest sets first, and the sets of one size in alphabetical order. `least` is the
    smallest number of right answers of a question: 2 leaves the sets of one answer out.
    """
    return ["".join(chosen) for size in range(least, len(letters) + 1) for chosen in itertools.combinations(letters, size)]


def question_and_answers(example, tokenizer, letters=LETTERS, before=None):
    """The text that a model reads for a question: the question, then each of its answers, with the special tokens of the tokenizer.

    `<s> question </s> answer a </s> ... </s> answer e </s>` for CamemBERT. `before` names a
    column whose text comes with the question, as the clinical case that the question is
    about: it is written before the question, for an example that has one.
    """
    first, between, last = base.tokens_of_a_text(tokenizer)
    question = example["question"]
    if before is not None and example.get(before):
        question = f"{example[before]} {question}"
    answers = f" {between} ".join(example[f"answer_{letter}"] for letter in letters)
    return f"{first} {question} {between} {answers} {last}"


def validation_of_questions(task, labels):
    """The function that computes the scores of the validation set for a task of questions, at each epoch of a training.

    The scores of the questions, the ones of `task.metrics`, come before the ones of the classes
    that a classification computes: the Hamming score and the exact match ratio are what the
    run computes on the test set. The model that is kept is chosen by the Hamming score for
    questions that have several right answers: it was by the accuracy of the classes, which is the
    exact match ratio. For questions that have one, it is chosen by this accuracy, which is their
    score: `task.metric_for_best_model`.
    """
    from ..model.encoders import sequence_classification as encoder

    def compute_metrics(pred):
        expected = [labels[index] for index in pred.label_ids]
        predicted = [labels[index] for index in pred.predictions.argmax(-1)]
        return {**task.metrics(expected, predicted, labels), **encoder.compute_metrics(pred)}

    return compute_metrics


class Task(sequence_classification.Task):
    """A question whose right answers are among the ones that it gives: the model chooses among sets of answers.

    A prediction is the letters of the answers that the model takes for right, e.g. `ab`. Questions
    whose classes are each one answer have one right answer, `one_answer`: their score is their
    accuracy, on the test set and for the checkpoint of a run.

    Args:
        dataset: name of the dataset on the HuggingFace Hub.
        build_text: function `(example, tokenizer) -> str` that returns the text given to the model.
        inputs: the columns of an example that `build_text` reads: {column: "text" or "words"}.
        labels: the classes of the model, in their order: the sets of answers, each written with its letters.
        label_column: column with the right answers of the examples.
        letters: the letters of the answers, for an example whose right answers are not named by its dataset.
        id_column: column with the identifier of the examples.
    """

    kind = "multiple-choice question answering"
    decoder = "multiple_choice"
    metric_for_best_model = registry.MULTIPLE_CHOICE.checkpoint

    def __init__(self, dataset, build_text, inputs, labels, label_column="correct_answers", letters=LETTERS, id_column="id"):
        super().__init__(dataset, build_text, inputs, label_column, id_column)
        self.labels = list(labels)
        self.letters = list(letters)
        # A question has one right answer when no class of the model is a set of several
        self.one_answer = all(len(label) == 1 for label in self.labels)
        if self.one_answer:
            self.metric_for_best_model = registry.ONE_RIGHT_ANSWER.checkpoint

    def label_names(self, dataset):
        return self.labels

    def reference(self, example, labels, features=None):
        answers = example[self.label_column]
        if isinstance(answers, str):
            # The letters of the right answers, as they are written in a file: `ab`, or `a, b`
            answers = [letter for letter in answers.lower() if letter.isalnum()]
        # Get from the answers indexes to the original letters
        names = base.class_names(features, self.label_column) or self.letters
        # Transform the multi-label answers into a multi-class problem
        return "".join(sorted(base.name_of(answer, names) for answer in answers))

    def target(self, example, labels, features):
        # Get the corresponding index of the class
        return labels.index(self.reference(example, labels, features))

    def metrics(self, references, predictions, labels, identifiers=None):
        # A question that has no prediction is one whose every answer is taken for wrong
        return multiple_choice.scores(references, [prediction or "" for prediction in predictions], self.one_answer)

    def validation(self, labels):
        return validation_of_questions(self, labels)

    def results(self, references, predictions, labels):
        y_true = [labels[index] for index in references]
        y_pred = [labels[index] for index in predictions]
        return self.metrics(y_true, y_pred, labels), y_true, y_pred
