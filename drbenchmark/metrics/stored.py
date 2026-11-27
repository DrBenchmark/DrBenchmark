"""Scores of a run, computed again from the predictions that it wrote in its results.

The results of a run have, for each example of its test set, what was expected and what the run
predicted: `predictions.real_labels` and `predictions.system_predictions`, as the run of an encoder
and the one of a decoder write them. The scores of the run are computed from them by its task, as
the run computed them: nothing is trained, and no model is loaded.

The predictions are written in one form for each kind of task:

- the labels of the words of a sentence, by their names;
- a class, by its number for an encoder and by its name for a decoder, or 0 or 1 for each class of
  a task that has several labels;
- the letters of the answers of a question, or the name of its answer;
- a similarity score.

A prediction is None for an example that has none, as the answer of a decoder that could not be
read: it is a wrong prediction, as in the scores of its run.
"""

import functools

from . import registry


@functools.lru_cache(maxsize=None)
def task_of(name):
    """The task of a name, as the script of its recipe defines it: loaded once."""
    from ..task import registry as tasks

    return tasks.load(name)


def several_labels(references):
    """Whether the examples of a run have several labels: 0 or 1 for each class, and not the labels of the words of a sentence."""
    return bool(references) and isinstance(references[0], list) and all(not isinstance(value, str) for value in references[0])


def classes_by_numbers(references):
    """Whether the classes of the examples of a run are written by their numbers, as the run of an encoder writes them."""
    return bool(references) and all(isinstance(value, int) and not isinstance(value, bool) for value in references)


def as_the_task_reads_them(references, predictions):
    """What a run wrote of its test set, as its task scores it: what was expected, what was predicted, and the names of the classes.

    The classes that are written by numbers have no name in the results of a run: a class is named
    by its number, and the classes are in the order of their numbers. The averages of the scores of
    the classes do not depend on their names.
    """
    if several_labels(references):
        labels = [str(number) for number in range(len(references[0]))]

        def named(vector):
            return None if vector is None else [label for label, value in zip(labels, vector) if value]
        return [named(vector) for vector in references], [named(vector) for vector in predictions], labels
    if classes_by_numbers(references):
        numbers = sorted({*references, *(prediction for prediction in predictions if prediction is not None)})
        return [str(value) for value in references], [None if prediction is None else str(prediction) for prediction in predictions], [str(number) for number in numbers]
    if references and isinstance(references[0], str):
        # A class by its name, or the answers of a question: the names that the examples have, which a question does not read
        labels = sorted({*references, *(prediction for prediction in predictions if prediction is not None)})
        return references, predictions, labels
    return references, predictions, None


def metrics(task, identifiers, references, predictions):
    """Every score that a run of a task computes on its test set, from what it wrote of its predictions: the `metrics` of its results.

    `task` is the name of a task of the benchmark. The scores of each class have the names that
    `as_the_task_reads_them` gives to the classes.
    """
    expected, predicted, labels = as_the_task_reads_them(references, predictions)
    return task_of(task).metrics(expected, predicted, labels, None if identifiers is None else list(identifiers))


def scores(task, identifiers, references, predictions):
    """The scores that are kept of a run of a task, from what it wrote of its predictions: {name: score}."""
    return registry.scores_of(task, metrics(task, identifiers, references, predictions))


def every_score(task, identifiers, references, predictions):
    """Every score of a run of a task that may be the main one of the task, from what it wrote of its predictions: {name: score}."""
    return registry.every_score_of(task, metrics(task, identifiers, references, predictions))
