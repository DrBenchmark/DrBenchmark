"""Scores of the tasks that give one class to an example. The classes are given by their numbers."""

from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support


def validation(labels, predictions):
    """The scores that a training computes on the validation set: the accuracy, and the weighted precision, recall and F1."""
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted', zero_division=.0)
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def scores(references, predictions):
    """The scores of a run: the precision, the recall and the F1 of each class, and their averages."""
    return classification_report(references, predictions, zero_division=.0, output_dict=True)


def report(references, predictions, labels):
    """The same scores as a table to read, with the names of the classes."""
    return classification_report(references, predictions, digits=4, labels=range(len(labels)), target_names=labels, zero_division=.0)
