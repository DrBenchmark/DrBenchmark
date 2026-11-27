"""Scores of the tasks that give one class to an example. The classes are given by their numbers."""

from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

# The number of the class of an example that has no prediction, as the answer of a decoder that could not be read: it is none
# of the classes. The example is wrong for its class, and is the prediction of no class.
NO_CLASS = -1


def validation(labels, predictions):
    """The scores that a training computes on the validation set: the accuracy, and the weighted F1, precision and recall.

    The weighted F1 is the average of the F1 of the classes, each for its number of examples: the
    score of the table, on this set. It chooses the model that a run of a classification keeps.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted', zero_division=.0)
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'weighted_f1': f1,
        'precision': precision,
        'recall': recall
    }


def scores(references, predictions):
    """The scores of a run: the precision, the recall and the F1 of each class, and their averages.

    The classes are the ones of the references and of the predictions. A prediction that is
    `NO_CLASS` is not one: the averages are the ones of the classes.
    """
    if not any(prediction == NO_CLASS for prediction in predictions):
        return classification_report(references, predictions, zero_division=.0, output_dict=True)
    classes = sorted({*references, *predictions} - {NO_CLASS})
    report = classification_report(references, predictions, labels=classes, zero_division=.0, output_dict=True)
    # When some predictions are of no class, the library gives other scores of all the classes together where it gives the accuracy
    return {
        ("accuracy" if name == "micro avg" else name): (float(accuracy_score(references, predictions)) if name == "micro avg" else value)
        for name, value in report.items()
    }


def report(references, predictions, labels):
    """The same scores as a table to read, with the names of the classes."""
    return classification_report(references, predictions, digits=4, labels=range(len(labels)), target_names=labels, zero_division=.0)
