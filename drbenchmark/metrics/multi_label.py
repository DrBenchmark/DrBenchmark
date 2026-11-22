"""Scores of the tasks that give several labels to an example. The labels of an example are a vector of 0 and 1."""

import warnings

from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score


def validation(labels, predictions):
    """The scores that a training computes on the validation set: three averages of the F1, the accuracy and the area under the ROC curve."""
    y_true, y_pred = labels, predictions

    f1_macro_average = f1_score(y_true=y_true, y_pred=y_pred, average='macro', zero_division=.0)
    f1_micro_average = f1_score(y_true=y_true, y_pred=y_pred, average='micro', zero_division=.0)
    f1_weighted_average = f1_score(y_true=y_true, y_pred=y_pred, average='weighted', zero_division=.0)
    roc_auc = roc_auc_score(y_true, y_pred, average='micro')
    accuracy = accuracy_score(y_true, y_pred)

    return {'f1_macro': f1_macro_average, 'f1_micro': f1_micro_average, 'f1_weighted': f1_weighted_average, 'accuracy': accuracy, 'roc': roc_auc}


def roc(references, predictions):
    """The area under the ROC curve of all the labels together: None when it is not defined, every label of every example being the same."""
    with warnings.catch_warnings():
        # The recent versions of scikit-learn warn and give no number, where the earlier ones stop
        warnings.simplefilter("ignore", UndefinedMetricWarning)
        try:
            area = roc_auc_score(references, predictions, average='micro')
        except ValueError:
            return None
    return None if area != area else float(area)


def scores(references, predictions):
    """The scores of a run: the precision, the recall and the F1 of each label, with their averages, then two scores of all the labels together.

    `accuracy` is the proportion of the examples whose labels are all right, and `roc` the area under
    the ROC curve: the ones that a training computes on the validation set, see `validation`.
    """
    report = classification_report(references, predictions, zero_division=.0, output_dict=True)
    return {**report, 'accuracy': float(accuracy_score(references, predictions)), 'roc': roc(references, predictions)}


def report(references, predictions, labels):
    """The same scores as a table to read, with the names of the labels."""
    return classification_report(references, predictions, labels=range(len(labels)), target_names=labels, digits=4, zero_division=.0)
