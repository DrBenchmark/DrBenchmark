"""Scores of the tasks that give several labels to an example. The labels of an example are a vector of 0 and 1."""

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


def scores(references, predictions):
    """The scores of a run: the precision, the recall and the F1 of each label, and their averages."""
    return classification_report(references, predictions, zero_division=.0, output_dict=True)


def report(references, predictions, labels):
    """The same scores as a table to read, with the names of the labels."""
    return classification_report(references, predictions, labels=range(len(labels)), target_names=labels, digits=4, zero_division=.0)
