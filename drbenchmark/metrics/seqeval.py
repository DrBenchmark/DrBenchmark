"""Scores of the tasks that give a label to each word: part-of-speech tagging and named-entity recognition.

They are computed by the library `seqeval`: the precision, the recall and the F1 of the entities
of each type, the ones of all the entities (`overall_...`) and the accuracy of the labels. They
have the names that the metric `seqeval` of the library `evaluate` gave them, which the scripts
used to call: the results of the runs do not change.
"""

from seqeval.metrics import accuracy_score, classification_report

# The scores of all the entities together, and of all the labels: a training computes them on its validation set under
# these names too, and the script of a task chooses its checkpoint with one of them
OVERALL = ("overall_precision", "overall_recall", "overall_f1", "overall_accuracy")


def scores(references, predictions, zero_division=0.0):
    """The scores of sentences: `references` and `predictions` have the labels of the words of each sentence."""
    report = classification_report(
        y_true=references,
        y_pred=predictions,
        suffix=False,
        output_dict=True,
        scheme=None,
        mode=None,
        sample_weight=None,
        zero_division=zero_division,
    )
    report.pop("macro avg")
    report.pop("weighted avg")
    overall_score = report.pop("micro avg")

    scores = {
        type_name: {
            "precision": score["precision"],
            "recall": score["recall"],
            "f1": score["f1-score"],
            "number": score["support"],
        }
        for type_name, score in report.items()
    }
    scores["overall_precision"] = overall_score["precision"]
    scores["overall_recall"] = overall_score["recall"]
    scores["overall_f1"] = overall_score["f1-score"]
    scores["overall_accuracy"] = accuracy_score(y_true=references, y_pred=predictions)

    return scores


def macro_f1(scores):
    """The average of the F1 of the types of entities, from the scores above: 0 when there is no entity."""
    values = [scores[name]["f1"] for name in scores if "overall_" not in name]
    return sum(values) / len(values) if values else 0.0
