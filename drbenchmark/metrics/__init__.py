"""The scores of the tasks: a module for each kind of scores, and what each kind of task does with them.

- `registry`: for each kind of task, its scores, the ones of the table of the benchmark and the one that chooses the checkpoint
- `seqeval`: precision, recall and F1 of the entities of the tasks that label words, and accuracy of their labels
- `classification`: accuracy and F1 of the tasks that give one class to an example
- `multi_label`: F1 of the tasks that give several labels to an example, with their accuracy and the area under their ROC curve
- `similarity`: EDRM, Spearman correlation and RMSE of the tasks that give a similarity score
- `multiple_choice`: Hamming score and exact match ratio of the questions with several right answers
- `stored`: the scores of a run, computed again from the predictions that it wrote in its results
- `cli`: the command that scores predictions which are in a file, `python -m drbenchmark.metrics.cli`
"""


def as_text(metrics, labels):
    """The scores of an evaluation, as they are printed: the ones of the whole, then the ones of each class."""
    lines, details = [], []
    for name, value in metrics.items():
        if isinstance(value, dict):
            # The classes of a classification are written by their numbers
            name = labels[int(name)] if name.isdigit() and int(name) < len(labels) else name
            details.append(f"  {name}: " + ", ".join(
                f"{key} {score:.4f}" if isinstance(score, float) and key not in ("support", "number") else f"{key} {score:g}"
                for key, score in value.items()))
        elif isinstance(value, (int, float)):
            lines.append(f"{name}: {value:.4f}")
    return "\n".join(lines + details)
