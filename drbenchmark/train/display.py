"""The lines that a run writes about itself: where its values come from, and the scores of its test set.

Nothing here loads the libraries that train. A run whose results exist shows its scores and stops
before they are loaded: see `arguments.parse_args`. What a run shows while it trains, one line
for each epoch, is written by `progress` with the functions that are here.
"""

import os
import sys


def write(line):
    """Print a line on the standard output, at once: a progress bar that is being drawn is kept below it.

    A bar is only drawn once the library of the bars is loaded: a run that stops before it loads it writes without it.
    """
    if "tqdm" in sys.modules:
        from tqdm.auto import tqdm

        tqdm.write(line)
    else:
        print(line)
    sys.stdout.flush()


def number(value):
    """A loss, a score or a number of examples, as a table has it."""
    if value is None:
        return "-"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return f"{value:.4f}"


def epoch_number(value):
    """The number of an epoch: `3`, or `3.68` for an evaluation that is not at the end of an epoch."""
    if value is None:
        return "-"
    return str(int(round(value))) if abs(value - round(value)) < 1e-6 else f"{value:.2f}"


def title(name):
    """The title of the column of a score: `exact match` for `exact_match`."""
    return name.replace("_", " ")


def row(cells, widths):
    """A line of a table: each cell on the right of its column."""
    return "  ".join(cell.rjust(width) for cell, width in zip(cells, widths)).rstrip()


def shown_path(path):
    """A path as a run shows it: from the current directory when it is in it, as `runs/cas-pos/<run>.json`."""
    relative = os.path.relpath(path)
    return path if relative.startswith(os.pardir) else relative


def configuration(files, options=(), write=write):
    """Write where the values of a run come from: the files that it reads, then the options of its command line.

    `files` are the YAML file of its task, then the file of the values of every task, and `options`
    the options as they are typed: each one takes the place of the values that are before it.
    """
    typed = f", then the command line ({' '.join(options)})" if options else ""
    write(f"Configuration: {', then '.join(files)}{typed}")


def scores_of_types(metrics, write=write):
    """Write the scores of each type of entity, or of each part of speech, that a run computed on the test set: one line for each type.

    `metrics` has what `metrics.seqeval.scores` gives: the precision, the recall, the F1 and the
    number of entities of each type, by its name, among the scores of all the entities.
    """
    types = {name: scores for name, scores in metrics.items() if isinstance(scores, dict) and "f1" in scores}
    if not types:
        return
    columns = ("precision", "recall", "f1", "number")
    widths = [max(len(name) for name in types)] + [max(len(column), 6) for column in columns]
    write("")
    write(row([""] + list(columns), widths))
    for name, scores in types.items():
        cells = [number(scores.get(column)) if column != "number" else str(int(scores.get(column, 0))) for column in columns]
        write(name.ljust(widths[0]) + "  " + row(cells, widths[1:]))


def report(text, write=write):
    """Write the scores of each class of the test set, which are given as the text of a table: one line for each class.

    The table is written on its own lines. After the beginning of a message of the log, its first
    line, which has the titles of its columns, is not above them.
    """
    write("")
    for line in text.strip("\n").splitlines():
        write(line.rstrip())


def lines_of(scores):
    """One line for each score, its name then its value in a column: `scores` has each score by its name, {name: score}."""
    width = max((len(title(name)) for name in scores), default=0)
    return [f"    {title(name).ljust(width)}  {number(score)}" for name, score in scores.items()]


def scores_under(heading, scores, write=write):
    """Write scores under a heading, one line for each: the scores of the test set that are computed on all its labels, for instance."""
    write("")
    write(heading)
    for line in lines_of(scores):
        write(line)


def test_scores(scores, examples, path=None, write=write, unread=None):
    """Write the scores that a run computed on the test set, and where its results are.

    `scores` has each score by its name: {name: score}. `unread` is the number of answers of a
    decoder that could not be read as predictions, which are wrong ones: None for a run that has no answer.
    """
    scores_under(f"Test set: {examples} examples", scores, write)
    if unread is not None:
        write(f"Answers that could not be read: {unread} of {examples}")
    if path is not None:
        write(f"Results: {path}")
