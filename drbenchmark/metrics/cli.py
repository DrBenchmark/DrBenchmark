"""Score predictions that are in a file, with the scores of a task of the benchmark.

    python -m drbenchmark.metrics.cli --task cas-pos --predictions predicted.conll --references annotated.conll
    python -m drbenchmark.metrics.cli --task cas-cls --predictions predicted.csv --references annotated.csv

No model is needed: the predictions may be the ones of another system. The scores are the
ones that a run of the task computes on its test set, for the whole file then for each class.

The two files have the same examples, in the same order:
- for a task that labels words, CoNLL files (`.conll`, or `--format conll`): one word per line,
  with its label at the end of the line, and an empty line after each sentence;
- for the other tasks, CSV or TSV files (`.csv`, `.tsv`, or `--format`) whose first line names
  the columns. The references are in the column of the answers of the dataset of the task, and
  the predictions in the column `prediction`, or in the one of `--column`: the name of a class,
  the names of several labels separated by `|`, a score, or the letters of the answers.

These are the files that `python -m drbenchmark.predict.cli` reads with `--evaluate` and writes
with `--output`. One file can be given twice when it has both: the references are then, in a
CoNLL file, the field before the last one.
"""

import argparse
import csv
import os
import sys

from . import as_text
from .. import dependencies
from ..task import registry

# The format of a file that `--format` does not give, from the end of its name
EXTENSIONS = {".conll": "conll", ".conllu": "conll", ".iob": "conll", ".iob2": "conll", ".bio": "conll", ".csv": "csv", ".tsv": "tsv"}
# The column of the predictions in the files that the command which predicts writes
PREDICTION = "prediction"


class ScoreError(Exception):
    """What is asked for cannot be done: the message says why."""


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=str, required=True,
                        help="Task whose scores are computed: one of the names of `python -m drbenchmark.train.cli --help`.")
    parser.add_argument("--predictions", type=str, required=True, metavar="FILE", help="File of the predictions.")
    parser.add_argument("--references", type=str, required=True, metavar="FILE", help="File of what was expected.")
    parser.add_argument("--format", type=str, default=None, choices=sorted(set(EXTENSIONS.values())),
                        help="Format of the two files (default: from the end of their names).")
    parser.add_argument("--column", type=str, default=PREDICTION,
                        help=f"Column of the predictions in a CSV or TSV file (default: {PREDICTION}).")
    return parser.parse_args()


def format_of(path, given=None):
    file_format = given or EXTENSIONS.get(os.path.splitext(path)[1].lower())
    if file_format is None:
        raise ScoreError(f"{path}: give the format of the file with --format, the end of its name does not say it")
    return file_format


def read_conll(path, field):
    """The sentences of a CoNLL file: [(words, labels)]. The label of a word is the field at this position of its line."""
    sentences, words, labels = [], [], []

    def end_of_sentence():
        if words:
            sentences.append((list(words), list(labels)))
            words.clear()
            labels.clear()

    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                end_of_sentence()
                continue
            if line.startswith("-DOCSTART-"):
                continue
            fields = line.split("\t") if "\t" in line else line.split()
            if len(fields) < 2 or len(fields) < -field:
                raise ScoreError(f"{path}, line {number}: a word and its label are expected, separated by a tabulation or a space")
            words.append(fields[0])
            labels.append(fields[field])
    end_of_sentence()
    return sentences


def read_column(path, column, delimiter):
    """The values of a column of a CSV or TSV file, and the ones of the other columns: (values, rows)."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        columns = list(reader.fieldnames or [])
        if column not in columns:
            raise ScoreError(f"{path} has no column {column}: its first line names its columns, which are {', '.join(columns) or 'none'}")
        rows = list(reader)
    return [row[column] for row in rows], rows


def labels_of_words(task, predictions, references):
    """The labels of the words of the sentences of two CoNLL files: what was expected, what is predicted, and their names."""
    same_file = os.path.realpath(predictions) == os.path.realpath(references)
    predicted = read_conll(predictions, -1)
    # A file that has both: the word, what was expected, then what is predicted
    expected = read_conll(references, -2 if same_file else -1)
    if len(predicted) != len(expected):
        raise ScoreError(f"{predictions} has {len(predicted)} sentences and {references} has {len(expected)}: they are not the same examples")
    for number, ((words, _), (reference_words, _)) in enumerate(zip(predicted, expected), start=1):
        if words != reference_words:
            raise ScoreError(f"Sentence {number}: the words of {predictions} are not the ones of {references}\n  {' '.join(words)}\n  {' '.join(reference_words)}")
    labels = sorted({label for _, sentence in predicted + expected for label in sentence})
    column = task.reference_column
    return (
        [task.reference({column: sentence}, labels) for _, sentence in expected],
        [task.reference({column: sentence}, labels) for _, sentence in predicted],
        labels, None,
    )


def answers(task, predictions, references, column, delimiter):
    """The answers of the examples of two CSV or TSV files: what was expected, what is predicted, their names and the identifiers."""
    predicted, predicted_rows = read_column(predictions, column, delimiter)
    expected, rows = read_column(references, task.reference_column, delimiter)
    if len(predicted) != len(expected):
        raise ScoreError(f"{predictions} has {len(predicted)} examples and {references} has {len(expected)}: they are not the same examples")
    identifiers = None
    if all(task.id_column in row for row in rows + predicted_rows) and rows:
        identifiers = [row[task.id_column] for row in rows]
        if identifiers != [row[task.id_column] for row in predicted_rows]:
            raise ScoreError(f"The examples of {predictions} are not the ones of {references}: their identifiers ({task.id_column}) differ")

    def names(value):
        """The names of classes that a value has: a class, or several separated by `|`."""
        return [name.strip() for name in value.split("|") if name.strip()]

    # The names of the classes: the ones that are in the files. A score and the letters of answers are not checked against them
    labels = sorted({name for value in expected + predicted for name in names(value)})
    column = task.reference_column

    def parsed(values, path):
        result = []
        for number, value in enumerate(values, start=1):
            try:
                result.append(task.reference({column: value}, labels))
            except ValueError as error:
                raise ScoreError(f"{path}, example {number}: {error}")
        return result

    return parsed(expected, references), parsed(predicted, predictions), labels, identifiers


def scores(task, predictions, references, file_format=None, column=PREDICTION):
    """The scores of the predictions of a file for a task, and the names of the classes that the files have."""
    for path in (predictions, references):
        if not os.path.isfile(path):
            raise ScoreError(f"{path} does not exist")
    formats = {format_of(path, file_format) for path in (predictions, references)}
    if len(formats) > 1:
        raise ScoreError(f"{predictions} and {references} do not have the same format: {' and '.join(sorted(formats))}")
    file_format, = formats

    if task.word_labels != (file_format == "conll"):
        raise ScoreError(
            "The labels of words are read in CoNLL files (`.conll`, or `--format conll`)" if task.word_labels
            else "The answers of this task are read in CSV or TSV files (`.csv`, `.tsv`, or `--format`): it does not label words")
    if task.word_labels:
        expected, predicted, labels, identifiers = labels_of_words(task, predictions, references)
    else:
        expected, predicted, labels, identifiers = answers(task, predictions, references, column, "," if file_format == "csv" else "\t")
    if not expected:
        raise ScoreError(f"{references} has no example")
    return task.metrics(expected, predicted, labels, identifiers), labels, len(expected)


@dependencies.said
def main():
    args = arguments()
    if args.task not in registry.TASKS:
        raise ScoreError(f"{args.task} is not a task of the benchmark. Its tasks are: {', '.join(sorted(registry.TASKS))}")
    metrics, labels, examples = scores(registry.load(args.task), args.predictions, args.references, args.format, args.column)
    print(f"{examples} examples of {args.predictions}")
    print(as_text(metrics, labels))


if __name__ == '__main__':
    try:
        main()
    except ScoreError as error:
        sys.exit(str(error))
