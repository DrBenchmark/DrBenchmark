"""The examples that are read in a file or in a saved dataset, and the predictions that are written."""

import csv
import dataclasses
import os

from .predictor import PredictError


FORMATS = ("text", "conll", "csv", "tsv")


# The format of a file that `--format` does not give, from the end of its name
EXTENSIONS = {".conll": "conll", ".conllu": "conll", ".iob": "conll", ".iob2": "conll", ".bio": "conll", ".csv": "csv", ".tsv": "tsv"}


@dataclasses.dataclass
class Examples:
    """Examples that are read: what a model is given, and the columns that are written with its predictions."""
    examples: list
    columns: list
    # The features of a dataset: they name its classes
    features: object = None


def format_of(path, given=None):
    if given is not None:
        return given
    return EXTENSIONS.get(os.path.splitext(path)[1].lower(), "text")


def read_conll(path, model, annotated):
    column = model.task.reference_column
    examples, words, labels = [], [], []

    def end_of_sentence():
        if words:
            examples.append({"tokens": list(words), **({column: list(labels)} if annotated else {})})
            words.clear()
            labels.clear()

    with open(path, encoding="utf-8") as f:
        for number_, line in enumerate(f, start=1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                end_of_sentence()
                continue
            if line.startswith("-DOCSTART-"):
                continue
            fields = line.split("\t") if "\t" in line else line.split()
            if annotated and len(fields) < 2:
                raise PredictError(f"{path}, line {number_}: a word and its label are expected, separated by a tabulation or a space")
            words.append(fields[0])
            labels.append(fields[-1])
    end_of_sentence()
    return Examples(examples, ["tokens"] + ([column] if annotated else []))


def read_table(path, model, annotated, words, delimiter):
    task = model.task
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        columns = list(reader.fieldnames or [])
        needed = list(task.inputs) + ([task.reference_column] if annotated else [])
        missing = [column for column in needed if column not in columns]
        if missing:
            raise PredictError(
                f"{path} has no column {', '.join(missing)}: its first line names its columns, which are {', '.join(columns) or 'none'}. "
                f"{model.name} reads the column{'s' if len(needed) > 1 else ''} {', '.join(needed)}.")
        examples = []
        for row in reader:
            example = dict(row)
            example.update(model.example(*(row[column] for column in task.inputs), words=words))
            examples.append(example)
    return Examples(examples, columns)


def read_text(path, model, words):
    examples = []
    with open(path, encoding="utf-8") as f:
        for number_, line in enumerate(f, start=1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            try:
                examples.append(model.example(*line.split("\t"), words=words))
            except PredictError as error:
                raise PredictError(f"{path}, line {number_}: {error}. The texts of an example are separated by tabulations.")
    return Examples(examples, list(model.task.inputs))


def read_dataset(path, model, annotated, split):
    from datasets import load_from_disk

    task = model.task
    dataset = load_from_disk(path)
    if hasattr(dataset, "keys"):
        # The splits of a dataset
        if split not in dataset:
            raise PredictError(f"{path} has no split {split}: its splits are {', '.join(dataset.keys())}. Give one with --split.")
        dataset = dataset[split]
    missing = [column for column in task.inputs if column not in dataset.column_names]
    if missing:
        raise PredictError(f"{path} has no column {', '.join(missing)}: its columns are {', '.join(dataset.column_names)}")
    columns = [column for column in [task.id_column, *task.inputs] if column in dataset.column_names]
    if annotated and task.reference_column in dataset.column_names:
        columns.append(task.reference_column)
    return Examples(list(dataset), columns, dataset.features)


def read_examples(path, model, annotated=False, words=False, split="test", file_format=None):
    """The examples of a file or of a saved dataset, for a model. `annotated`: with what the model should predict."""
    if os.path.isdir(path):
        return read_dataset(path, model, annotated, split)
    if not os.path.isfile(path):
        raise PredictError(f"{path} does not exist")

    file_format = format_of(path, file_format)
    labels_words = model.task.word_labels
    if file_format == "conll":
        if not labels_words:
            raise PredictError(f"{path}: {model.name} does not label words, its examples are not read in a CoNLL file. "
                               "They are read in a text file, or in a CSV or TSV file.")
        return read_conll(path, model, annotated)
    if labels_words and (annotated or file_format in ("csv", "tsv")):
        raise PredictError(
            f"{path}: {model.name} labels words, its {'annotated ' if annotated else ''}examples are read in a CoNLL file "
            "(`.conll`, or `--format conll`): one word per line, an empty line after each sentence"
            + (", and the label of a word at the end of its line." if annotated else "."))
    if file_format in ("csv", "tsv"):
        return read_table(path, model, annotated, words, "," if file_format == "csv" else "\t")
    if annotated:
        raise PredictError(
            f"{path}: the annotated examples of {model.name} are read in a CSV or TSV file (`.csv`, `.tsv`, or `--format`), "
            f"whose columns are {', '.join([*model.task.inputs, model.task.reference_column])}.")
    return read_text(path, model, words)


def references_of(model, read):
    """What the model should predict for annotated examples, and their identifiers."""
    task = model.task
    references = []
    for index, example in enumerate(read.examples):
        try:
            references.append(task.reference(example, model.labels, read.features))
        except KeyError as error:
            raise PredictError(f"The example {index + 1} has no column {error}: it is not annotated for {model.name}")
        except ValueError as error:
            raise PredictError(f"Example {index + 1}: {error}")
    identifiers = [example.get(task.id_column, index) for index, example in enumerate(read.examples)]
    return references, identifiers


def as_text(prediction, separator="|"):
    """A prediction, or what a column of an example has, as it is written in a file."""
    if isinstance(prediction, (list, tuple)):
        return separator.join(str(value) for value in prediction)
    if isinstance(prediction, float):
        return f"{prediction:.4f}"
    return str(prediction)


def write_predictions(file, model, read, predictions, references=None):
    """Write predictions: in the CoNLL format for the labels of words, in CSV for the other ones."""
    task = model.task
    if task.word_labels:
        for index, (example, prediction) in enumerate(zip(read.examples, predictions)):
            for position, word in enumerate(example["tokens"]):
                fields = [word] + ([references[index][position]] if references is not None else []) + [prediction[position]]
                file.write("\t".join(fields) + "\n")
            file.write("\n")
        return

    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(read.columns + ["prediction"])
    for index, (example, prediction) in enumerate(zip(read.examples, predictions)):
        row = []
        for column in read.columns:
            if references is not None and column == task.reference_column:
                row.append(as_text(references[index]))
            else:
                row.append(as_text(example[column], " " if task.inputs.get(column) == "words" else "|"))
        writer.writerow(row + [as_text(prediction)])


def scores_as_text(metrics, labels):
    """The scores of an evaluation: the ones of the whole, then the ones of each class."""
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
