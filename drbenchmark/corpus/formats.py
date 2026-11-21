"""The files that a corpus is imported from and exported to: CoNLL, CSV, TSV and JSON lines.

A file has the examples of one split. The examples are read as they are written: the
values of a CSV file are texts, and `store.build` gives each column its type.
"""

import csv
import json

FORMATS = ("conll", "csv", "tsv", "jsonl")
# The format of a file, from the end of its name
EXTENSIONS = {".conll": "conll", ".conllu": "conll", ".iob": "conll", ".iob2": "conll", ".bio": "conll",
              ".csv": "csv", ".tsv": "tsv", ".jsonl": "jsonl"}
# What separates the labels of an example that has several, in a CSV or TSV file
SEPARATOR = "|"


class FormatError(Exception):
    """A file cannot be read as its format says: the message says where."""


def read_conll(path, tags_column):
    """The sentences of a CoNLL file: one word per line with its label at the end of the line, an empty line after each sentence."""
    examples, words, labels = [], [], []

    def end_of_sentence():
        if words:
            examples.append({"tokens": list(words), tags_column: list(labels)})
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
            if len(fields) < 2:
                raise FormatError(f"{path}, line {number}: a word and its label are expected, separated by a tabulation or a space")
            words.append(fields[0])
            labels.append(fields[-1])
    end_of_sentence()
    return examples


def read_table(path, delimiter):
    """The rows of a CSV or TSV file whose first line names the columns."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            raise FormatError(f"{path} is empty: its first line names its columns")
        return [dict(row) for row in reader]


def read_jsonl(path):
    """The examples of a file that has one JSON object per line."""
    examples = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise FormatError(f"{path}, line {number}: {error}")
            if not isinstance(example, dict):
                raise FormatError(f"{path}, line {number}: an object with the columns of an example is expected")
            examples.append(example)
    return examples


def read(path, file_format, tags_column="ner_tags"):
    """The examples of a file, as dictionaries."""
    if file_format == "conll":
        return read_conll(path, tags_column)
    if file_format in ("csv", "tsv"):
        return read_table(path, "," if file_format == "csv" else "\t")
    if file_format == "jsonl":
        return read_jsonl(path)
    raise FormatError(f"{file_format} is not a format: the formats are {', '.join(FORMATS)}")


def write_conll(path, examples, words_column, tags_column):
    with open(path, "w", encoding="utf-8") as f:
        for example in examples:
            for word, tag in zip(example[words_column], example[tags_column]):
                f.write(f"{word}\t{tag}\n")
            f.write("\n")


def write_table(path, examples, columns, delimiter, lists=None):
    """Write examples in a CSV or TSV file. `lists`: what separates the values of each column that has several."""
    lists = lists or {}
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=delimiter, lineterminator="\n")
        writer.writerow(columns)
        for example in examples:
            row = []
            for column in columns:
                value = example[column]
                if isinstance(value, (list, tuple)):
                    value = lists.get(column, SEPARATOR).join(str(item) for item in value)
                row.append("" if value is None else value)
            writer.writerow(row)


def write_jsonl(path, examples):
    with open(path, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
