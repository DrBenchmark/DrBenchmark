"""Files of corpora as their authors distribute them, written small for the tests: nothing is downloaded.

Documents in the BRAT standoff format, tables of entities, Parquet files and JSON lines, and what
reads back the corpus that a converter makes of them.
"""

import json

import pyarrow
import pyarrow.parquet


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def document(directory, name, text, entities=(), other=()):
    """A document in the BRAT standoff format: its text file, and its annotation file with an entity for each (label, words of the text)."""
    lines = [f"T{rank}\t{label} {text.index(words)} {text.index(words) + len(words)}\t{words}" for rank, (label, words) in enumerate(entities, start=1)]
    write(directory / f"{name}.txt", text)
    write(directory / f"{name}.ann", "".join(line + "\n" for line in (*lines, *other)))


def table(path, columns, rows):
    """A table of entities: a TSV file whose first line names its columns."""
    return write(path, "".join("\t".join(str(cell) for cell in row) + "\n" for row in (columns, *rows)))


def mention(name, text, label, words):
    """A row of a table of entities, as the corpora of the BSC write it: the document, a mark, the label, the positions of the entity and its words."""
    return name, "T1", label, text.index(words), text.index(words) + len(words), words


def parquet(path, rows, schema):
    path.parent.mkdir(parents=True, exist_ok=True)
    pyarrow.parquet.write_table(pyarrow.Table.from_pylist(rows, schema=schema), str(path))


def json_lines(path, rows):
    return write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def sentences(dataset):
    """What a corpus that labels words has, split by split: [(id, document, words, names of their labels)], the words and the labels of a sentence each as one text."""
    names = {split: dataset[split].features["ner_tags"].feature.names for split in dataset}
    return {split: [(row["id"], row.get("document_id"), " ".join(row["tokens"]), " ".join(names[split][tag] for tag in row["ner_tags"])) for row in dataset[split]] for split in dataset}


def classes(dataset, column="ner_tags"):
    """The names of the classes of a column of lists, in their order: the same ones in every split."""
    (names,) = {tuple(dataset[split].features[column].feature.names) for split in dataset}
    return list(names)


def tags_of(labels):
    """The classes of the words for the entities of a corpus: outside of any, then the first word and the next ones of each entity."""
    return ["O"] + [f"{prefix}-{label}" for label in labels for prefix in ("B", "I")]
