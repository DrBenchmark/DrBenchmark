"""Documents that are annotated in the BRAT standoff format, as the sentences of a task that labels words.

A document is a text file, `<name>.txt`, and an annotation file, `<name>.ann`, whose lines `T` give
the entities: a label, and the positions of the characters of the entity in the text. An entity
may be made of several fragments: `T1<TAB>label 10 18;25 31<TAB>text`.

Some corpora give the entities of all their documents in one table, with the same positions, next
to a directory of text files: `Table`. And some give the documents of each of their splits by
their names, in a file: `Listed`.

`sentences` gives the sentences of a document, with the words of each one and their labels in the
IOB2 format. The same rules are applied to every corpus that is read here:

- **the words** are the ones of `words_of`: a word, a number or a sign of punctuation;
- **an entity of several fragments** is as many entities, one for each fragment;
- **of two entities that have a word in common, the longest one is kept**, and the one that begins
  first when they have the same length: a model gives one label to a word;
- **a sentence** ends after a full stop, a question mark or an exclamation mark, and at the end of
  a line, unless an entity goes on after it: a document is longer than what a model reads.

The corpora whose splits are given, which `corpus_of` makes, have one more rule: **a character
that is never seen is no word**. Some of their files begin with a byte order mark, and have soft
hyphens and control characters: each would be a word, and the first word of an entity when the
entity begins with it. The two corpora of the benchmark that `corpus` splits are read as they
were before this rule.
"""

import csv
import os
import re
import unicodedata

# A number with its decimal or thousands separators, a word that ends with an apostrophe (`l'`), a word, or any other character that is not a space
WORD = re.compile(r"\d+(?:[.,]\d+)+|\w+['’]|\w+|[^\w\s]")
END_OF_SENTENCE = (".", "!", "?")


def words_of(text):
    """The words of a text, with their positions: [(start, end, word)]."""
    return [(match.start(), match.end(), match.group()) for match in WORD.finditer(text)]


def entities_of(annotations, labels):
    """The entities of an annotation file that have one of the labels, a fragment at a time: [(start, end, label)]."""
    fragments = []
    for line in annotations.splitlines():
        if not line.startswith("T"):
            continue
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        label, _, positions = fields[1].partition(" ")
        if label not in labels:
            continue
        for fragment in positions.split(";"):
            start, end = (int(position) for position in fragment.split())
            if end > start:
                fragments.append((start, end, label))
    return fragments


def labels_of(words, fragments):
    """The label of each word, in the IOB2 format: `O`, or `B-<label>` for the first word of an entity and `I-<label>` for its next ones.

    The longest entities are placed first: an entity that has a word in common with one that is
    placed is left out. Whether two words are in the same entity is returned with the labels:
    the number of the entity of each word, None for a word that is in none.
    """
    entity_of, label_of = [None] * len(words), [None] * len(words)
    placed = sorted(enumerate(fragments), key=lambda numbered: (-(numbered[1][1] - numbered[1][0]), numbered[1][0], numbered[0]))
    for number, (start, end, label) in placed:
        covered = [index for index, (word_start, word_end, _) in enumerate(words) if word_start < end and word_end > start]
        if not covered or any(entity_of[index] is not None for index in covered):
            continue
        for index in covered:
            entity_of[index], label_of[index] = number, label
    tags = []
    for index, label in enumerate(label_of):
        if label is None:
            tags.append("O")
        else:
            tags.append(("I-" if index > 0 and entity_of[index - 1] == entity_of[index] else "B-") + label)
    return tags, entity_of


def sentences_of(text, fragments):
    """The sentences of a text, with the words of each one and their labels: [(words, labels)]."""
    words = words_of(text)
    tags, entity_of = labels_of(words, fragments)
    sentences, first = [], 0
    for index, (_, end, word) in enumerate(words):
        last = index == len(words) - 1
        ends = last or word in END_OF_SENTENCE or "\n" in text[end:words[index + 1][0]]
        # An entity that goes on after the end of a sentence keeps its words together
        if ends and (last or entity_of[index] is None or entity_of[index] != entity_of[index + 1]):
            sentences.append(([word for _, _, word in words[first:index + 1]], tags[first:index + 1]))
            first = index + 1
    return sentences


def documents(directory):
    """The names of the documents of a directory, in alphabetical order: the text files that have an annotation file."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"{directory} does not exist: it has the text files and the annotation files of the corpus")
    return sorted(name[:-len(".txt")] for name in os.listdir(directory) if name.endswith(".txt") and os.path.isfile(os.path.join(directory, name[:-len(".txt")] + ".ann")))


def sentences(directory, name, labels):
    """The sentences of a document of a directory: [{document_id, tokens, ner_tags}], with the labels by their names."""
    with open(os.path.join(directory, name + ".txt"), encoding="utf-8", newline="") as f:
        text = f.read()
    with open(os.path.join(directory, name + ".ann"), encoding="utf-8", newline="") as f:
        fragments = entities_of(f.read(), labels)
    return [{"document_id": name, "tokens": words, "ner_tags": tags} for words, tags in sentences_of(text, fragments)]


def tag_names(labels):
    """The names of the classes of the words, for the labels of the entities: `O`, then `B-` and `I-` for each label."""
    return ["O"] + [f"{prefix}-{label}" for label in labels for prefix in ("B", "I")]


def features_of(labels):
    """The columns of a corpus that is read here: the number of a sentence, the name of its document, its words and their labels."""
    import datasets

    return datasets.Features({
        "id": datasets.Value("string"),
        "document_id": datasets.Value("string"),
        "tokens": datasets.Sequence(datasets.Value("string")),
        "ner_tags": datasets.Sequence(datasets.ClassLabel(names=tag_names(labels))),
    })


def dataset_of(examples, features, split):
    """The dataset of the sentences of a split. A split that has none is refused with its name: the library `datasets` refuses it in words of its own."""
    import datasets

    if not examples:
        raise ValueError(f"The {split} set has no sentence: no document of this split has a word")
    return datasets.Dataset.from_list(examples, features=features)


def seen(text):
    """A text with a space in the place of each character that is never seen: a byte order mark, a soft hyphen, a control character.

    The characters of the categories `Cc` and `Cf` of Unicode, but the ones that are spaces, as
    the end of a line. The positions of the other characters are the same ones: the entities
    are where they were.
    """
    return "".join(" " if unicodedata.category(character) in ("Cc", "Cf") and not character.isspace() else character for character in text)


def read(path):
    """The text of a file, with the ends of its lines as they are: the positions of the entities count them."""
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def annotated(directory, labels, names=None):
    """The documents of a directory with the entities that have one of the labels, in the order of their names: [(name, text, fragments)].

    The documents are the text files that have an annotation file, or the ones that are named:
    a name whose two files are not there is a `FileNotFoundError`, as a directory that does not
    exist or has no document.
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"{directory} does not exist")
    found = documents(directory)
    if names is not None:
        missing = sorted(set(names) - set(found))
        if missing:
            others = len(missing) - 1
            raise FileNotFoundError(f"{directory} does not have the text file and the annotation file of {missing[0]}" + (f", and of {others} other document{'s' if others > 1 else ''}" if others else ""))
        found = sorted(set(names))
    if not found:
        raise FileNotFoundError(f"{directory} has no document")
    return [(name, read(os.path.join(directory, name + ".txt")), entities_of(read(os.path.join(directory, name + ".ann")), labels)) for name in found]


class Listed:
    """The documents of a directory that a file names, one on each line: a corpus whose splits are lists of documents of one directory."""

    def __init__(self, directory, names):
        self.directory, self.names = directory, names

    def documents(self, labels):
        if not os.path.isfile(self.names):
            raise FileNotFoundError(f"{self.names} does not exist")
        # A name is given with or without the end of the name of its text file
        names = [line.strip()[:-len(".txt")] if line.strip().endswith(".txt") else line.strip() for line in read(self.names).splitlines() if line.strip()]
        return annotated(self.directory, labels, names)


class Table:
    """The documents of a directory of text files, with the entities that a table gives: a TSV file whose first line names its columns.

    A line of the table is an entity: the name of its document, without `.txt`, its label, and
    the positions of its first character and of the one after its last, as in an annotation file.
    The columns are found by their names, which differ from one corpus to another: `filename`,
    `label`, `off0` or `start_span`, `off1` or `end_span`. Every text file of the directory is a
    document, with or without an entity.
    """

    COLUMNS = {"document": ("filename",), "label": ("label",), "start": ("off0", "start_span"), "end": ("off1", "end_span")}

    def __init__(self, texts, table):
        self.texts, self.table = texts, table

    def documents(self, labels):
        if not os.path.isdir(self.texts):
            raise FileNotFoundError(f"{self.texts} does not exist")
        if not os.path.isfile(self.table):
            raise FileNotFoundError(f"{self.table} does not exist")
        names = sorted(name[:-len(".txt")] for name in os.listdir(self.texts) if name.endswith(".txt"))
        if not names:
            raise FileNotFoundError(f"{self.texts} has no document")
        fragments = {name: [] for name in names}
        with open(self.table, encoding="utf-8", newline="") as f:
            rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = next(rows, [])
            try:
                column = {what: next(header.index(name) for name in names_of if name in header) for what, names_of in self.COLUMNS.items()}
            except StopIteration:
                raise ValueError(f"{self.table} is not the table of the entities of a corpus: its first line names its columns, a document, a label and two positions, and is {header}")
            for row in rows:
                if len(row) <= max(column.values()):
                    continue
                name = row[column["document"]]
                if name.endswith(".txt"):
                    name = name[:-len(".txt")]
                if name not in fragments:
                    raise FileNotFoundError(f"{self.texts} does not have {name}.txt, a document that {self.table} gives entities to")
                start, end = int(row[column["start"]]), int(row[column["end"]])
                if row[column["label"]] in labels and end > start:
                    fragments[name].append((start, end, row[column["label"]]))
        return [(name, read(os.path.join(self.texts, name + ".txt")), fragments[name]) for name in names]


def documents_of(place, labels):
    """The documents of a place with their entities: a directory of BRAT documents, several of them, or what gives documents, as `Table` and `Listed`."""
    if isinstance(place, str):
        return annotated(place, labels)
    if isinstance(place, (list, tuple)):
        return [document for part in place for document in documents_of(part, labels)]
    return place.documents(labels)


def corpus_of(documents_of_splits, labels):
    """The corpus of the documents of each of its splits, in sentences: {split: [(name, text, fragments)]}.

    The examples of a split are the sentences of its documents, in the order that the documents
    are given in, numbered from one split to the next: they have a number, `id`, the name of
    their document, their words and the labels of their words. A character that is never seen
    is no word: see `seen`.
    """
    import datasets

    features, examples, number = features_of(labels), {}, 0
    for split, of_the_split in documents_of_splits.items():
        examples[split] = []
        for name, text, fragments in of_the_split:
            for words, tags in sentences_of(seen(text), fragments):
                examples[split].append({"id": str(number), "document_id": name, "tokens": words, "ner_tags": tags})
                number += 1
    return datasets.DatasetDict({split: dataset_of(of_the_split, features, split) for split, of_the_split in examples.items()})


def corpus(directory, labels, split_of):
    """The corpus of the documents of a directory, in sentences: its three splits.

    `split_of` gives the split of a document, from the names of the documents. The examples of a
    split are the sentences of its documents, in the order of the names of the documents: they
    have a number, `id`, the name of their document, their words and the labels of their words.
    """
    import datasets

    names = documents(directory)
    where = split_of(names)
    features = features_of(labels)
    examples = {split: [] for split in ("train", "validation", "test")}
    for name in names:
        for sentence in sentences(directory, name, labels):
            examples[where[name]].append({"id": str(sum(len(of_a_split) for of_a_split in examples.values())), **sentence})
    return datasets.DatasetDict({split: dataset_of(of_the_split, features, split) for split, of_the_split in examples.items()})


def corpus_of_splits(places, labels, corpus, archive):
    """The corpus of the documents of each of its splits, in sentences, for a corpus that is distributed with its splits: {split: where its documents are}.

    The documents of a split are the ones of a directory of BRAT documents, of several
    directories, or of what gives documents: `Table`, `Listed`. The splits are the ones that are
    given, in their order: a corpus that has no validation set gives nothing for it. What is
    not where it is expected is a `FileNotFoundError`, which names the corpus and its archive.
    """
    documents_of_splits = {}
    for split, place in places.items():
        try:
            documents_of_splits[split] = documents_of(place, labels)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{error}: the directory of {corpus} has the documents of its {split} set there, as its archive {archive} unpacks")
    return corpus_of(documents_of_splits, labels)
