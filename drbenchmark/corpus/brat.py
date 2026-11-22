"""Documents that are annotated in the BRAT standoff format, as the sentences of a task that labels words.

A document is a text file, `<name>.txt`, and an annotation file, `<name>.ann`, whose lines `T` give
the entities: a label, and the positions of the characters of the entity in the text. An entity
may be made of several fragments: `T1<TAB>label 10 18;25 31<TAB>text`.

`sentences` gives the sentences of a document, with the words of each one and their labels in the
IOB2 format. The same rules are applied to every corpus that is read here:

- **the words** are the ones of `words_of`: a word, a number or a sign of punctuation;
- **an entity of several fragments** is as many entities, one for each fragment;
- **of two entities that have a word in common, the longest one is kept**, and the one that begins
  first when they have the same length: a model gives one label to a word;
- **a sentence** ends after a full stop, a question mark or an exclamation mark, and at the end of
  a line, unless an entity goes on after it: a document is longer than what a model reads.
"""

import os
import re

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


def corpus(directory, labels, split_of):
    """The corpus of the documents of a directory, in sentences: its three splits.

    `split_of` gives the split of a document, from the names of the documents. The examples of a
    split are the sentences of its documents, in the order of the names of the documents: they
    have a number, `id`, the name of their document, their words and the labels of their words.
    """
    import datasets

    names = documents(directory)
    where = split_of(names)
    features = datasets.Features({
        "id": datasets.Value("string"),
        "document_id": datasets.Value("string"),
        "tokens": datasets.Sequence(datasets.Value("string")),
        "ner_tags": datasets.Sequence(datasets.ClassLabel(names=tag_names(labels))),
    })
    examples = {split: [] for split in ("train", "validation", "test")}
    for name in names:
        for sentence in sentences(directory, name, labels):
            examples[where[name]].append({"id": str(sum(len(of_a_split) for of_a_split in examples.values())), **sentence})
    return datasets.DatasetDict({split: datasets.Dataset.from_list(of_the_split, features=features) for split, of_the_split in examples.items()})
