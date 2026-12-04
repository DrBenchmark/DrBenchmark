"""The corpora that are saved: one format, whatever a corpus comes from.

A corpus is saved, for each of its subsets, in `corpora/<corpus>/<subset>/` (`default` for a corpus
that has no subset):

- `dataset/`: its splits, as the library `datasets` saves them (`save_to_disk`): a training set and
  a test set, and a validation set when the corpus has one. The classes of a column have their
  names there;
- `corpus.json`: its manifest. It says where the corpus comes from (the source and its revision,
  or the files and their SHA-256), when it was saved, its language, its licence when the source
  gives it, the size of its splits, its columns, the names of its classes, and a fingerprint of
  its examples.

The runs and the tools only read this format: a corpus that is downloaded, from the HuggingFace
Hub or from where its authors distribute it, is saved first, once, unless it is asked not to
use the network.
"""

import datetime
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import uuid

from . import registry, sources
from .. import dependencies, paths

MANIFEST = "corpus.json"
DATASET = "dataset"
# The directory of a corpus that has no subset
DEFAULT = "default"
# What the name of a directory begins with while a corpus is written in it
BEING_SAVED = ".saving-"
# The version of what is written here: a later one may add to the manifest
FORMAT = 1


class CorpusError(Exception):
    """A corpus cannot be read: the message says why, and what to do."""


def directory(corpus, subset=None, root=None):
    """Where a subset of a corpus is saved: in the directory of the corpora, or in `root`."""
    return os.path.join(root or paths.CORPORA_DIR, registry.name_of(corpus), registry.subset_of(corpus, subset) or DEFAULT)


def is_saved(path):
    return os.path.isfile(os.path.join(path, MANIFEST)) and os.path.isdir(os.path.join(path, DATASET))


def manifest_of(path):
    """The manifest of a corpus that is saved in a directory: None when it is not."""
    if not is_saved(path):
        return None
    with open(os.path.join(path, MANIFEST), encoding="utf-8") as f:
        return json.load(f)


def class_names(feature):
    """The names of the classes of a column of classes, or of lists of classes: None for another column.

    A list of classes is a `Sequence` or a `List` for `datasets`, depending on its version, and was a Python list for the oldest ones.
    """
    if isinstance(feature, list):
        feature = feature[0] if feature else None
    for candidate in (feature, getattr(feature, "feature", None)):
        names = getattr(candidate, "names", None)
        if names is not None:
            return list(names)
    return None


def kind_of(feature):
    """What a column has, for a reader: `string`, `class`, `list of class`..."""
    if isinstance(feature, list):
        return f"list of {kind_of(feature[0])}" if feature else "list"
    inner = getattr(feature, "feature", None)
    if inner is not None:
        return f"list of {kind_of(inner)}"
    if getattr(feature, "names", None) is not None:
        return "class"
    return str(getattr(feature, "dtype", type(feature).__name__))


def fingerprint(dataset):
    """SHA-256 of the examples of the splits, in their order, with the names of their classes."""
    digest = hashlib.sha256()
    for split in sorted(dataset):
        features = dataset[split].features
        classes = {column: class_names(feature) for column, feature in features.items() if class_names(feature) is not None}
        digest.update(json.dumps([split, classes], sort_keys=True, ensure_ascii=False).encode("utf-8"))
        for example in dataset[split]:
            digest.update(json.dumps(example, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
    return "sha256:" + digest.hexdigest()


def describe(dataset):
    """What the manifest says of the examples: the sizes of the splits, the columns and the names of the classes."""
    features = dataset[sorted(dataset)[0]].features
    return {
        "splits": {split: len(dataset[split]) for split in dataset},
        "columns": {column: kind_of(feature) for column, feature in features.items()},
        "classes": {column: class_names(feature) for column, feature in features.items() if class_names(feature) is not None},
        "fingerprint": fingerprint(dataset),
    }


def load_saved(path):
    """The corpus that is saved in a directory, with its splits."""
    from datasets import load_from_disk

    return load_from_disk(os.path.join(path, DATASET))


def check_splits(dataset, corpus):
    """Stop on a corpus that has no training set, or no test set.

    A corpus may have no validation set: the model that a run keeps is then the one of its last
    epoch. A set that has another name, as `dev`, is not read as one: the corpus is saved, and
    what saves it says that this set is not read.
    """
    missing = [split for split in sources.REQUIRED if split not in dataset]
    if missing:
        raise CorpusError(f"The corpus {corpus} has no split {', '.join(missing)}: a corpus has the splits {' and '.join(sources.REQUIRED)}, "
                          "and a split validation when it has a validation set")
    others = [split for split in dataset if split not in sources.SPLITS]
    if "validation" not in dataset and others:
        logging.warning(
            f"The corpus {corpus} has no split validation: a run keeps the model of its last epoch. "
            f"Its split{'s' if len(others) > 1 else ''} {', '.join(others)} {'are' if len(others) > 1 else 'is'} not read: the validation set of a corpus is its split `validation`.")


def code_of(language):
    """The code of a language as a manifest writes it, `en`: a language is given by its ISO 639 code, of two or three letters."""
    code = language.strip().lower()
    if not re.fullmatch("[a-z]{2,3}", code):
        raise CorpusError(f"{language} is not the code of a language: a language is given by its ISO 639 code, as fr, en or it")
    return code


def language_of(manifest):
    """The language of a corpus that is saved, from its manifest: an ISO 639 code, `fr`.

    The one that the manifest says, or the one of a subset of a corpus of the benchmark that
    was saved before a manifest said it. None for a corpus that does not say it: one of your
    own that was imported without its language.
    """
    if not manifest:
        return None
    return manifest.get("language") or registry.language_of(manifest.get("corpus") or "", manifest.get("subset"))


def named_in_results(manifest):
    """What the results of a run say of the corpus that it read, from its manifest: which corpus, in which language, from where, and the fingerprint of its examples."""
    return {**{name: manifest.get(name) for name in ("corpus", "subset")}, "language": language_of(manifest),
            **{name: manifest.get(name) for name in ("source", "fingerprint", "saved")}}


def write_manifest(path, corpus, subset=None, source=None, licence=None, saved=None, language=None):
    """Write the manifest of the corpus whose dataset is in a directory: it is written last, a corpus that has one is whole.

    `language` is the language of the corpus, when what saves it knows it. The one of a subset of
    a corpus of the benchmark is the one that the list of the corpora gives it.
    """
    written = {
        "format": FORMAT,
        "corpus": corpus,
        "subset": subset,
        "language": language or registry.language_of(corpus, subset),
        "source": source,
        "licence": licence,
        "saved": saved or datetime.date.today().isoformat(),
        # Of what is read back: what the runs will read
        **describe(load_saved(path)),
    }
    with open(os.path.join(path, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(written, f, ensure_ascii=False, indent=4)
        f.write("\n")
    return written


def save(dataset, path, corpus, subset=None, source=None, licence=None, replace=True, language=None):
    """Save a corpus in a directory, with its manifest.

    The corpus is written next to the directory, which then gets it at once: a corpus that is
    there is whole, even when several runs save it at the same time, as the jobs of a job
    array do. Without `replace`, the corpus that is already saved, by another of them, is kept.
    """
    check_splits(dataset, corpus)
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # A directory of its own for each process that saves the corpus, with the rights of any directory that is created
    temporary = os.path.join(os.path.dirname(path), f"{BEING_SAVED}{os.path.basename(path)}.{uuid.uuid4().hex}")
    os.mkdir(temporary)
    try:
        dataset.save_to_disk(os.path.join(temporary, DATASET))
        write_manifest(temporary, corpus, subset, source, licence, language=language)
        if replace and os.path.exists(path):
            shutil.rmtree(path)
        try:
            os.rename(temporary, path)
        except OSError:
            if not is_saved(path):
                raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return manifest_of(path)


def adopt(saved_dataset, path, corpus, subset=None, source=None, saved=None):
    """Make a saved corpus of a dataset that `datasets` saved somewhere else: the dataset is moved, not written again."""
    from datasets import load_from_disk

    check_splits(load_from_disk(saved_dataset), corpus)
    os.makedirs(path, exist_ok=True)
    shutil.move(saved_dataset, os.path.join(path, DATASET))
    return write_manifest(path, corpus, subset, source, saved=saved)


def fetch(corpus, subset, path, replace=True, language=None):
    """Read a corpus from its source and save it. `language` is the one of a dataset that is not a corpus of the benchmark, when it is known."""
    try:
        dataset = corpus.source.fetch(subset)
    except Exception as error:
        # A library that is not installed is not what the source did: the command says it, see `dependencies`
        if dependencies.library_of(error) is not None:
            raise
        raise CorpusError(f"The corpus {corpus.name}{f' (subset {subset})' if subset else ''} cannot be read from its source: {error}")
    source, licence = corpus.source.describe()
    return save(dataset, path, corpus.name, subset, source, licence, replace, language)


def how_to_save(dataset, subset):
    """What to do for a corpus that is not saved: a sentence."""
    corpus = registry.find(dataset)
    if corpus is None:
        return ("It is not a corpus of the benchmark: import it from your files with "
                f"`python -m drbenchmark.corpus.cli import --name {registry.name_of(dataset)} ...`.")
    if corpus.source is None:
        return (f"It is not on the HuggingFace Hub: prepare it from the files of its distribution with "
                f"`python -m drbenchmark.corpus.cli prepare {corpus.name} --from <directory>` (see the README of its recipe).")
    # A dataset of the Hub that is not a corpus of the benchmark is saved by the name of its repository
    of_the_subset = f" --subset {subset}" if subset and not registry.is_of_the_benchmark(dataset) else ""
    # The subsets of a corpus that are saved without their language are the ones of its own language: French, for a corpus of the benchmark
    language = registry.language_of(dataset, subset)
    in_its_language = f" --languages {language}" if language not in (None, corpus.language) else ""
    return f"Save it with `python -m drbenchmark.corpus.cli download {corpus.name}{of_the_subset}{in_its_language}`, {corpus.source.reached}."


def saved_directory(dataset, subset=None, root=None):
    """The directory where a subset of a corpus is saved: None when it is not saved."""
    path = directory(dataset, subset, root)
    return path if is_saved(path) else None


def not_saved(dataset, subset=None, root=None):
    """What is said of a corpus that is not saved: where it is looked for, and what to do."""
    subset = registry.subset_of(dataset, subset)
    of_the_subset = f" (subset {subset})" if subset else ""
    return (f"The corpus {dataset}{of_the_subset} is not in {os.path.abspath(directory(dataset, subset, root))}, where it is read.\n"
            + how_to_save(dataset, subset))


def load(dataset, subset=None, root=None, offline=False):
    """The corpus of a dataset, for a subset: read where it is saved.

    A corpus that is not saved is first read from its source and saved, unless `offline`
    forbids the network or the corpus has no source that can be read without its files.
    """
    subset = registry.subset_of(dataset, subset)
    path = saved_directory(dataset, subset, root)
    if path is None:
        corpus = registry.find(dataset)
        if offline or corpus is None or corpus.source is None:
            raise CorpusError(not_saved(dataset, subset, root))
        path = directory(dataset, subset, root)
        # Another run may save it at the same time: the first one that is saved is read by all of them
        fetch(corpus, subset, path, replace=False)
    return load_saved(path)


def verify(path):
    """What differs between a corpus that is saved and its manifest: nothing when it is as it was saved."""
    manifest = manifest_of(path)
    if manifest is None:
        return ["it is not saved"]
    found = describe(load_saved(path))
    return [f"{name}: {found[name]!r} instead of {manifest.get(name)!r}" for name in ("splits", "columns", "classes", "fingerprint") if found[name] != manifest.get(name)]


def saved_corpora(root=None):
    """The corpora that are saved: [(name of the directory of the corpus, name of the directory of the subset, manifest)]."""
    root = root or paths.CORPORA_DIR
    found = []
    for corpus in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        for subset in sorted(os.listdir(os.path.join(root, corpus))) if os.path.isdir(os.path.join(root, corpus)) else []:
            manifest = manifest_of(os.path.join(root, corpus, subset))
            if manifest is not None and not subset.startswith(BEING_SAVED):
                found.append((corpus, subset, manifest))
    return found


def build(examples, tags_column=None, class_columns=(), labels_columns=(), score_columns=(), words_columns=()):
    """A corpus, from the examples of its splits: {split: [example]}, as they are read in files.

    The columns that are named get their type: the classes of a column are the values it has,
    in alphabetical order (`O` first for the labels of words). An example gets an identifier,
    `id`, when the files give none. The other columns keep the type of their values.

    - `tags_column`: the labels of the words of a sentence;
    - `class_columns`: one class for an example;
    - `labels_columns`: several labels for an example, separated by `|` in a text. A column
      `<name>_one_hot` is added, with 0 or 1 for each label: the tasks with several labels read it;
    - `score_columns`: a number;
    - `words_columns`: the words of a sentence, separated by spaces in a text.
    """
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value

    def several(value):
        """The values of a cell that has several: a list, or a text where `|` separates them."""
        if isinstance(value, str):
            return [name.strip() for name in value.split("|") if name.strip()]
        return [str(name) for name in value or []]

    rows = {split: [dict(example) for example in examples[split]] for split in examples}
    for split, of_the_split in rows.items():
        for number, row in enumerate(of_the_split):
            for column in (tags_column, *class_columns, *labels_columns, *score_columns, *words_columns):
                if column is not None and column not in row:
                    raise CorpusError(f"The example {number + 1} of the split {split} has no column {column}: its columns are {', '.join(row)}")
            row.setdefault("id", str(number))
            row["id"] = str(row["id"])
            for column in words_columns:
                row[column] = row[column].split() if isinstance(row[column], str) else list(row[column])
            for column in class_columns:
                row[column] = str(row[column])
            for column in labels_columns:
                row[column] = several(row[column])
            for column in score_columns:
                try:
                    row[column] = float(row[column])
                except (TypeError, ValueError):
                    raise CorpusError(f"The example {number + 1} of the split {split} has no number in the column {column}: {row[column]!r}")
    everything = [row for of_the_split in rows.values() for row in of_the_split]
    if not everything:
        raise CorpusError("The files have no example")

    def names(column, first=()):
        found = {name for row in everything for name in (row[column] if isinstance(row[column], list) else [row[column]])}
        return [name for name in first if name in found] + sorted(found - set(first))

    typed = {"id": Value("string")}
    if tags_column is not None:
        typed[tags_column] = Sequence(ClassLabel(names=names(tags_column, first=("O",))))
    for column in class_columns:
        typed[column] = ClassLabel(names=names(column))
    for column in labels_columns:
        labels = names(column)
        typed[column] = Sequence(ClassLabel(names=labels))
        typed[f"{column}_one_hot"] = Sequence(Value("float32"))
        for row in everything:
            row[f"{column}_one_hot"] = [float(label in row[column]) for label in labels]
    for column in score_columns:
        typed[column] = Value("float32")
    for column in words_columns:
        typed[column] = Sequence(Value("string"))

    # The other columns: the type that their values have
    inferred = Dataset.from_list([{column: value for column, value in row.items() if column not in typed} for row in everything]).features
    columns = list(dict.fromkeys(column for row in everything for column in row))
    features = Features({column: typed.get(column) or inferred[column] for column in columns})
    return DatasetDict({
        split: Dataset.from_list([{column: row.get(column) for column in columns} for row in of_the_split], features=features)
        for split, of_the_split in rows.items()
    })


def load_for_tool(dataset, subset=None, offline=False):
    """The corpus of a dataset, for a tool: the tool stops with what to do when the corpus cannot be read."""
    try:
        return load(dataset, subset, offline=offline)
    except CorpusError as error:
        sys.exit(str(error) + (" Or do not give --offline: the corpus is then downloaded." if offline else ""))
