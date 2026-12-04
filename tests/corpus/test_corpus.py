"""Tests of the corpora: the format they are saved in, where they come from, and the command that manages them.

Nothing is downloaded: the HuggingFace Hub is replaced by the synthetic datasets, and an
address of the web by a file of the disk (`file://`).
"""

import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
import threading
import types
import zipfile

import pytest
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

import synthetic
from helpers import ALL_TASKS, OF_OTHER_CORPORA, REPO, close, copy_package, python_m, read_json, use_repository

from drbenchmark.corpus import base, cli, formats, registry, sources, store
from drbenchmark.task import registry as tasks

SPLITS = ("train", "validation", "test")
REVISION = "0123456789abcdef0123456789abcdef01234567"
# The corpora of the benchmark, which is in French, and the other ones that the catalogue has, in another language
BENCHMARK = [corpus for corpus in registry.CORPORA.values() if corpus.language == registry.FRENCH]
ELSEWHERE = [corpus for corpus in registry.CORPORA.values() if corpus.language != registry.FRENCH]
# The subsets of the corpora of the benchmark that are on the HuggingFace Hub
ON_THE_HUB = [(corpus.name, subset) for corpus in BENCHMARK if isinstance(corpus.source, sources.Hub) for subset in corpus.subsets]
# The subsets of the ones that are read where their authors distribute them
ON_THE_WEB = [(corpus.name, subset) for corpus in BENCHMARK if isinstance(corpus.source, sources.Web) for subset in corpus.subsets]
# A language that no corpus of the catalogue has
NOWHERE = "zu"


def in_languages(languages, corpora=None):
    """The subsets that the corpora of the catalogue have in languages, in the order of the corpora: [(corpus, subset)]. The ones of some corpora, when they are given."""
    return [(corpus, subset) for corpus in (registry.CORPORA.values() if corpora is None else corpora) for subset in corpus.in_languages(languages)]


def small_corpus(labels=("first", "second"), sizes=(4, 2, 2)):
    """A corpus of texts with one class, whose examples are numbered through its splits."""
    features = Features({"id": Value("string"), "text": Value("string"), "label": ClassLabel(names=list(labels))})
    splits, first = {}, 0
    for split, size in zip(SPLITS, sizes):
        numbers = range(first, first + size)
        splits[split] = Dataset.from_dict(
            {"id": [str(number) for number in numbers], "text": [f"texte {number}" for number in numbers], "label": [number % len(labels) for number in numbers]},
            features=features)
        first += size
    return DatasetDict(splits)


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """A repository whose corpora are the ones of the tests: the package that is imported reads and writes there."""
    root = tmp_path / "repository"
    root.mkdir()
    use_repository(monkeypatch, root)
    return root


@pytest.fixture
def web(monkeypatch):
    """The web: it gives the synthetic datasets of the corpora that are read where their authors distribute them, and records what it is asked for.

    A source whose files are on the disk, the one of a test, is read as it is.
    """
    asked, read = [], sources.Web.fetch

    def fetch(self, subset):
        if all(url.startswith("file://") for files in self.files.values() for url, _ in files.values()):
            return read(self, subset)
        asked.append((self.converter, subset))
        self.fetched = subset
        return synthetic.dataset_of(self.converter, subset)

    monkeypatch.setattr(sources.Web, "fetch", fetch)
    return asked


@pytest.fixture
def hub(monkeypatch, web):
    """The HuggingFace Hub: it gives the synthetic datasets, and records what it is asked for."""
    asked = []

    def fetch(self, subset):
        asked.append((self.repository, subset))
        if not self.repository.startswith("DrBenchmark/"):
            return small_corpus()
        return synthetic.dataset_of(self.repository.split("/")[1].lower(), subset)

    monkeypatch.setattr(sources.Hub, "fetch", fetch)
    monkeypatch.setattr(sources.Hub, "describe", lambda self: ({"type": "hub", "repository": self.repository, "revision": self.revision or REVISION}, "cc-by-4.0"))
    return asked


@pytest.fixture
def corpus_command(repository, monkeypatch, capsys):
    """Run `python -m drbenchmark.corpus.cli` with arguments, in the repository of the test: what it prints."""
    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["cli", *(str(argument) for argument in arguments)])
        capsys.readouterr()
        cli.main()
        return capsys.readouterr().out

    return run


def refused(command, *arguments):
    """The message of a command that stops on what it is asked for."""
    with pytest.raises(store.CorpusError) as error:
        command(*arguments)
    return str(error.value)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def readable(dataset):
    """The examples of the splits of a corpus, with the names of their classes."""
    return {split: cli.readable(dataset[split]) for split in SPLITS}


# ---------------------------------------------------------------------------------------------
# The files that a corpus is read from and written to
# ---------------------------------------------------------------------------------------------

def test_conll_file_is_read(tmp_path):
    path = write(tmp_path / "corpus.conll", "-DOCSTART- -X- O\n\nLe\tO\npatient\tB-PER\n\n\ntousse O\n. extra O\r\n")
    assert formats.read(str(path), "conll") == [
        {"tokens": ["Le", "patient"], "ner_tags": ["O", "B-PER"]},
        # Separated by spaces, and the label is the last field of a line; the last sentence has no empty line after it
        {"tokens": ["tousse", "."], "ner_tags": ["O", "O"]},
    ]
    assert formats.read(str(path), "conll", tags_column="pos_tags")[0] == {"tokens": ["Le", "patient"], "pos_tags": ["O", "B-PER"]}


def test_conll_line_without_label_is_refused(tmp_path):
    path = write(tmp_path / "corpus.conll", "Le\tO\npatient\n")
    with pytest.raises(formats.FormatError) as error:
        formats.read(str(path), "conll")
    assert str(error.value) == f"{path}, line 2: a word and its label are expected, separated by a tabulation or a space"


@pytest.mark.parametrize("file_format, delimiter", [("csv", ","), ("tsv", "\t")])
def test_table_is_read(file_format, delimiter, tmp_path):
    path = write(tmp_path / f"corpus.{file_format}", delimiter.join(["id", "text", "label"]) + "\n"
                 + delimiter.join(["a", '"une toux, sèche"' if delimiter == "," else "une toux, sèche", "first"]) + "\n")
    assert formats.read(str(path), file_format) == [{"id": "a", "text": "une toux, sèche", "label": "first"}]


def test_empty_table_is_refused(tmp_path):
    path = write(tmp_path / "corpus.csv", "")
    with pytest.raises(formats.FormatError, match="is empty: its first line names its columns"):
        formats.read(str(path), "csv")


def test_json_lines_are_read(tmp_path):
    path = write(tmp_path / "corpus.jsonl", '{"text": "une toux", "label": "first"}\n\n{"text": "é", "labels": ["a", "b"]}\n')
    assert formats.read(str(path), "jsonl") == [{"text": "une toux", "label": "first"}, {"text": "é", "labels": ["a", "b"]}]

    for text, expected in (('{"text": "a"}\n{not json\n', ", line 2: "), ('["a list"]\n', ", line 1: an object with the columns of an example is expected")):
        with pytest.raises(formats.FormatError) as error:
            formats.read(str(write(path, text)), "jsonl")
        assert str(error.value).startswith(str(path) + expected)


def test_unknown_format_is_refused(tmp_path):
    with pytest.raises(formats.FormatError, match="xml is not a format: the formats are conll, csv, tsv, jsonl"):
        formats.read(str(tmp_path / "corpus.xml"), "xml")


def test_files_are_written_as_they_are_read(tmp_path):
    sentences = [{"tokens": ["Le", "patient"], "ner_tags": ["O", "B-PER"]}, {"tokens": ["tousse"], "ner_tags": ["O"]}]
    formats.write_conll(str(tmp_path / "written.conll"), sentences, "tokens", "ner_tags")
    assert (tmp_path / "written.conll").read_text(encoding="utf-8") == "Le\tO\npatient\tB-PER\n\ntousse\tO\n\n"
    assert formats.read(str(tmp_path / "written.conll"), "conll") == sentences

    examples = [{"id": "a", "text": 'une "toux", sèche', "labels": ["x", "y"], "words": ["une", "toux"], "score": 2.5, "nothing": None}]
    formats.write_table(str(tmp_path / "written.csv"), examples, list(examples[0]), ",", {"words": " "})
    assert formats.read(str(tmp_path / "written.csv"), "csv") == [
        {"id": "a", "text": 'une "toux", sèche', "labels": "x|y", "words": "une toux", "score": "2.5", "nothing": ""}]
    formats.write_jsonl(str(tmp_path / "written.jsonl"), examples)
    assert formats.read(str(tmp_path / "written.jsonl"), "jsonl") == examples
    assert "sèche" in (tmp_path / "written.jsonl").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# A corpus that is built from the examples of files
# ---------------------------------------------------------------------------------------------

def test_columns_of_a_built_corpus_get_their_types():
    rows = [
        {"tokens": ["Le", "patient"], "ner_tags": ["O", "B-PER"], "label": "second", "specialities": "virology|etiology", "score": "2.5", "sentence": "il tousse", "other": "x"},
        {"tokens": ["Paris"], "ner_tags": ["B-LOC"], "label": "first", "specialities": "", "score": 1, "sentence": "non", "other": "y"},
    ]
    dataset = store.build(
        {"train": rows, "validation": rows[:1], "test": rows[1:]},
        tags_column="ner_tags", class_columns=["label"], labels_columns=["specialities"], score_columns=["score"], words_columns=["sentence"])
    assert {split: len(dataset[split]) for split in dataset} == {"train": 2, "validation": 1, "test": 1}
    assert store.describe(dataset)["columns"] == {
        "tokens": "list of string", "ner_tags": "list of class", "label": "class", "specialities": "list of class", "score": "float32",
        "sentence": "list of string", "other": "string", "id": "string", "specialities_one_hot": "list of float32",
    }
    # The classes are the values of the column in every split, in alphabetical order: `O` first for the labels of words
    assert store.describe(dataset)["classes"] == {"ner_tags": ["O", "B-LOC", "B-PER"], "label": ["first", "second"], "specialities": ["etiology", "virology"]}
    assert dataset["train"][0] == {
        "tokens": ["Le", "patient"], "ner_tags": [0, 2], "label": 1, "specialities": [1, 0], "score": 2.5, "sentence": ["il", "tousse"], "other": "x",
        # An identifier is given to the examples that have none: their number in their split
        "id": "0", "specialities_one_hot": [1.0, 1.0],
    }
    assert dataset["test"][0]["specialities"] == [] and dataset["test"][0]["specialities_one_hot"] == [0.0, 0.0]
    # A class that the training set does not have is a class of the corpus
    assert dataset["validation"].features["ner_tags"].feature.names == ["O", "B-LOC", "B-PER"]


def test_identifiers_of_the_files_are_kept():
    rows = [{"id": 12, "text": "a", "label": "x"}, {"id": "b", "text": "b", "label": "y"}]
    dataset = store.build({split: rows for split in SPLITS}, class_columns=["label"])
    assert dataset["train"]["id"] == ["12", "b"]


@pytest.mark.parametrize("columns, rows, expected", [
    ({"class_columns": ["label"]}, [{"text": "a"}], "The example 1 of the split train has no column label: its columns are text"),
    ({"score_columns": ["score"]}, [{"score": "1"}, {"score": "high"}], "The example 2 of the split train has no number in the column score: 'high'"),
    ({}, [], "The files have no example"),
])
def test_corpus_that_cannot_be_built_is_refused(columns, rows, expected):
    with pytest.raises(store.CorpusError) as error:
        store.build({split: rows for split in SPLITS}, **columns)
    assert str(error.value) == expected


# ---------------------------------------------------------------------------------------------
# The format of a saved corpus
# ---------------------------------------------------------------------------------------------

def test_directory_of_a_corpus(repository, tmp_path):
    assert store.directory("DrBenchmark/CAS", "pos") == str(repository / "corpora" / "cas" / "pos")
    assert store.directory("CAS", "pos") == store.directory("cas", "pos") == store.directory("DrBenchmark/CAS", "pos")
    # A corpus without subset, and another directory of corpora
    assert store.directory("DrBenchmark/DiaMED") == str(repository / "corpora" / "diamed" / "default")
    assert store.directory("mycorpus", None, str(tmp_path)) == str(tmp_path / "mycorpus" / "default")
    # The dataset of another organisation is not the corpus of the benchmark
    assert store.directory("Someone/CAS", "pos") == str(repository / "corpora" / "someone__cas" / "pos")
    # The only subset of a corpus of the benchmark is the one that is meant without a name
    assert store.directory("DrBenchmark/MORFITT") == store.directory("DrBenchmark/MORFITT", "source") == str(repository / "corpora" / "morfitt" / "source")
    assert store.directory("Someone/MORFITT") == str(repository / "corpora" / "someone__morfitt" / "default")


def test_names_of_the_corpora():
    assert registry.name_of("DrBenchmark/QUAERO") == registry.name_of("QUAERO") == registry.name_of("quaero/") == "quaero"
    assert registry.name_of("Someone/QUAERO") == "someone__quaero"
    assert sorted(registry.CORPORA) == sorted(corpus.name.lower() for corpus in registry.CORPORA.values())

    quaero = registry.find("DrBenchmark/QUAERO")
    assert (quaero.name, quaero.subsets, quaero.source.repository, quaero.converter) == ("QUAERO", ("emea", "medline"), "DrBenchmark/QUAERO", None)
    assert registry.find("quaero") is quaero and registry.is_of_the_catalogue("QUAERO")
    # A corpus that is not on the Hub
    deft = registry.find("DrBenchmark/DEFT2019")
    assert (deft.subsets, deft.source, deft.converter) == ((None,), None, "deft2019")
    # A dataset of the Hub that is not of the benchmark, and a corpus of one's own
    other = registry.find("Someone/QUAERO")
    assert (other.name, other.source.repository) == ("Someone/QUAERO", "Someone/QUAERO") and not registry.is_of_the_catalogue("Someone/QUAERO")
    assert (registry.find("/Someone/QUAERO/").name, registry.find("Someone/QUAERO/").source.repository) == ("Someone/QUAERO", "Someone/QUAERO")
    assert registry.find("mycorpus") is None


@pytest.mark.parametrize("task", ALL_TASKS, ids=lambda task: task.name)
def test_corpus_of_every_task_is_in_the_registry(task):
    """The command that saves the corpora saves the one of each task, where its runs read it."""
    corpus = registry.find(task.config["dataset"])
    assert corpus is registry.CORPORA[task.recipe] and task.subset in corpus.subsets
    assert store.directory(task.config["dataset"], task.subset) == str(REPO / "corpora" / task.recipe / (task.subset or "default"))


def test_every_subset_of_the_registry_is_the_one_of_a_task():
    used = {(task.recipe, task.subset) for task in ALL_TASKS}
    assert {(corpus.key, subset) for corpus in BENCHMARK for subset in corpus.subsets} == used and len(BENCHMARK) == 19
    # The corpora of the other languages: each subset of the language of a corpus is the one of a task of the table, which is not one of the benchmark
    elsewhere = {(task.recipe, task.subset) for task in OF_OTHER_CORPORA}
    assert {(corpus.key, subset) for corpus in ELSEWHERE for subset in corpus.subsets} == elsewhere and not elsewhere & used
    assert NOWHERE not in {language for corpus in registry.CORPORA.values() for language in corpus.languages()}


def test_subsets_in_other_languages_are_the_ones_of_the_tasks_in_these_languages():
    """The list of the corpora and the table of the tasks say the same of the other languages: what `download --languages` saves is what `<task>@<language>` reads."""
    in_the_registry = {(name, language, subset) for name, corpus in registry.CORPORA.items() for language in corpus.others for subset in corpus.in_languages([language])}
    of_the_tasks = {(task.split("-")[0], language, subset) for task, languages in tasks.OTHER_LANGUAGES.items() for language, subset in languages.items()}
    assert in_the_registry == of_the_tasks and len([name for name, _, _ in in_the_registry if name in ("e3c", "mantragsc")]) == 17
    # The tasks follow from what the classes of the corpora say: a task is in the languages that have its subset, in their order
    of_two_corpora = {task: languages for task, languages in tasks.OTHER_LANGUAGES.items() if task.split("-")[0] in ("e3c", "mantragsc")}
    assert of_two_corpora == {
        "e3c-ner_clinical": {"eu": "Basque_clinical", "en": "English_clinical", "it": "Italian_clinical", "es": "Spanish_clinical"},
        "e3c-ner_temporal": {"eu": "Basque_temporal", "en": "English_temporal", "it": "Italian_temporal", "es": "Spanish_temporal"},
        "mantragsc-ner_emea": {"de": "de_emea", "en": "en_emea", "es": "es_emea", "nl": "nl_emea"},
        "mantragsc-ner_medline": {"de": "de_medline", "es": "es_medline", "nl": "nl_medline"},
        "mantragsc-ner_patents": {"de": "de_patents", "en": "en_patents"},
    }
    assert [list(languages) for languages in of_two_corpora.values()] == [["eu", "en", "it", "es"]] * 2 + [["de", "en", "es", "nl"], ["de", "es", "nl"], ["de", "en"]]
    # The task of a corpus that has one subset reads the subset of each of its other languages, and the task of a corpus of another language is one in the other
    # languages of this corpus, for the subsets that these languages have
    assert tasks.OTHER_LANGUAGES["medexpqa-mcqa"] == {"en": "en", "es": "es", "it": "it"}
    assert tasks.OTHER_LANGUAGES["multicardioner-ner_drug"] == {"en": "drug_en", "it": "drug_it"} and "multicardioner-ner_disease" not in tasks.OTHER_LANGUAGES
    # A subset is in one language, and the ones of the language of a corpus are its own subsets: the French ones, for a corpus of the benchmark
    subsets = [(name, subset) for name, _, subset in in_the_registry]
    assert len(set(subsets)) == len(subsets) and not set(subsets) & {(name, subset) for name, corpus in registry.CORPORA.items() for subset in corpus.subsets}
    assert all(language != registry.CORPORA[name].language and store.code_of(language) == language for name, language, _ in in_the_registry)
    assert registry.FRENCH == tasks.FRENCH == "fr"


def test_language_of_a_subset_of_a_corpus():
    e3c, quaero = registry.find("E3C"), registry.find("QUAERO")
    assert e3c.languages() == ("fr", "eu", "en", "it", "es") and quaero.languages() == ("fr",)
    assert registry.find("MANTRAGSC").languages() == ("fr", "de", "en", "es", "nl")
    assert (e3c.language_of("French_clinical"), e3c.language_of("Italian_temporal"), e3c.language_of("Klingon_clinical")) == ("fr", "it", None)
    # By the name of the dataset, as the YAML file of a task gives it, or by the one of the corpus
    assert registry.language_of("DrBenchmark/E3C", "English_clinical") == registry.language_of("e3c", "English_clinical") == "en"
    assert registry.language_of("DrBenchmark/MANTRAGSC", "nl_medline") == "nl" and registry.language_of("DrBenchmark/MANTRAGSC", "en_medline") is None
    # The subsets of the benchmark are French. The only subset of a corpus is the one that is meant without its name
    for task in ALL_TASKS:
        assert registry.language_of(task.config["dataset"], task.subset) == "fr", task
    assert registry.language_of("DrBenchmark/DiaMED") == registry.language_of("DrBenchmark/MORFITT") == "fr" and registry.language_of("DrBenchmark/CAS") is None
    # What is not a corpus of the catalogue does not say its language here
    assert registry.language_of("Someone/E3C", "English_clinical") is None and registry.language_of("mycorpus") is None

    # The subsets of languages, in the order that the languages are asked in: the ones of the benchmark for French
    assert e3c.in_languages(["it", "fr"]) == ("Italian_clinical", "Italian_temporal", "French_clinical", "French_temporal")
    assert e3c.in_languages(["en", "en", "de"]) == ("English_clinical", "English_temporal") and quaero.in_languages(["en"]) == ()
    assert registry.find("DiaMED").in_languages(["fr"]) == (None,)


def test_saved_corpus_has_its_dataset_and_its_manifest(tmp_path):
    path = tmp_path / "corpora" / "mycorpus" / "default"
    source = {"type": "files", "format": "csv"}
    manifest = store.save(small_corpus(), str(path), "mycorpus", None, source, "cc-by-4.0")

    assert sorted(entry.name for entry in path.iterdir()) == ["corpus.json", "dataset"]
    assert manifest == read_json(path / "corpus.json") == store.manifest_of(str(path))
    assert manifest.pop("saved") == __import__("datetime").date.today().isoformat()
    assert manifest == {
        "format": 1, "corpus": "mycorpus", "subset": None, "language": None, "source": source, "licence": "cc-by-4.0",
        "splits": {"train": 4, "validation": 2, "test": 2},
        "columns": {"id": "string", "text": "string", "label": "class"},
        "classes": {"label": ["first", "second"]},
        # The same one with every version of `datasets`: it is the one of the examples, not of their files
        "fingerprint": "sha256:400055783e44a3335cacfff0231bd207b14d7b834da1cef5ffdf1866a02e0acf",
    }
    assert store.is_saved(str(path)) and store.verify(str(path)) == []
    read = store.load_saved(str(path))
    assert readable(read) == readable(small_corpus()) and read["train"].features["label"].names == ["first", "second"]
    # Nothing is left of what the corpus was written in
    assert [entry.name for entry in path.parent.iterdir()] == ["default"]


def test_manifest_says_the_language_of_a_corpus(tmp_path):
    """The language that is given, or the one of a subset of a corpus of the benchmark. A corpus of one's own may not say it."""
    def saved(name, subset=None, **more):
        return store.save(small_corpus(), store.directory(name, subset, str(tmp_path)), name, subset, **more)

    assert saved("mycorpus", language="it")["language"] == "it" and saved("other")["language"] is None
    assert saved("E3C", "French_clinical")["language"] == "fr" and saved("DrBenchmark/E3C", "English_clinical")["language"] == "en"
    assert saved("e3c", "Spanish_temporal")["language"] == "es" and saved("Someone/E3C", "English_clinical")["language"] is None
    assert list(saved("mycorpus", language="it"))[:4] == ["format", "corpus", "subset", "language"]
    assert read_json(tmp_path / "mycorpus" / "default" / "corpus.json")["language"] == "it"

    # A corpus that was saved before the manifests said the language: the one of its subset, for a corpus of the benchmark
    for name, subset, language in (("QUAERO", "emea", "fr"), ("MANTRAGSC", "de_patents", "de"), ("mycorpus", None, None), ("DiaMED", None, "fr")):
        path = tmp_path / "before" / registry.name_of(name) / (subset or "default")
        manifest = store.save(small_corpus(), str(path), name, subset)
        del manifest["language"]
        (path / "corpus.json").write_text(json.dumps(manifest))
        assert "language" not in store.manifest_of(str(path)) and store.language_of(store.manifest_of(str(path))) == language
        assert store.verify(str(path)) == []
    assert store.language_of(None) is None and store.language_of({}) is None
    # What a manifest says is what is read
    assert store.language_of({"corpus": "QUAERO", "subset": "emea", "language": "en"}) == "en"


def test_language_is_given_by_its_code():
    assert [store.code_of(language) for language in ("fr", "EN", " it ", "eus")] == ["fr", "en", "it", "eus"]
    for language in ("French", "fran", "f", "f1", "fr-FR", "", "fr en"):
        with pytest.raises(store.CorpusError) as error:
            store.code_of(language)
        assert str(error.value) == f"{language} is not the code of a language: a language is given by its ISO 639 code, as fr, en or it"


def test_results_name_the_corpus_with_its_language(tmp_path):
    """What a run writes of the corpus that it read: see `sources` in its results."""
    manifest = store.save(small_corpus(), str(tmp_path / "e3c" / "Italian_clinical"), "E3C", "Italian_clinical", {"type": "hub"})
    assert store.named_in_results(manifest) == {
        "corpus": "E3C", "subset": "Italian_clinical", "language": "it", "source": {"type": "hub"}, "fingerprint": manifest["fingerprint"], "saved": manifest["saved"]}
    assert list(store.named_in_results(manifest)) == ["corpus", "subset", "language", "source", "fingerprint", "saved"]
    # A manifest of before, which does not say the language, and a corpus that has no manifest
    del manifest["language"]
    assert store.named_in_results(manifest)["language"] == "it"
    assert store.named_in_results({}) == {"corpus": None, "subset": None, "language": None, "source": None, "fingerprint": None, "saved": None}


def test_fingerprint_is_the_one_of_the_examples_and_of_their_classes():
    reference = store.fingerprint(small_corpus())
    assert store.fingerprint(small_corpus()) == reference
    assert store.fingerprint(small_corpus(sizes=(4, 2, 3))) != reference
    assert store.fingerprint(small_corpus(labels=("first", "other"))) != reference
    changed = small_corpus()
    changed["test"] = changed["test"].map(lambda example: {"text": example["text"].upper()})
    assert store.fingerprint(changed) != reference
    # The order of the examples is part of it: the runs read them in this order
    assert store.fingerprint(DatasetDict({split: dataset.select(reversed(range(len(dataset)))) for split, dataset in small_corpus().items()})) != reference


def test_corpus_needs_a_training_set_and_a_test_set(tmp_path, caplog):
    """A corpus has a training set and a test set. It may have no validation set: the model that a run keeps is then the one of its last epoch."""
    for missing in ("test", "train"):
        dataset = small_corpus()
        del dataset[missing]
        with pytest.raises(store.CorpusError) as error:
            store.save(dataset, str(tmp_path / "mycorpus" / "default"), "mycorpus")
        assert str(error.value) == f"The corpus mycorpus has no split {missing}: a corpus has the splits train and test, and a split validation when it has a validation set"
        assert not (tmp_path / "mycorpus").exists()
    dataset = small_corpus()
    del dataset["validation"], dataset["test"]
    with pytest.raises(store.CorpusError, match="^The corpus mycorpus has no split test: "):
        store.save(dataset, str(tmp_path / "mycorpus" / "default"), "mycorpus")

    # Without a validation set: the corpus is saved with its two splits, which its manifest says
    dataset = small_corpus()
    del dataset["validation"]
    manifest = store.save(dataset, str(tmp_path / "mycorpus" / "default"), "mycorpus")
    assert manifest["splits"] == {"train": 4, "test": 2} and store.is_saved(str(tmp_path / "mycorpus" / "default"))
    saved = store.load_saved(str(tmp_path / "mycorpus" / "default"))
    assert list(saved) == ["train", "test"] and manifest["fingerprint"] == store.fingerprint(saved) != store.fingerprint(small_corpus())
    assert sources.REQUIRED == ("train", "test") and sources.SPLITS == ("train", "validation", "test")
    assert not caplog.records

    # A validation set that has another name is not read as one: the corpus is saved, and what saves it says which sets are not read
    for others, said in ((("dev",), "Its split dev is not read"), (("dev", "unlabelled"), "Its splits dev, unlabelled are not read")):
        dataset = small_corpus()
        del dataset["validation"]
        for other in others:
            dataset[other] = small_corpus()["validation"]
        caplog.clear()
        manifest = store.save(dataset, str(tmp_path / "named" / "default"), "named")
        assert list(manifest["splits"]) == ["train", "test", *others]
        assert [record.getMessage() for record in caplog.records] == [
            f"The corpus named has no split validation: a run keeps the model of its last epoch. {said}: the validation set of a corpus is its split `validation`."]
        assert caplog.records[0].levelname == "WARNING"
    # A corpus that has its validation set says nothing of the other sets that it has
    dataset = small_corpus()
    dataset["unlabelled"] = small_corpus()["train"]
    caplog.clear()
    store.save(dataset, str(tmp_path / "more" / "default"), "more")
    assert not caplog.records


def test_corpus_is_saved_when_it_has_its_manifest(tmp_path):
    path = tmp_path / "mycorpus" / "default"
    assert not store.is_saved(str(path)) and store.manifest_of(str(path)) is None and store.verify(str(path)) == ["it is not saved"]
    (path / "dataset").mkdir(parents=True)
    assert not store.is_saved(str(path))
    store.save(small_corpus(), str(path), "mycorpus")
    assert store.is_saved(str(path))
    (path / "corpus.json").unlink()
    assert not store.is_saved(str(path))


def test_saved_corpus_is_replaced_unless_it_is_asked_not_to(tmp_path):
    path = tmp_path / "mycorpus" / "default"
    store.save(small_corpus(), str(path), "mycorpus")
    assert store.save(small_corpus(sizes=(5, 2, 2)), str(path), "mycorpus")["splits"]["train"] == 5
    # Another run saved it in the meantime: its corpus is the one that is read
    assert store.save(small_corpus(sizes=(6, 2, 2)), str(path), "mycorpus", replace=False)["splits"]["train"] == 5
    assert len(store.load_saved(str(path))["train"]) == 5 and store.verify(str(path)) == []
    assert [entry.name for entry in path.parent.iterdir()] == ["default"]


def test_nothing_is_left_of_a_corpus_that_could_not_be_saved(tmp_path, monkeypatch):
    path = tmp_path / "mycorpus" / "default"
    dataset = small_corpus()

    def fails(directory):
        os.makedirs(directory)
        raise OSError("No space left on device")

    monkeypatch.setattr(dataset, "save_to_disk", fails)
    with pytest.raises(OSError):
        store.save(dataset, str(path), "mycorpus")
    assert list(path.parent.iterdir()) == []
    # The corpus that was saved before stays
    store.save(small_corpus(), str(path), "mycorpus")
    with pytest.raises(OSError):
        store.save(dataset, str(path), "mycorpus")
    assert [entry.name for entry in path.parent.iterdir()] == ["default"] and store.verify(str(path)) == []


def test_corpus_saved_by_several_runs_at_once_is_whole(tmp_path):
    """The jobs of a job array start together: each of them saves the corpus that is not saved yet."""
    path = tmp_path / "mycorpus" / "default"
    start = threading.Barrier(4)
    errors = []

    def save():
        start.wait()
        try:
            store.save(small_corpus(), str(path), "mycorpus", replace=False)
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=save) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert [entry.name for entry in path.parent.iterdir()] == ["default"]
    assert store.verify(str(path)) == [] and readable(store.load_saved(str(path))) == readable(small_corpus())


def test_saved_corpus_is_read_by_whoever_reads_its_directory(tmp_path):
    """A corpus is written in a directory of its own first: it must not keep rights that are only the ones of its owner."""
    reference = tmp_path / "reference"
    reference.mkdir()
    path = tmp_path / "mycorpus" / "default"
    store.save(small_corpus(), str(path), "mycorpus")
    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)


def test_changed_corpus_is_not_as_its_manifest_says(tmp_path):
    path = tmp_path / "mycorpus" / "default"
    store.save(small_corpus(), str(path), "mycorpus")
    shutil.rmtree(path / "dataset")
    small_corpus(labels=("first", "other"), sizes=(4, 2, 3)).save_to_disk(str(path / "dataset"))
    problems = store.verify(str(path))
    assert [problem.split(":")[0] for problem in problems] == ["splits", "classes", "fingerprint"]
    assert problems[0] == "splits: {'train': 4, 'validation': 2, 'test': 3} instead of {'train': 4, 'validation': 2, 'test': 2}"
    assert problems[1] == "classes: {'label': ['first', 'other']} instead of {'label': ['first', 'second']}"


def test_saved_corpora_are_listed(repository):
    assert store.saved_corpora() == []
    store.save(small_corpus(), store.directory("mycorpus"), "mycorpus")
    store.save(small_corpus(), store.directory("DrBenchmark/CAS", "pos"), "CAS", "pos")
    # What is not a saved corpus: a directory that is being written, and one without a manifest
    shutil.copytree(store.directory("mycorpus"), repository / "corpora" / "mycorpus" / ".saving-default.0123")
    (repository / "corpora" / "cas" / "cls" / "dataset").mkdir(parents=True)
    (repository / "corpora" / ".gitignore").write_text("*")

    assert [(corpus, subset, manifest["corpus"]) for corpus, subset, manifest in store.saved_corpora()] == [("cas", "pos", "CAS"), ("mycorpus", "default", "mycorpus")]


def test_corpus_adopts_a_dataset_that_is_already_saved(tmp_path):
    """The datasets that the earlier versions saved are moved, not written again."""
    saved = tmp_path / "local_hf_pos"
    small_corpus().save_to_disk(str(saved))
    before = sorted(str(path.relative_to(saved)) for path in saved.rglob("*"))
    path = tmp_path / "corpora" / "mycorpus" / "pos"
    manifest = store.adopt(str(saved), str(path), "mycorpus", "pos", {"type": "unknown"}, "2025-01-31")

    assert not saved.exists() and sorted(str(found.relative_to(path / "dataset")) for found in (path / "dataset").rglob("*")) == before
    assert (manifest["saved"], manifest["source"], manifest["subset"]) == ("2025-01-31", {"type": "unknown"}, "pos")
    assert store.verify(str(path)) == [] and manifest["fingerprint"] == store.fingerprint(small_corpus())

    # A dataset that has no test set is left where it is
    incomplete = small_corpus()
    del incomplete["test"]
    incomplete.save_to_disk(str(saved))
    with pytest.raises(store.CorpusError, match="has no split test"):
        store.adopt(str(saved), str(tmp_path / "corpora" / "other" / "default"), "other")
    assert saved.is_dir() and not (tmp_path / "corpora" / "other").exists()


# ---------------------------------------------------------------------------------------------
# A corpus is read where it is saved, and saved first when it is not
# ---------------------------------------------------------------------------------------------

def test_saved_corpus_is_read_without_its_source(repository, hub):
    store.save(small_corpus(), store.directory("DrBenchmark/CAS", "pos"), "CAS", "pos")
    for offline in (True, False):
        assert readable(store.load("DrBenchmark/CAS", "pos", offline=offline)) == readable(small_corpus())
    assert hub == []


def test_corpus_of_the_hub_is_saved_the_first_time_it_is_read(repository, hub):
    """With the network, a run does not need the command that saves the corpora: it reads the corpus as it will be read without the network."""
    dataset = store.load("DrBenchmark/CAS", "pos")
    assert readable(dataset) == readable(synthetic.dataset_of("cas", "pos"))
    manifest = read_json(repository / "corpora" / "cas" / "pos" / "corpus.json")
    assert (manifest["corpus"], manifest["subset"], manifest["licence"]) == ("CAS", "pos", "cc-by-4.0")
    assert manifest["source"] == {"type": "hub", "repository": "DrBenchmark/CAS", "revision": REVISION}

    # Then it is read where it is saved
    assert readable(store.load("DrBenchmark/CAS", "pos")) == readable(dataset)
    assert hub == [("DrBenchmark/CAS", "pos")]
    # In another directory of corpora, it is another copy
    store.load("DrBenchmark/CAS", "pos", str(repository / "other"))
    assert (repository / "other" / "cas" / "pos" / "corpus.json").is_file() and len(hub) == 2


def test_corpus_is_not_downloaded_without_the_network(repository, hub):
    with pytest.raises(store.CorpusError) as error:
        store.load("DrBenchmark/CAS", "pos", offline=True)
    assert str(error.value) == (
        f"The corpus DrBenchmark/CAS (subset pos) is not in {repository}/corpora/cas/pos, where it is read.\n"
        "Save it with `python -m drbenchmark.corpus.cli download CAS`, on a machine that has access to the HuggingFace Hub.")
    assert hub == [] and not (repository / "corpora").exists()


def test_subset_of_another_language_is_saved_as_any_corpus(repository, hub):
    """A task in another language reads its subset where it is saved: the first run saves it with the network, and without it the message has the command that does."""
    with pytest.raises(store.CorpusError) as error:
        store.load("DrBenchmark/E3C", "English_clinical", offline=True)
    assert str(error.value) == (
        f"The corpus DrBenchmark/E3C (subset English_clinical) is not in {repository}/corpora/e3c/English_clinical, where it is read.\n"
        "Save it with `python -m drbenchmark.corpus.cli download E3C --languages en`, on a machine that has access to the HuggingFace Hub.")
    assert hub == [] and not (repository / "corpora").exists()

    dataset = store.load("DrBenchmark/E3C", "English_clinical")
    assert hub == [("DrBenchmark/E3C", "English_clinical")] and readable(dataset) == readable(synthetic.dataset_of("e3c", "English_clinical"))
    assert readable(dataset) != readable(synthetic.dataset_of("e3c", "French_clinical"))
    assert read_json(repository / "corpora" / "e3c" / "English_clinical" / "corpus.json")["language"] == "en"
    assert readable(store.load("DrBenchmark/E3C", "English_clinical", offline=True)) == readable(dataset) and len(hub) == 1
    # The command of a dataset that is not a corpus of the catalogue names its subset, and no language
    assert store.how_to_save("Someone/Data", "x") == "Save it with `python -m drbenchmark.corpus.cli download Someone/Data --subset x`, on a machine that has access to the HuggingFace Hub."


@pytest.mark.parametrize("dataset, expected", [
    ("DrBenchmark/DEFT2019", "`python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory>`"),
    ("mycorpus", "`python -m drbenchmark.corpus.cli import --name mycorpus ...`"),
])
def test_corpus_without_a_source_has_to_be_saved(dataset, expected, repository, hub):
    """With or without the network: nothing gives it but the files that someone has."""
    for offline in (True, False):
        with pytest.raises(store.CorpusError) as error:
            store.load(dataset, offline=offline)
        assert expected in str(error.value)
    assert hub == []


def test_source_that_fails_is_said(repository, monkeypatch):
    def fails(self, subset):
        raise ConnectionError("Couldn't reach the Hub")

    monkeypatch.setattr(sources.Hub, "fetch", fails)
    with pytest.raises(store.CorpusError) as error:
        store.load("DrBenchmark/CAS", "pos")
    assert str(error.value) == "The corpus CAS (subset pos) cannot be read from its source: Couldn't reach the Hub"
    assert not (repository / "corpora" / "cas").exists()


def test_only_subset_of_a_corpus_is_read_without_its_name(repository, hub):
    """The tools name MORFITT and CLISTER without their subset, as the HuggingFace Hub lets them."""
    assert registry.subset_of("DrBenchmark/CLISTER") == registry.subset_of("clister", "source") == "source"
    # A corpus that has several subsets, one that has none, and a dataset that is not of the benchmark
    assert [registry.subset_of(dataset) for dataset in ("DrBenchmark/CAS", "DrBenchmark/DiaMED", "Someone/CLISTER", "mycorpus")] == [None] * 4

    dataset = store.load("DrBenchmark/CLISTER")
    assert hub == [("DrBenchmark/CLISTER", "source")] and (repository / "corpora" / "clister" / "source" / "corpus.json").is_file()
    assert readable(store.load("DrBenchmark/CLISTER", "source", offline=True)) == readable(dataset)
    with pytest.raises(store.CorpusError, match=r"The corpus DrBenchmark/MORFITT \(subset source\) is not in .*/corpora/morfitt/source, where it is read"):
        store.load("DrBenchmark/MORFITT", offline=True)


def test_tool_stops_with_what_to_do(repository, hub):
    with pytest.raises(SystemExit) as stopped:
        store.load_for_tool("DrBenchmark/CAS", "pos", offline=True)
    assert stopped.value.code.startswith("The corpus DrBenchmark/CAS (subset pos) is not in ")
    assert stopped.value.code.endswith("Or do not give --offline: the corpus is then downloaded.")
    assert readable(store.load_for_tool("DrBenchmark/CAS", "pos")) == readable(synthetic.dataset_of("cas", "pos"))


# ---------------------------------------------------------------------------------------------
# Where a corpus comes from
# ---------------------------------------------------------------------------------------------

def test_dataset_of_the_hub_is_asked_for_with_its_revision(monkeypatch):
    import datasets
    from packaging.version import parse

    asked = []
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: asked.append((args, kwargs)) or "the dataset")
    assert sources.Hub("DrBenchmark/CAS").fetch("pos") == "the dataset"
    assert sources.Hub("DrBenchmark/CAS", revision="abc").fetch(None) == "the dataset"

    (first, options), (second, with_revision) = asked
    assert (first, second) == (("DrBenchmark/CAS", "pos"), ("DrBenchmark/CAS", None))
    assert "revision" not in options and with_revision["revision"] == "abc"
    # The versions of `datasets` that read loading scripts ask for it; the next ones refuse the option
    assert options.get("trust_remote_code", False) is (parse(datasets.__version__) < parse("4"))


def test_revision_and_licence_of_a_dataset_of_the_hub(monkeypatch):
    import huggingface_hub

    class Api:
        def dataset_info(self, repository, revision=None):
            assert repository == "DrBenchmark/CAS"
            if revision == "unknown":
                raise OSError("offline")
            return type("Info", (), {"sha": REVISION, "card_data": {"license": "cc-by-4.0"}})()

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert sources.Hub("DrBenchmark/CAS").describe() == ({"type": "hub", "repository": "DrBenchmark/CAS", "revision": REVISION}, "cc-by-4.0")
    # What the Hub does not say is not known: the corpus is saved all the same
    assert sources.Hub("DrBenchmark/CAS", "unknown").describe() == ({"type": "hub", "repository": "DrBenchmark/CAS", "revision": "unknown"}, None)


def corpus_files(directory, file_format="csv"):
    """One file per split, in a directory: {split: path}."""
    files = {}
    for split, dataset in small_corpus().items():
        files[split] = str(directory / f"{split}.{file_format}")
        directory.mkdir(parents=True, exist_ok=True)
        formats.write_table(files[split], cli.readable(dataset), ["id", "text", "label"], ",")
    return files


def test_files_of_the_disk_are_a_source(tmp_path):
    files = corpus_files(tmp_path / "files")
    source = sources.Files(files, "csv")
    examples = source.examples()
    assert {split: len(examples[split]) for split in SPLITS} == {"train": 4, "validation": 2, "test": 2}
    assert examples["train"][0] == {"id": "0", "text": "texte 0", "label": "first"}
    described, licence = source.describe()
    assert licence is None and described == {"type": "files", "format": "csv", "files": {
        split: {"name": f"{split}.csv", "sha256": hashlib.sha256(open(files[split], "rb").read()).hexdigest()} for split in SPLITS}}

    os.remove(files["test"])
    with pytest.raises(sources.SourceError, match="test.csv does not exist"):
        source.examples()
    with pytest.raises(sources.SourceError) as error:
        sources.Files({"train": files["train"]}, "csv").examples()
    assert str(error.value) == "A corpus has a training set and a test set, and a validation set when there is one: no file for test"
    with pytest.raises(sources.SourceError, match="no file for train, test$"):
        sources.Files({"validation": files["validation"]}, "csv").examples()

    # A corpus that has no validation set has no file for it: its two splits are read, and described
    files = corpus_files(tmp_path / "two")
    for given in ({"train": files["train"], "test": files["test"]}, {"train": files["train"], "validation": None, "test": files["test"]}):
        source = sources.Files(given, "csv")
        examples = source.examples()
        assert {split: len(examples[split]) for split in examples} == {"train": 4, "test": 2} and source.splits() == ["train", "test"]
        assert list(source.describe()[0]["files"]) == ["train", "test"]
    # A file that is named has to be there
    os.remove(files["validation"])
    with pytest.raises(sources.SourceError, match="validation.csv does not exist"):
        sources.Files(files, "csv").examples()


@pytest.mark.parametrize("kind", ["zip", "gztar"])
def test_archive_of_the_web_is_a_source(kind, tmp_path):
    corpus_files(tmp_path / "packed" / "data")
    archive = shutil.make_archive(str(tmp_path / "corpus"), kind, tmp_path / "packed")
    digest = hashlib.sha256(open(archive, "rb").read()).hexdigest()
    files = {split: f"data/{split}.csv" for split in SPLITS}
    url = "file://" + archive

    source = sources.Url(files, "csv", url, digest)
    assert source.examples()["test"] == [{"id": "6", "text": "texte 6", "label": "first"}, {"id": "7", "text": "texte 7", "label": "second"}]
    described, _ = source.describe()
    assert (described["type"], described["url"], described["sha256"], described["format"]) == ("url", url, digest, "csv")
    assert described["files"]["train"] == {"name": "train.csv", "sha256": hashlib.sha256(open(tmp_path / "packed" / "data" / "train.csv", "rb").read()).hexdigest()}
    # Without a digest, the one of what was downloaded is written
    unchecked = sources.Url(files, "csv", url)
    unchecked.examples()
    assert unchecked.describe()[0]["sha256"] == digest

    with pytest.raises(sources.SourceError) as error:
        sources.Url(files, "csv", url, "0" * 64).examples()
    assert str(error.value) == f"{url} does not have the SHA-256 that is expected: {digest} instead of {'0' * 64}"
    with pytest.raises(sources.SourceError, match="does not exist"):
        sources.Url({**files, "test": "data/missing.csv"}, "csv", url).examples()


def test_one_address_for_each_split_is_a_source(tmp_path):
    files = corpus_files(tmp_path / "files")
    source = sources.Url({split: "file://" + path for split, path in files.items()}, "csv")
    assert len(source.examples()["train"]) == 4
    assert source.describe()[0]["files"]["validation"]["name"] == "validation.csv"
    # A corpus that has no validation set has no address for it
    for given in ({split: "file://" + files[split] for split in ("train", "test")}, {"train": "file://" + files["train"], "validation": None, "test": "file://" + files["test"]}):
        source = sources.Url(given, "csv")
        assert sorted(source.examples()) == ["test", "train"] and list(source.describe()[0]["files"]) == ["train", "test"]


def test_what_cannot_be_downloaded_or_unpacked_is_said(tmp_path):
    files = {split: f"{split}.csv" for split in SPLITS}
    missing = "file://" + str(tmp_path / "missing.zip")
    with pytest.raises(sources.SourceError, match="missing.zip cannot be downloaded: "):
        sources.Url(files, "csv", missing).examples()
    not_an_archive = write(tmp_path / "corpus.txt", "some text")
    with pytest.raises(sources.SourceError, match="corpus.txt is not an archive that can be unpacked: "):
        sources.Url(files, "csv", "file://" + str(not_an_archive)).examples()


def test_archive_does_not_write_out_of_its_directory(tmp_path):
    """An archive of the web is not trusted: a file that would be written above the directory it is unpacked in is refused."""
    inside = write(tmp_path / "train.csv", "id,text,label\n0,a,x\n")
    archive = tmp_path / "corpus.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(inside, arcname="../../escaped.csv")
    with pytest.raises(sources.SourceError, match="is not an archive that can be unpacked: "):
        sources.Url({split: "train.csv" for split in SPLITS}, "csv", "file://" + str(archive)).examples()
    assert not list(tmp_path.parent.glob("escaped.csv")) and not list(tmp_path.glob("escaped.csv"))

    # A zip archive: the file is written in the directory, whatever its name says
    with zipfile.ZipFile(tmp_path / "corpus.zip", "w") as packed:
        packed.write(inside, "../../escaped.csv")
    with pytest.raises(sources.SourceError, match="train.csv does not exist"):
        sources.Url({split: "train.csv" for split in SPLITS}, "csv", "file://" + str(tmp_path / "corpus.zip")).examples()
    assert not list(tmp_path.parent.glob("escaped.csv")) and not list(tmp_path.glob("escaped.csv"))


def distribution_archive(directory):
    """A small corpus as its authors would distribute it on the web, in an archive: its address and its SHA-256.

    It is laid out as the distribution of DEFT-2019, which a converter of the package reads.
    """
    brat_corpus(directory / "packed")
    archive = shutil.make_archive(str(directory / "distribution"), "zip", directory / "packed")
    return "file://" + archive, hashlib.sha256(open(archive, "rb").read()).hexdigest()


def test_files_of_the_web_are_made_a_corpus_by_a_converter(tmp_path):
    """A corpus that is read where its authors distribute it: its files are downloaded, checked, unpacked and read by a converter of the package."""
    url, digest = distribution_archive(tmp_path)
    source = sources.Web({None: {"distribution.zip": (url, digest)}}, "deft2019", "cc-by-4.0")
    dataset = source.fetch(None)
    assert {split: len(dataset[split]) for split in dataset} == {"train": 17, "validation": 8, "test": 7}
    assert dataset["train"][0]["tokens"][:3] == ["Une", "femme", "de"]
    assert source.describe() == ({"type": "web", "converter": "deft2019", "files": {"distribution.zip": {"url": url, "sha256": digest}}}, "cc-by-4.0")

    # A file that is not the one which was read when the corpus was added is refused: the corpus is always made of the same files
    with pytest.raises(sources.SourceError) as error:
        sources.Web({None: {"distribution.zip": (url, "0" * 64)}}, "deft2019").fetch(None)
    assert str(error.value) == f"{url} does not have the SHA-256 that is expected: {digest} instead of {'0' * 64}"
    with pytest.raises(sources.SourceError, match="missing.zip cannot be downloaded: "):
        sources.Web({None: {"distribution.zip": ("file://" + str(tmp_path / "missing.zip"), digest)}}, "deft2019").fetch(None)
    not_an_archive = write(tmp_path / "text.zip", "some text")
    with pytest.raises(sources.SourceError, match="text.zip is not an archive that can be unpacked: "):
        sources.Web({None: {"text.zip": ("file://" + str(not_an_archive), hashlib.sha256(b"some text").hexdigest())}}, "deft2019").fetch(None)


def test_files_of_a_subset_are_downloaded_under_their_names(tmp_path):
    """Each subset has its files: the ones of the subset that is asked for are downloaded, in the directories that their names say."""
    first, second = write(tmp_path / "source" / "a.json", "first"), write(tmp_path / "source" / "b.json", "second")
    files = {"one": {"data/fr/train.json": ("file://" + str(first), hashlib.sha256(b"first").hexdigest())},
             "two": {"test.json": ("file://" + str(second), hashlib.sha256(b"second").hexdigest())}}
    source = sources.Web(files, "deft2019")
    source.download("one", str(tmp_path / "downloaded"))
    assert [str(path.relative_to(tmp_path / "downloaded")) for path in sorted((tmp_path / "downloaded").rglob("*")) if path.is_file()] == ["data/fr/train.json"]
    assert (tmp_path / "downloaded" / "data" / "fr" / "train.json").read_text() == "first"
    assert [sources.is_archive(name) for name in ("FRASIMED.zip", "corpus.tar.gz", "corpus.TGZ", "train.json", "train.parquet", "zip")] == [True, True, True, False, False, False]
    # What is said of a source that was not read: nothing of a subset
    assert source.describe() == ({"type": "web", "converter": "deft2019", "files": {}}, None)


def test_files_that_several_subsets_are_made_of_are_downloaded_once(tmp_path, monkeypatch):
    """The subsets of a corpus may be made of one archive: while several subsets are saved, it is downloaded for the first one that is asked for, and kept for the next one that is made of it."""
    url, digest = distribution_archive(tmp_path / "web")
    other = shutil.copy(url[len("file://"):], tmp_path / "web" / "other.zip")
    converted, downloaded, read = [], [], sources.download

    def converts(directory, subset):
        converted.append((subset, directory, sorted(os.listdir(directory))))
        if subset == "broken":
            raise ValueError("These files are not a corpus")
        return registry.CORPORA["deft2019"].convert(directory, None)

    monkeypatch.setattr(sources, "download", lambda address, target, token=False: downloaded.append(address) or read(address, target, token))
    # The directories that are made for the downloads are named here until the end: none is removed because nothing names it any more
    made, make = [], sources.tempfile.TemporaryDirectory
    monkeypatch.setattr(sources.tempfile, "TemporaryDirectory", lambda *arguments, **options: made.append(make(*arguments, **options)) or made[-1])
    shared = {"distribution.zip": (url, digest)}
    source = sources.Web({"first": shared, "second": dict(shared), "alone": {"other.zip": ("file://" + str(other), digest)}, "broken": {"other.zip": ("file://" + str(other), digest)},
                          "last": {"last.zip": (url, digest)}}, "mine")
    source.converts = converts

    # What reads one subset keeps nothing: the directory of the files is removed once the corpus is made, as the one of a corpus that has no subset
    assert len(source.fetch("first")["train"]) == 17 and downloaded == [url] and source.kept is None and not os.path.isdir(converted[-1][1])
    assert converted[-1][2] == sorted(["DEFT-cas-cliniques", "distribution-corpus.txt", "distribution.zip"])
    with sources.several_subsets(source) as several:
        assert several is source and source.keeps
        files_are_kept_from_one_subset_to_the_next(source, shared, url, other, converted, downloaded)
    # Nothing is kept afterwards, and what was is removed whatever happened meanwhile
    assert not source.keeps and source.kept is None
    with pytest.raises(ValueError, match="These files are not a corpus"):
        with sources.several_subsets(source):
            source.fetch("broken")
    assert not source.keeps and source.kept is None and not os.path.isdir(converted[-1][1])
    # A source that downloads no file has nothing to keep
    hub = sources.Hub("Someone/Data")
    with sources.several_subsets(hub) as several:
        assert several is hub and not hasattr(hub, "keeps")
    # What is downloaded and is not what is expected is not kept
    wrong = sources.Web({"first": {"distribution.zip": (url, "0" * 64)}, "second": {"distribution.zip": (url, "0" * 64)}}, "deft2019")
    before = len(made)
    with sources.several_subsets(wrong):
        with pytest.raises(sources.SourceError, match="does not have the SHA-256 that is expected"):
            wrong.fetch("first")
        # Its directory is removed at once, and not when the error is forgotten
        assert wrong.kept is None and wrong.fetched is None and len(made) == before + 1 and not os.path.isdir(made[-1].name)
    assert len(made) > 5 and not any(os.path.isdir(directory.name) for directory in made)


def files_are_kept_from_one_subset_to_the_next(source, shared, url, other, converted, downloaded):
    """What a source of the web does while several subsets are saved: `downloaded` has one address so far, the one of the files of the first subset."""
    assert len(source.fetch("first")["train"]) == 17 and downloaded == [url, url]
    # The directory of the files is kept: another subset is made of them
    kept = converted[-1][1]
    assert os.path.isdir(kept) and source.kept[0] == shared and source.fetched == "first" and converted[-1][2] == sorted(["DEFT-cas-cliniques", "distribution-corpus.txt", "distribution.zip"])
    assert len(source.fetch("second")["test"]) == 7 and downloaded == [url, url] and converted[-1][:2] == ("second", kept) and source.fetched == "second"
    # Other files: the ones that were kept are removed, and these ones are kept for the other subset that is made of them
    source.fetch("alone")
    assert downloaded == [url, url, "file://" + str(other)] and not os.path.isdir(kept) and os.path.isdir(converted[-1][1]) and converted[-1][2] == sorted(["DEFT-cas-cliniques", "distribution-corpus.txt", "other.zip"])
    # A corpus that cannot be made of its files leaves them for the other subset, and what removes them is asked for by what downloads a corpus
    with pytest.raises(ValueError, match="These files are not a corpus"):
        source.fetch("broken")
    assert downloaded == [url, url, "file://" + str(other)] and os.path.isdir(converted[-1][1]) and converted[-1][1] == converted[-2][1]
    source.forget()
    assert not os.path.isdir(converted[-1][1]) and source.kept is None
    source.forget()
    # The files that no other subset is made of are removed as soon as the corpus is made
    assert len(source.fetch("last")["train"]) == 17 and source.kept is None and not os.path.isdir(converted[-1][1]) and converted[-1][2] == sorted(["DEFT-cas-cliniques", "distribution-corpus.txt", "last.zip"])


def test_only_some_files_of_an_archive_are_unpacked(tmp_path):
    """An archive may have much more than a corpus is made of: its source says which of its files are unpacked."""
    members = {"corpus/train/a.txt": "a", "corpus/train/a.ann": "", "corpus/background/b.txt": "b", "README.md": "read me", "../outside.txt": "outside"}
    packed = tmp_path / "packed.zip"
    with zipfile.ZipFile(packed, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)

    def unpacked(directory):
        return sorted(str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file())

    def annotated(name):
        return "/train/" in name or name.endswith("outside.txt")

    # A file of a zip archive whose name would lead out of the directory is not written, whether every file is unpacked or some of them
    sources.unpack(str(packed), str(tmp_path / "everything"), "the address")
    assert unpacked(tmp_path / "everything") == ["README.md", "corpus/background/b.txt", "corpus/train/a.ann", "corpus/train/a.txt"]
    sources.unpack(str(packed), str(tmp_path / "some"), "the address", annotated)
    assert unpacked(tmp_path / "some") == ["corpus/train/a.ann", "corpus/train/a.txt"] and not list(tmp_path.rglob("outside.txt"))
    sources.unpack(str(packed), str(tmp_path / "none"), "the address", lambda name: False)
    assert not (tmp_path / "none").exists() or unpacked(tmp_path / "none") == []
    # A name that has two full stops and does not go up a directory is the one of a file as another one
    with zipfile.ZipFile(tmp_path / "dots.zip", "w") as archive:
        for name in ("corpus/a..txt", "corpus/../b.txt", "/c.txt"):
            archive.writestr(name, "text")
    sources.unpack(str(tmp_path / "dots.zip"), str(tmp_path / "dots"), "the address", lambda name: True)
    assert unpacked(tmp_path / "dots") == ["corpus/a..txt"] and not (tmp_path / "b.txt").exists()

    # A tar archive: the files that are chosen, and one that would be written out of the directory is refused when it is one of them
    for name, content in members.items():
        write(tmp_path / "files" / name.replace("../", ""), content)
    with tarfile.open(tmp_path / "packed.tar.gz", "w:gz") as archive:
        for name in members:
            archive.add(tmp_path / "files" / name.replace("../", ""), arcname=name)
    sources.unpack(str(tmp_path / "packed.tar.gz"), str(tmp_path / "of_tar"), "the address", lambda name: "/train/" in name)
    assert unpacked(tmp_path / "of_tar") == ["corpus/train/a.ann", "corpus/train/a.txt"]
    with pytest.raises(sources.SourceError, match="^the address is not an archive that can be unpacked: "):
        sources.unpack(str(tmp_path / "packed.tar.gz"), str(tmp_path / "refused"), "the address", annotated)
    assert not (tmp_path / "outside.txt").exists() and not (tmp_path / "refused" / "outside.txt").exists()
    with pytest.raises(sources.SourceError, match="^the address is not an archive that can be unpacked: "):
        sources.unpack(str(write(tmp_path / "text.zip", "some text")), str(tmp_path / "refused"), "the address", annotated)
    # A tar archive that is not compressed and ends with a zip archive is read as the tar archive that it is
    with tarfile.open(tmp_path / "outer.tar", "w") as archive:
        archive.add(tmp_path / "files" / "corpus" / "train" / "a.txt", arcname="corpus/train/a.txt")
        archive.add(packed, arcname="corpus/train/inner.zip")
    assert zipfile.is_zipfile(tmp_path / "outer.tar")
    sources.unpack(str(tmp_path / "outer.tar"), str(tmp_path / "of_outer"), "the address", lambda name: "/train/" in name)
    assert unpacked(tmp_path / "of_outer") == ["corpus/train/a.txt", "corpus/train/inner.zip"]

    # The source of a corpus: the files of its archives that it says, and every file of them without it
    digest = hashlib.sha256(packed.read_bytes()).hexdigest()
    files = {"packed.zip": digest}
    source = sources.Web(sources.addressed(files, lambda name: "file://" + str(tmp_path / name)), unpacked=annotated)
    source.download(None, str(tmp_path / "downloaded"))
    assert unpacked(tmp_path / "downloaded") == ["corpus/train/a.ann", "corpus/train/a.txt", "packed.zip"]
    whole = sources.Web(sources.addressed(files, lambda name: "file://" + str(tmp_path / name)))
    whole.download(None, str(tmp_path / "whole"))
    assert unpacked(tmp_path / "whole") == ["README.md", "corpus/background/b.txt", "corpus/train/a.ann", "corpus/train/a.txt", "packed.zip"] and whole.unpacked is None
    # The source of a record of Zenodo says it in the same way, and the source of a corpus keeps it
    of_a_record = sources.Zenodo(123, files, unpacked=annotated)
    assert of_a_record.unpacked is annotated and of_a_record.of(registry.CORPORA["fracco"]).unpacked is annotated and sources.Zenodo(123, files).unpacked is None


@pytest.fixture
def hosts(monkeypatch):
    """Two hosts of the web, on this machine: the HuggingFace Hub, and another one that it redirects to. What each of them was asked, and the token that it was given: [(host, path, token)]."""
    import http.server

    asked = []

    class Host(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append((self.server.name, self.path, self.headers.get("Authorization")))
            if self.path.startswith("/to/"):
                # A redirection: to another address of the host, or to the other host
                elsewhere = self.path[len("/to/"):]
                self.send_response(302)
                self.send_header("Location", elsewhere if elsewhere.startswith("/") else f"http://{self.server.other}/{elsewhere}")
                self.end_headers()
            elif self.path.startswith("/port/"):
                # A redirection to the other host, under the name of this one: another port of the same name
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.other.rpartition(':')[2]}/{self.path[len('/port/'):]}")
                self.end_headers()
            elif self.path.startswith("/refused/"):
                self.send_error(int(self.path.rpartition("/")[2]))
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(f"{self.server.name}{self.path}".encode())

        def log_message(self, *arguments):
            pass

    servers = {name: http.server.ThreadingHTTPServer(("127.0.0.1", 0), Host) for name in ("hub", "storage")}
    # The Hub is this machine by its address, and the other host this machine by its name: two hosts for what follows a redirection
    addresses = {"hub": f"127.0.0.1:{servers['hub'].server_port}", "storage": f"localhost:{servers['storage'].server_port}"}
    for name, server in servers.items():
        server.name, server.other = name, addresses["storage" if name == "hub" else "hub"]
        threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(sources, "HUB_ADDRESS", f"http://{addresses['hub']}")
    monkeypatch.setattr(sources, "hub_token", lambda: "Bearer token-of-the-account")
    for variable in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(variable, raising=False)
    # `same_name` is the other host under the name of the Hub: its port alone tells it from the Hub
    yield types.SimpleNamespace(asked=asked, hub=f"http://{addresses['hub']}", storage=f"http://{addresses['storage']}",
                                same_name=f"http://127.0.0.1:{servers['storage'].server_port}")
    for server in servers.values():
        server.shutdown()
        server.server_close()


def test_token_of_the_account_is_given_to_the_hub_alone(hosts, tmp_path, monkeypatch):
    """A dataset of the Hub that has conditions is given to the account which accepted them: its token goes to the Hub, and to no other address."""
    target = str(tmp_path / "downloaded")
    token = "Bearer token-of-the-account"

    def asked_for(address, **options):
        """What a download gets, and what each host was asked for it."""
        hosts.asked.clear()
        assert sources.download(address, target, **options) == target
        return open(target).read(), list(hosts.asked)

    assert asked_for(f"{hosts.hub}/file.json", token=True) == ("hub/file.json", [("hub", "/file.json", token)])
    # The Hub redirects to the host that stores a large file: the token does not follow
    assert asked_for(f"{hosts.hub}/to/stored.parquet", token=True) == ("storage/stored.parquet", [("hub", "/to/stored.parquet", token), ("storage", "/stored.parquet", None)])
    # It redirects to another of its addresses, which is asked with the token too, and from there to the other host
    assert asked_for(f"{hosts.hub}/to//to/final.zip", token=True) == (
        "storage/final.zip", [("hub", "/to//to/final.zip", token), ("hub", "/to/final.zip", token), ("storage", "/final.zip", None)])

    # Another port of the name of the Hub is not the Hub: asked first, or after a redirection of the Hub
    assert asked_for(f"{hosts.same_name}/file.json", token=True) == ("storage/file.json", [("storage", "/file.json", None)])
    assert asked_for(f"{hosts.hub}/port/file.json", token=True) == ("storage/file.json", [("hub", "/port/file.json", token), ("storage", "/file.json", None)])
    # Neither is an address that has the name of the Hub in its path
    looks_like = f"/{hosts.hub.partition('//')[2]}/file.json"
    assert asked_for(hosts.storage + looks_like, token=True)[1] == [("storage", looks_like, None)]
    # Another host is not given the token, even when it redirects to the Hub: the token is the one of the first address
    assert asked_for(f"{hosts.storage}/to/file.json", token=True)[1] == [("storage", "/to/file.json", None), ("hub", "/file.json", None)]

    # What is not asked for with the token is asked as any address, whatever the machine has: the files of a corpus that has no conditions
    assert asked_for(f"{hosts.hub}/to/stored.parquet")[1] == [("hub", "/to/stored.parquet", None), ("storage", "/stored.parquet", None)]
    assert asked_for(f"{hosts.hub}/file.json", token=False)[1] == [("hub", "/file.json", None)]
    # Without a token on the machine, the Hub is asked as any host
    monkeypatch.setattr(sources, "hub_token", lambda: None)
    assert asked_for(f"{hosts.hub}/to/stored.parquet", token=True)[1] == [("hub", "/to/stored.parquet", None), ("storage", "/stored.parquet", None)]


def test_address_of_the_hub_is_its_scheme_its_host_and_its_port():
    """The token of an account is for `https://huggingface.co`: an address that has this name somewhere, or that is not asked with https, is not the Hub."""
    assert sources.HUB_ADDRESS == "https://huggingface.co"
    for address in ("https://huggingface.co/datasets/Someone/Data/resolve/main/train.json", "https://huggingface.co", "https://HuggingFace.co/x", "https://huggingface.co:443/x",
                    sources.HubFiles("Someone/Data", "0123abc", {"a.json": "0" * 64}).files[None]["a.json"][0]):
        assert sources.of_the_hub(address), address
    for address in ("http://huggingface.co/x", "https://huggingface.co:8443/x", "https://huggingface.co:80/x", "https://huggingface.co.example.org/x", "https://example.org/huggingface.co/x",
                    "https://huggingface.co@example.org/x", "https://example.org/?to=https://huggingface.co/x", "https://xhuggingface.co/x", "https://cdn-lfs.huggingface.co/x",
                    "https://huggingface.co./x", "https://huggingface.co:port/x", "ftp://huggingface.co/x", "file:///huggingface.co/x", "//huggingface.co/x", "huggingface.co/x", ""):
        assert not sources.of_the_hub(address), address
    assert sources.place_of("http://Example.org:8080/a?b#c") == ("http", "example.org", 8080) and sources.place_of("https://example.org/a") == ("https", "example.org", 443)


def test_dataset_that_has_conditions_says_what_to_do(hosts, tmp_path):
    """The Hub refuses a file of a dataset whose conditions were not accepted by the account that asks: the message says what to do."""
    target = str(tmp_path / "downloaded")
    conditions = (". The dataset has conditions: they are accepted on its page of the HuggingFace Hub, with an account, and its files are then given to "
                  "the token of this account, which this machine has to have: the variable HF_TOKEN, or the login of the library `huggingface_hub`")

    def refused(address, **options):
        with pytest.raises(sources.SourceError) as error:
            sources.download(address, target, **options)
        return str(error.value)

    for code, reason in ((401, "Unauthorized"), (403, "Forbidden")):
        assert refused(f"{hosts.hub}/refused/{code}", token=True) == f"{hosts.hub}/refused/{code} cannot be downloaded: HTTP Error {code}: {reason}" + conditions
        # A file that was not asked for with the token is refused as by any host: its corpus says no conditions
        assert refused(f"{hosts.hub}/refused/{code}") == f"{hosts.hub}/refused/{code} cannot be downloaded: HTTP Error {code}: {reason}"
    # A file that the Hub does not have, what another host refuses, and what the host that the Hub redirects to refuses, are said as they are
    for address in (f"{hosts.hub}/refused/404", f"{hosts.storage}/refused/401", f"{hosts.hub}/to/refused/403", f"{hosts.same_name}/refused/403"):
        said = refused(address, token=True)
        assert said.startswith(f"{address} cannot be downloaded: HTTP Error ") and "conditions" not in said, address


def test_token_is_the_one_that_the_library_of_the_hub_sends(monkeypatch):
    """The variable `HF_TOKEN`, or the token of the account that is logged in, unless the library is told to send none: what it would send itself."""
    import huggingface_hub.constants
    import huggingface_hub.utils

    # The function of the library itself, with a token that it is given for the time of this test: the variable goes before what the machine has
    monkeypatch.setenv("HF_TOKEN", "hf_given_to_the_test")
    assert sources.hub_token() == (None if huggingface_hub.constants.HF_HUB_DISABLE_IMPLICIT_TOKEN else "Bearer hf_given_to_the_test")

    def library_sends(value):
        monkeypatch.setattr(huggingface_hub.utils, "build_hf_headers", lambda: {"user-agent": "library", **({} if value is None else {"authorization": value})})

    library_sends("Bearer of-the-library")
    assert sources.hub_token() == "Bearer of-the-library"
    library_sends("Bearer ended-by-a-line\n")
    assert sources.hub_token() == "Bearer ended-by-a-line"
    library_sends(None)
    assert sources.hub_token() is None
    # A token that is not one word is not sent, and is not said by what refuses it
    for value in ("Bearer first\nsecond", "Bearer one two", "Bearer", "Bearer \x00hidden"):
        library_sends(value)
        with pytest.raises(sources.SourceError) as error:
            sources.hub_token()
        assert str(error.value) == "The token of the HuggingFace Hub that this machine has cannot be sent: it is not one word"
    # A library that is set for another address than the Hub has a token for this address: not for the Hub
    library_sends("Bearer of-another-hub")
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", "https://hub.example.org")
    assert sources.hub_token() is None
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", "https://huggingface.co/")
    assert sources.hub_token() == "Bearer of-another-hub"
    # Without the library, nothing is sent: the variable is the one of the library
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert sources.hub_token() is None


def test_files_of_a_corpus_that_has_conditions_are_asked_for_with_the_token(monkeypatch, tmp_path):
    """The class of a corpus says that it has conditions: its files, and no other ones, are asked for with the token of the account."""
    asked = []

    def download(url, target, token=False):
        asked.append((url, token))
        open(target, "w").close()

    monkeypatch.setattr(sources, "download", download)
    monkeypatch.setattr(sources, "sha256_of", lambda path: "0" * 64)

    class Gated(registry.Corpus):
        source = sources.HubFiles("Someone/Gated", "0" * 40, {"train.json": "0" * 64})
        access = base.CONDITIONS

    class Free(Gated):
        access = None

    assert (Gated().source.token, Free().source.token, Gated.source.token, Free().access) == (True, False, False, "open")
    address = "https://huggingface.co/datasets/Someone/Gated/resolve/" + "0" * 40 + "/train.json"
    for corpus in (Gated(), Free()):
        corpus.source.download(None, str(tmp_path))
    assert asked == [(address, True), (address, False)]
    # No corpus of the catalogue has conditions: its files are asked for as before the token was given to any
    assert [corpus.name for corpus in registry.CORPORA.values() if getattr(corpus.source, "token", False)] == []
    assert all(source.token is False for source in (sources.Web({}), sources.Zenodo(1, {}), sources.GitHub("someone/corpus", "0" * 40, {})))


# ---------------------------------------------------------------------------------------------
# The command: download, list, info, verify
# ---------------------------------------------------------------------------------------------

def test_download_saves_every_corpus_that_is_downloaded(corpus_command, repository, hub, web):
    corpus_command("download")
    assert hub == [(f"DrBenchmark/{corpus}", subset) for corpus, subset in ON_THE_HUB] and len(hub) == 24
    # The corpora that are read where their authors distribute them are saved with the ones of the Hub
    assert web == [(corpus.lower(), subset) for corpus, subset in ON_THE_WEB] and ("mediqal", "mcqu") in web and ("medexpqa", None) in web and ("parhaf", None) in web and ("fracco", None) in web and ("frasimed", "distemist") in web and ("frbmedqa", None) in web
    saved = {(corpus, subset): manifest for corpus, subset, manifest in store.saved_corpora()}
    assert set(saved) == {(corpus.lower(), subset or "default") for corpus, subset in ON_THE_HUB + ON_THE_WEB}
    assert saved["quaero", "medline"]["source"] == {"type": "hub", "repository": "DrBenchmark/QUAERO", "revision": REVISION}
    files = {f"mcqm/{split}.json": registry.CORPORA["mediqal"].source.files["mcqm"][f"mcqm/{split}.json"] for split in ("train", "validation", "test")}
    assert saved["mediqal", "mcqm"]["source"] == {"type": "web", "converter": "mediqal", "files": {name: {"url": url, "sha256": digest} for name, (url, digest) in files.items()}}
    assert saved["mediqal", "mcqm"]["licence"] == "cc-by-4.0"
    # DEFT-2019 is not downloaded
    assert not (repository / "corpora" / "deft2019").exists()
    # Neither are the corpora of the other languages, which are not the ones of the benchmark: they are named, or asked for with their language
    assert ELSEWHERE and not any((repository / "corpora" / corpus.key).exists() for corpus in ELSEWHERE)

    # What is saved is not downloaded again, unless it is asked for
    hub.clear()
    web.clear()
    corpus_command("download")
    assert hub == [] and web == []
    corpus_command("download", "quaero", "--force")
    assert hub == [("DrBenchmark/QUAERO", "emea"), ("DrBenchmark/QUAERO", "medline")]


def test_download_saves_the_corpora_that_are_named(corpus_command, repository, hub):
    corpus_command("download", "CAS", "DrBenchmark/DiaMED", "e3c")
    assert hub == [("DrBenchmark/CAS", subset) for subset in ("pos", "cls", "ner_neg", "ner_spec")] + [
        ("DrBenchmark/DiaMED", None), ("DrBenchmark/E3C", "French_clinical"), ("DrBenchmark/E3C", "French_temporal")]
    assert sorted(path.name for path in (repository / "corpora").iterdir()) == ["cas", "diamed", "e3c"]
    assert (repository / "corpora" / "diamed" / "default" / "corpus.json").is_file()


def test_forced_download_says_the_saved_subsets_that_it_leaves(corpus_command, repository, hub, caplog):
    """`--force` downloads again what the command saves: the French subsets without `--languages`. The saved subsets of other languages are said, with what downloads them again."""
    import logging

    corpus_command("download", "E3C", "QUAERO", "--languages", "fr")
    corpus_command("download", "E3C", "--languages", "it")
    hub.clear()
    caplog.set_level(logging.INFO)
    corpus_command("download", "E3C", "QUAERO", "--force")
    assert hub == [("DrBenchmark/E3C", "French_clinical"), ("DrBenchmark/E3C", "French_temporal"), ("DrBenchmark/QUAERO", "emea"), ("DrBenchmark/QUAERO", "medline")]
    assert [message for message in caplog.messages if "left" in message] == [
        f">> E3C ({subset}) is left as it is saved: `--languages it` downloads it again" for subset in ("Italian_clinical", "Italian_temporal")]
    # Without `--force` nothing is downloaded again, and with the languages that are asked for nothing is left
    for arguments in (("download", "E3C"), ("download", "E3C", "--languages", "fr", "it", "--force")):
        caplog.clear()
        hub.clear()
        corpus_command(*arguments)
        assert not [message for message in caplog.messages if "left" in message] and len(hub) == (4 if "--force" in arguments else 0)


def test_download_saves_the_subsets_of_other_languages(corpus_command, repository, hub, web):
    """The benchmark is in French: the subsets that a corpus has in other languages are saved when they are asked for."""
    corpus_command("download", "E3C", "--languages", "en", "it")
    asked = ["English_clinical", "English_temporal", "Italian_clinical", "Italian_temporal"]
    assert hub == [("DrBenchmark/E3C", subset) for subset in asked]
    assert sorted(path.name for path in (repository / "corpora" / "e3c").iterdir()) == asked
    assert [read_json(repository / "corpora" / "e3c" / subset / "corpus.json")["language"] for subset in asked] == ["en", "en", "it", "it"]
    assert readable(store.load("DrBenchmark/E3C", "Italian_clinical", offline=True)) == readable(synthetic.dataset_of("e3c", "Italian_clinical"))

    # French is a language as the other ones: the subsets of the benchmark. A language is given once, in any case
    hub.clear()
    corpus_command("download", "mantragsc", "--languages", "NL", "fr", "nl")
    assert hub == [("DrBenchmark/MANTRAGSC", subset) for subset in ("nl_emea", "nl_medline", "fr_emea", "fr_medline", "fr_patents")]
    assert read_json(repository / "corpora" / "mantragsc" / "nl_medline" / "corpus.json")["language"] == "nl"
    assert read_json(repository / "corpora" / "mantragsc" / "fr_medline" / "corpus.json")["language"] == "fr"

    # Without a corpus: every corpus of the catalogue that has one of the languages, the Spanish corpora among them
    hub.clear()
    corpus_command("download", "--languages", "es")
    assert hub[:4] == [("DrBenchmark/E3C", "Spanish_clinical"), ("DrBenchmark/E3C", "Spanish_temporal"), ("DrBenchmark/MANTRAGSC", "es_emea"), ("DrBenchmark/MANTRAGSC", "es_medline")]
    spanish = [(corpus, subset) for corpus, subset in in_languages(["es"]) if corpus.source is not None]
    assert hub == [(corpus.source.repository, subset) for corpus, subset in spanish if isinstance(corpus.source, sources.Hub)]
    assert web == [(corpus.key, subset) for corpus, subset in spanish if isinstance(corpus.source, sources.Web)] and ("pharmaconer", None) in web
    assert read_json(repository / "corpora" / "pharmaconer" / "default" / "corpus.json")["language"] == "es"
    # A corpus of another language that is named is saved in its own language, as a corpus of the benchmark is in French
    hub.clear()
    web.clear()
    corpus_command("download", "PharmaCoNER", "--force")
    assert web == [("pharmaconer", None)] and hub == []
    web.clear()

    # What is saved is not downloaded again, unless it is asked for; the revision is the one of the subsets that are asked for
    hub.clear()
    corpus_command("download", "E3C", "--languages", "it")
    assert hub == []
    corpus_command("download", "E3C", "--languages", "it", "--force")
    assert hub == [("DrBenchmark/E3C", "Italian_clinical"), ("DrBenchmark/E3C", "Italian_temporal")]
    corpus_command("download", "E3C", "--languages", "eu", "--revision", "v1.0")
    assert read_json(repository / "corpora" / "e3c" / "Basque_temporal" / "corpus.json")["source"]["revision"] == "v1.0"
    # The French subsets were not asked for
    assert not (repository / "corpora" / "e3c" / "French_clinical").exists()

    # A dataset that is not a corpus of the catalogue: the language that it is in
    corpus_command("download", "Someone/Data", "--subset", "x", "--languages", "DE", "de")
    corpus_command("download", "Someone/Other")
    assert read_json(repository / "corpora" / "someone__data" / "x" / "corpus.json")["language"] == "de"
    assert read_json(repository / "corpora" / "someone__other" / "default" / "corpus.json")["language"] is None


def test_corpus_in_another_language_is_saved_as_the_other_ones(corpus_command, repository, hub, monkeypatch):
    """The subsets of a corpus are in its language: they are the ones that are saved without a language, and its other languages are asked for."""
    class Spanish(registry.Corpus):
        source = sources.Hub("Someone/Spanish")
        language = "es"
        others = {"en": ("english",)}

    monkeypatch.setitem(registry.CORPORA, "spanish", Spanish())
    assert (registry.language_of("Spanish"), registry.language_of("DrBenchmark/Spanish", "english"), registry.language_of("Spanish", "french")) == ("es", "en", None)
    on_the_hub = "on a machine that has access to the HuggingFace Hub."
    assert store.how_to_save("DrBenchmark/Spanish", None) == "Save it with `python -m drbenchmark.corpus.cli download Spanish`, " + on_the_hub
    assert store.how_to_save("DrBenchmark/Spanish", "english") == "Save it with `python -m drbenchmark.corpus.cli download Spanish --languages en`, " + on_the_hub
    assert next(line for line in corpus_command("list").splitlines() if line.startswith("Spanish")).split() == ["Spanish", "-", "es", "HuggingFace", "Hub", "no", "-", "-", "-"]

    corpus_command("download", "Spanish")
    path = repository / "corpora" / "spanish"
    assert sorted(directory.name for directory in path.iterdir()) == ["default"] and read_json(path / "default" / "corpus.json")["language"] == "es"
    corpus_command("download", "spanish", "--languages", "en", "es")
    assert sorted(directory.name for directory in path.iterdir()) == ["default", "english"] and read_json(path / "english" / "corpus.json")["language"] == "en"
    assert hub == [("Someone/Spanish", None), ("Someone/Spanish", "english")]
    assert [line.split()[:3] for line in corpus_command("list").splitlines() if line.startswith("Spanish")] == [["Spanish", "-", "es"], ["Spanish", "english", "en"]]
    assert refused(corpus_command, "download", "Spanish", "--languages", "fr").startswith("Spanish has no subset in fr: its subsets are in es, en. ")


def test_download_refuses_the_languages_that_it_cannot_save(corpus_command, repository, hub):
    others = ". The corpora that have other languages than their own: " + ", ".join(f"{corpus.name} ({', '.join(corpus.languages()[1:])})" for corpus in registry.CORPORA.values() if corpus.others)
    assert ": E3C (eu, en, it, es), " in others and "MANTRAGSC (de, en, es, nl)" in others
    assert refused(corpus_command, "download", "QUAERO", "--languages", "en") == "QUAERO has no subset in en: its subsets are in fr" + others
    assert refused(corpus_command, "download", "QUAERO", "--languages", "EN", "en", "fr") == "QUAERO has no subset in en: its subsets are in fr" + others
    # A corpus that is named has each of the languages
    assert refused(corpus_command, "download", "E3C", "MANTRAGSC", "--languages", "en", "it", "eu") == "MANTRAGSC has no subset in it, eu: its subsets are in fr, de, en, es, nl" + others
    assert refused(corpus_command, "download", "--languages", "en", NOWHERE) == f"No corpus of the catalogue has a subset in {NOWHERE}" + others
    # A corpus of another language has no French subset, unless it says so
    assert refused(corpus_command, "download", "PharmaCoNER", "--languages", "fr") == "PharmaCoNER has no subset in fr: its subsets are in es" + others
    assert refused(corpus_command, "download", "E3C", "--languages", "english") == "english is not the code of a language: a language is given by its ISO 639 code, as fr, en or it"
    assert refused(corpus_command, "download", "Someone/Data", "--languages", "de", "en") == "Someone/Data is not a corpus of the catalogue: --languages is then the one language that it is in"
    assert refused(corpus_command, "download", "DEFT2019", "--languages", "fr").startswith("DEFT2019: It is not on the HuggingFace Hub: prepare it from the files of its distribution")
    assert hub == [] and not (repository / "corpora").exists()


def test_download_saves_another_dataset_of_the_hub(corpus_command, repository, hub):
    corpus_command("download", "Someone/Data", "--subset", "fr")
    corpus_command("download", "Someone/Other")
    assert hub == [("Someone/Data", "fr"), ("Someone/Other", None)]
    assert read_json(repository / "corpora" / "someone__data" / "fr" / "corpus.json")["corpus"] == "Someone/Data"
    assert (repository / "corpora" / "someone__other" / "default" / "corpus.json").is_file()


def test_download_saves_a_revision_of_a_corpus(corpus_command, repository, hub):
    """A branch, a tag or a commit of the repository of one corpus: its manifest says which one was saved."""
    corpus_command("download", "DiaMED", "--revision", "v1.0")
    assert read_json(repository / "corpora" / "diamed" / "default" / "corpus.json")["source"] == {
        "type": "hub", "repository": "DrBenchmark/DiaMED", "revision": "v1.0"}
    # The corpus that is saved is the one that the runs read: another revision is asked for with --force
    corpus_command("download", "DiaMED", "--revision", "v2.0")
    assert read_json(repository / "corpora" / "diamed" / "default" / "corpus.json")["source"]["revision"] == "v1.0" and len(hub) == 1
    corpus_command("download", "DiaMED", "--revision", "v2.0", "--force")
    assert read_json(repository / "corpora" / "diamed" / "default" / "corpus.json")["source"]["revision"] == "v2.0"
    assert refused(corpus_command, "download", "--revision", "v1.0") == "--revision is the revision of one corpus: give this corpus"
    assert refused(corpus_command, "download", "CAS", "DiaMED", "--revision", "v1.0") == "--revision is the revision of one corpus: give this corpus"


def test_download_refuses_what_it_cannot_save(corpus_command, hub):
    assert refused(corpus_command, "download", "unknown") == (
        "unknown is not a corpus of the catalogue. Its corpora are: " + ", ".join(corpus.name for corpus in registry.CORPORA.values())
        + ". Another dataset of the HuggingFace Hub is given by the name of its repository: `organisation/dataset`")
    assert refused(corpus_command, "download", "DEFT2019") == (
        "DEFT2019: It is not on the HuggingFace Hub: prepare it from the files of its distribution with "
        "`python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory>` (see the README of its recipe).")
    assert refused(corpus_command, "download", "CAS", "--subset", "pos").startswith("--subset is the subset of one dataset that is not a corpus of the catalogue")
    assert refused(corpus_command, "download", "E3C", "--subset", "English_clinical") == (
        "--subset is the subset of one dataset that is not a corpus of the catalogue: the subsets that its corpora have in their own language are all saved, and the ones of other languages with --languages")
    assert hub == []


def test_list_shows_the_corpora_and_whether_they_are_saved(corpus_command, repository, hub):
    lines = corpus_command("list").splitlines()
    assert lines[0].split() == ["corpus", "subset", "language", "source", "saved", "train", "validation", "test"]
    # The subsets of the corpora in their own language, French for the ones of the benchmark, then the other languages that can be saved
    of_the_benchmark = [line for line in lines[1:-2] if line.split()[0] in {corpus.name for corpus in BENCHMARK}]
    assert len(of_the_benchmark) == len(ON_THE_HUB) + len(ON_THE_WEB) + 1 and len(lines) == 1 + len(of_the_benchmark) + sum(len(corpus.subsets) for corpus in ELSEWHERE) + 2
    assert lines[-2] == "" and lines[-1].startswith("Other languages, which `download <corpus> --languages <language> ...` saves: E3C (eu, en, it, es), ")
    assert "MANTRAGSC (de, en, es, nl)" in lines[-1] and lines[-1].endswith(".")
    assert [line.split()[:3] for line in lines[1:-2] if line.startswith("PharmaCoNER ")] == [["PharmaCoNER", "-", "es"]]
    assert [line.split()[-4] for line in of_the_benchmark] == ["no"] * (25 + len(ON_THE_WEB)) and {line.split()[2] for line in of_the_benchmark} == {"fr"}
    assert next(line for line in lines if line.startswith("MediQAl")).split() == ["MediQAl", "mcqu", "fr", "the", "web", "no", "-", "-", "-"]

    corpus_command("download", "CAS")
    store.save(small_corpus(), store.directory("mycorpus"), "mycorpus", None, {"type": "files"})
    lines = corpus_command("list").splitlines()
    today = __import__("datetime").date.today().isoformat()
    assert next(line for line in lines if line.split()[:2] == ["CAS", "pos"]).split() == ["CAS", "pos", "fr", "HuggingFace", "Hub", today, "12", "6", "6"]
    assert next(line for line in lines if line.startswith("DEFT2019")).split() == ["DEFT2019", "-", "fr", "its", "files", "(prepare)", "no", "-", "-", "-"]
    # A corpus that is not of the benchmark is listed after them: this one does not say its language
    assert lines[-3].split() == ["mycorpus", "-", "-", "files", today, "4", "2", "2"] and len(lines) == 29 + len(ON_THE_WEB) + sum(len(corpus.subsets) for corpus in ELSEWHERE)


def test_list_shows_the_subsets_of_other_languages_that_are_saved(corpus_command, repository, hub):
    """After the French subsets of their corpus, which are listed whether they are saved or not."""
    before = corpus_command("list").splitlines()
    corpus_command("download", "E3C", "--languages", "it")
    store.save(small_corpus(), store.directory("mine", "en"), "mine", "en", {"type": "files"}, language="en")
    lines = corpus_command("list").splitlines()
    today = __import__("datetime").date.today().isoformat()
    first = next(number for number, line in enumerate(lines) if line.startswith("E3C"))
    assert [line.split()[:3] for line in lines[first:first + 5]] == [
        ["E3C", "French_clinical", "fr"], ["E3C", "French_temporal", "fr"], ["E3C", "Italian_clinical", "it"], ["E3C", "Italian_temporal", "it"], ["ESSAI", "pos", "fr"]]
    assert lines[first].split()[3:] == ["HuggingFace", "Hub", "no", "-", "-", "-"] and lines[first + 2].split()[3:] == ["HuggingFace", "Hub", today, "12", "6", "6"]
    assert lines[-3].split() == ["mine", "en", "en", "files", today, "4", "2", "2"] and len(lines) == len(before) + 3 and lines[-2:] == before[-2:]


def test_list_shows_the_subsets_of_the_languages_that_are_asked(corpus_command, repository, hub):
    """With languages, the subsets that the corpora have in them, saved or not: what can be saved in a language."""
    corpus_command("download", "E3C", "--languages", "it")
    store.save(small_corpus(), store.directory("mine", "en"), "mine", "en", {"type": "files"}, language="en")
    store.save(small_corpus(), store.directory("other"), "other", None, {"type": "files"})
    today = __import__("datetime").date.today().isoformat()
    lines = corpus_command("list", "--languages", "IT", "en", "it").splitlines()
    assert lines[0].split() == ["corpus", "subset", "language", "source", "saved", "train", "validation", "test"] and lines[-2] == "" and lines[-1].startswith("Other languages, which")
    # The subsets of a corpus in the order of its languages, then what is saved in these languages and is not of the catalogue
    shown = [line.split()[:3] for line in lines[1:-2]]
    assert [row + [line.split()[5]] for row, line in zip(shown, lines[1:-2]) if row[0] in ("E3C", "MANTRAGSC", "mine")] == [
        ["E3C", "English_clinical", "en", "no"], ["E3C", "English_temporal", "en", "no"], ["E3C", "Italian_clinical", "it", today], ["E3C", "Italian_temporal", "it", today],
        ["MANTRAGSC", "en_emea", "en", "no"], ["MANTRAGSC", "en_patents", "en", "no"], ["mine", "en", "en", "4"]]
    # Every corpus of the catalogue, in its order: the subsets that it has in these languages, in the order of its own languages
    assert shown[:-1] == [[corpus.name, subset or "-", corpus.language_of(subset)] for corpus in registry.CORPORA.values()
                          for subset in corpus.in_languages([language for language in corpus.languages() if language in ("it", "en")])]
    # The French subsets of every corpus, and nothing in a language that no corpus has
    french = corpus_command("list", "--languages", "fr").splitlines()[1:-2]
    assert len(french) == len(ON_THE_HUB) + len(ON_THE_WEB) + 1 + len(in_languages(["fr"], ELSEWHERE)) and {line.split()[2] for line in french} == {"fr"}
    assert corpus_command("list", "--languages", NOWHERE).splitlines()[1:-2] == []
    assert refused(corpus_command, "list", "--languages", "italian") == "italian is not the code of a language: a language is given by its ISO 639 code, as fr, en or it"

    # The corpora that are obtained in a way: what is saved and is not of the catalogue does not say how
    def obtained(access, *languages):
        """The corpora of the catalogue that are obtained in a way, each with the subsets that it has in languages: its own, without one."""
        return [[corpus.name, subset or "-"] for corpus in registry.CORPORA.values() if corpus.access == access
                for subset in (corpus.in_languages([language for language in corpus.languages() if language in languages]) if languages else corpus.subsets)]

    assert [line.split()[:2] for line in corpus_command("list", "--access", "request").splitlines()[1:-2]] == obtained("request") and ["DEFT2019", "-"] in obtained("request")
    assert [line.split()[:2] for line in corpus_command("list", "--access", "conditions").splitlines()[1:-2]] == obtained("conditions")
    everything, downloaded = ([line.split() for line in corpus_command("list", *options).splitlines()[1:-2]] for options in ((), ("--access", "open")))
    assert [line[:2] for line in everything if line not in downloaded] == sorted(obtained("request") + obtained("conditions")) + [["mine", "en"], ["other", "-"]]
    assert [line.split()[:2] for line in corpus_command("list", "--access", "request", "--languages", "fr", "en").splitlines()[1:-2]] == obtained("request", "fr", "en")
    assert ["DEFT2019", "-"] in obtained("request", "fr", "en") and ["DEFT2019", "-"] not in obtained("request", "en")
    assert [line.split()[:2] for line in corpus_command("list", "--access", "request", "--languages", "en").splitlines()[1:-2]] == obtained("request", "en")


def test_list_shows_what_is_saved_of_a_corpus_and_is_not_one_of_its_subsets(corpus_command, repository, hub):
    """A subset that the class of a corpus does not name, saved in its directory: it is listed after the corpora, and is obtained as its corpus."""
    store.save(small_corpus(), store.directory("CAS", "more"), "CAS", "more", {"type": "files"}, language="en")
    store.save(small_corpus(), store.directory("DEFT2019", "more"), "DEFT2019", "more", {"type": "files"})

    def last(*options):
        return [line.split()[:3] for line in corpus_command("list", *options).splitlines()[1:-2]][-2:]

    assert last() == [["CAS", "more", "en"], ["DEFT2019", "more", "-"]]
    assert last("--access", "open")[-1] == ["CAS", "more", "en"] and last("--access", "request")[-1] == ["DEFT2019", "more", "-"] and ["DEFT2019", "-", "fr"] in last("--access", "request", "--languages", "fr")
    assert last("--languages", "en")[-1] == ["CAS", "more", "en"] and ["DEFT2019", "more", "-"] not in last("--languages", "en", "--access", "request")
    # What is saved in another language is not listed with a language that it is not in: the last line is the one of a corpus of the catalogue
    spanish = [[corpus.name, subset or "-"] for corpus, subset in in_languages(["es"])]
    assert [line.split()[:2] for line in corpus_command("list", "--languages", "es").splitlines()[1:-2]] == spanish and ["MANTRAGSC", "es_medline"] in spanish


def test_catalogue_shows_what_the_corpora_are(corpus_command, repository, hub):
    """One line for each corpus of the catalogue, saved or not: its languages, how it is obtained, its licence, where it comes from and what it is."""
    lines = corpus_command("catalogue").splitlines()
    assert lines[0].split("  ")[0] == "corpus" and [name.strip() for name in lines[0].split("  ") if name.strip()] == ["corpus", "languages", "access", "licence", "source", "what it is"]
    assert [line.split()[0] for line in lines[1:]] == [corpus.name for corpus in registry.CORPORA.values()]

    def row(name, found=None):
        return [cell.strip() for cell in next(line for line in (lines if found is None else found) if line.startswith(name + " ")).split("  ") if cell.strip()]

    assert row("FRACCO") == ["FRACCO", "fr", "open", "cc-by-4.0", "Zenodo, record 17284817",
                             "clinical cases of oncology in French, annotated by hand with the entities of the ICD-O classification."]
    assert row("E3C")[:5] == ["E3C", "fr, eu, en, it, es", "open", "-", "HuggingFace Hub, DrBenchmark/E3C"]
    assert row("DEFT2019")[:5] == ["DEFT2019", "fr", "request", "-", "its files (prepare)"]
    assert row("MediQAl")[4] == "HuggingFace Hub, files of ANR-MALADES/MediQAl at the commit 5af3494"
    # Nothing is asked to the Hub, and nothing is saved
    assert hub == [] and not (repository / "corpora").exists()

    # The corpora that have a subset in a language, and the ones that are obtained in a way
    def chosen(*options):
        return [line.split()[0] for line in corpus_command("catalogue", *options).splitlines()[1:]]

    def having(*languages, access=None):
        return [corpus.name for corpus in registry.CORPORA.values() if set(languages) & set(corpus.languages()) and access in (None, corpus.access)]

    assert chosen("--languages", "nl", "EU") == having("nl", "eu") and having("nl", "eu")[:2] == ["E3C", "MANTRAGSC"]
    assert chosen("--access", "request") == [corpus.name for corpus in registry.CORPORA.values() if corpus.access == "request"] and "DEFT2019" in chosen("--access", "request")
    assert chosen("--access", "open", "--languages", "fr") == having("fr", access="open") and len(having("fr", access="open")) >= 18
    assert chosen("--languages", "es") == having("es") and "PharmaCoNER" in having("es") and row("PharmaCoNER")[:5] == ["PharmaCoNER", "es", "open", "cc-by-4.0", "Zenodo, record 4270158"]
    assert corpus_command("catalogue", "--languages", NOWHERE).splitlines()[1:] == []
    assert chosen("--access", "conditions") == [corpus.name for corpus in registry.CORPORA.values() if corpus.access == "conditions"]
    assert refused(corpus_command, "catalogue", "--languages", "dutch") == "dutch is not the code of a language: a language is given by its ISO 639 code, as fr, en or it"


def test_catalogue_describes_a_corpus_whole(corpus_command, repository, hub, web_corpus):
    """A corpus that is named: its page, how it is obtained, its subsets by language, its files with their SHA-256, and what is saved of it."""
    url, digest = web_corpus
    registry.CORPORA["webcorpus"].homepage = "https://example.org/webcorpus"
    printed = corpus_command("catalogue", "webcorpus").splitlines()
    assert printed[0].startswith("WebCorpus: ") and [line.split(None, 1)[0] for line in printed[1:]] == ["module", "page", "access", "licence", "source", "subsets", "files", "saved"]
    described = {line.split(None, 1)[0]: line.split(None, 1)[1] for line in printed[1:]}
    assert described["module"] == __name__ and described["page"] == "https://example.org/webcorpus"
    assert (described["access"], described["licence"], described["source"], described["subsets"]) == ("open", "cc-by-4.0", "the web", "fr: -")
    assert described["files"] == f"distribution.zip  {digest}  {url}"
    assert described["saved"] == "no. Save it with `python -m drbenchmark.corpus.cli download WebCorpus`, on a machine that has access to the web."
    corpus_command("download", "webcorpus")
    today = __import__("datetime").date.today().isoformat()
    assert corpus_command("catalogue", "WebCorpus").splitlines()[-1].split(None, 1) == ["saved", f"default ({today})"]

    # Several corpora, each with a line for the subsets of each of its languages, and the ones that are saved
    corpus_command("download", "E3C", "--languages", "it")
    several = corpus_command("catalogue", "E3C", "DEFT2019", "mediqal").split("\n\n")
    assert [block.splitlines()[0].partition(":")[0] for block in several] == ["E3C", "DEFT2019", "MediQAl"]
    e3c = several[0].splitlines()
    assert e3c[0] == "E3C: clinical narratives in five languages, annotated with clinical entities and with temporal information."
    assert [line.strip() for line in e3c[6:11]] == ["subsets  fr: French_clinical, French_temporal", "eu: Basque_clinical, Basque_temporal", "en: English_clinical, English_temporal",
                                                    "it: Italian_clinical, Italian_temporal", "es: Spanish_clinical, Spanish_temporal"]
    assert [line.split(None, 1) for line in e3c[1:6]] == [
        ["module", "drbenchmark.corpus.catalogue.fr.e3c"], ["page", "https://github.com/hltfbk/E3C-Corpus"], ["access", "open"],
        ["licence", "the one that the HuggingFace Hub gives"], ["source", "HuggingFace Hub, DrBenchmark/E3C"]]
    assert e3c[-1].split(None, 1) == ["saved", f"Italian_clinical ({today}), Italian_temporal ({today})"] and len(e3c) == 12
    # A corpus whose files are asked for, and the files of the subsets of a corpus that has several
    assert several[1].splitlines()[3].split() == ["access", "request"] and "prepare it from the files of its distribution" in several[1].splitlines()[-1]
    files = [line.split() for line in several[2].splitlines() if "https://" in line and "page" not in line]
    assert [(line[-4] if line[0] == "files" else line[0], line[-1]) for line in files] == [(f"{subset}/{split}.json", f"({subset})") for subset in ("mcqu", "mcqm") for split in SPLITS]
    names = ", ".join(corpus.name for corpus in registry.CORPORA.values())
    assert refused(corpus_command, "catalogue", "Someone/Data") == f"Someone/Data is not a corpus of the catalogue. Its corpora are: {names}" and "CAS, " in names and "CLISTER, " in names
    # A corpus that is named is not chosen: what chooses corpora is refused with it
    for options in (("--languages", "fr"), ("--access", "open"), ("--access", "request", "--languages", "en")):
        assert refused(corpus_command, "catalogue", "E3C", *options) == (
            "--languages and --access choose corpora of the catalogue: the corpora that are named are described whatever their languages and the way they are obtained")


def test_info_prints_the_manifest(corpus_command, repository, hub):
    corpus_command("download", "CAS")
    printed = corpus_command("info", "cas", "pos")
    path, manifest = printed.split("\n", 1)
    assert path == str(repository / "corpora" / "cas" / "pos") and json.loads(manifest) == read_json(repository / "corpora" / "cas" / "pos" / "corpus.json")
    # Without a subset, the ones that are saved
    assert [line for line in corpus_command("info", "CAS").splitlines() if line.startswith("/")] == [
        str(repository / "corpora" / "cas" / subset) for subset in ("cls", "ner_neg", "ner_spec", "pos")]
    assert refused(corpus_command, "info", "QUAERO", "emea").startswith(f"The corpus QUAERO (subset emea) is not in {repository}/corpora/quaero/emea, where it is read.\n")


def test_verify_says_which_corpora_changed(corpus_command, repository, hub, monkeypatch, capsys):
    corpus_command("download", "CAS", "DiaMED")

    def verify(*arguments):
        monkeypatch.setattr(sys, "argv", ["cli", "verify", *arguments])
        with pytest.raises(SystemExit) as stopped:
            cli.main()
        return stopped.value.code, capsys.readouterr().out.splitlines()

    assert verify() == (0, ["cas (cls): as it was saved", "cas (ner_neg): as it was saved", "cas (ner_spec): as it was saved", "cas (pos): as it was saved",
                            "diamed: as it was saved", "5 saved, 0 changed"])
    shutil.rmtree(repository / "corpora" / "cas" / "pos" / "dataset")
    synthetic.dataset_of("cas", "cls").save_to_disk(str(repository / "corpora" / "cas" / "pos" / "dataset"))
    code, lines = verify("CAS")
    assert code == 1 and lines[3] == "cas (pos): CHANGED" and lines[-1] == "4 saved, 1 changed"
    assert [line.strip().split(":")[0] for line in lines[4:-1]] == ["columns", "classes", "fingerprint"]
    assert verify("diamed") == (0, ["diamed: as it was saved", "1 saved, 0 changed"])
    assert refused(corpus_command, "verify", "QUAERO") == f"QUAERO: not saved in {repository}/corpora"


# ---------------------------------------------------------------------------------------------
# The command: a corpus that is not on the Hub, and a corpus of one's own
# ---------------------------------------------------------------------------------------------

def brat_corpus(root):
    """A small corpus laid out as the distribution of DEFT-2019: documents with BRAT annotations, and the split of each one."""
    documents = root / "DEFT-cas-cliniques"
    documents.mkdir(parents=True)
    sentences = [
        ("Une femme de {age} ans, d'origine {origine}, était hospitalisée pour une toux sèche. Elle est {issue} le lendemain.", "femme"),
        ("Un homme âgé de {age} ans (origine : {origine}) consultait pour une dyspnée ; l'évolution fut favorable. Le patient est {issue}.", "homme"),
        ("Il s'agit d'un patient de {age} ans. L'examen était normal. Issue : {issue}.", "patient"),
    ]
    origins, issues, distribution = ["africaine", "asiatique", "européenne"], ["décédée", "guéri", "sortie"], []
    for number in range(14):
        template, gender = sentences[number % len(sentences)]
        values = {"age": str(20 + 3 * number), "origine": origins[number % 3], "issue": issues[number % 3]}
        text = template.format(**values)
        annotations = []
        for kind, value in (("genre", gender), ("age", values["age"] + " ans"), ("origine", values["origine"]), ("issue", values["issue"])):
            start = text.find(value)
            if start >= 0 and (kind != "origine" or "origine" in template):
                annotations.append(f"T{len(annotations) + 1}\t{kind} {start} {start + len(value)}\t{value}")
        name = f"filepdf-{number:03d}-cas"
        (documents / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
        (documents / f"{name}.ann").write_text("\n".join(annotations) + "\n", encoding="utf-8")
        distribution.append(f"{name}.txt\t{'test 2019' if number % 4 == 3 else 'train 2019'}\tx\ty")
    (root / "distribution-corpus.txt").write_text("\n".join(distribution) + "\n", encoding="utf-8")
    return root


def test_deft2019_is_converted_as_its_loading_script_did(tmp_path):
    """The corpus is read from the files of its distribution: the examples are the ones that the script of `datasets` gave.

    The digest is the one of what this script, which `datasets` no longer runs, read of the same files.
    """
    dataset = registry.CORPORA["deft2019"].convert(str(brat_corpus(tmp_path / "deft")))
    assert {split: len(dataset[split]) for split in dataset} == {"train": 17, "validation": 8, "test": 7}
    assert dataset["train"].features["ner_tags"].feature.names == ["O", "B-age", "I-age", "B-genre", "I-genre", "B-issue", "I-issue", "B-origine", "I-origine"]
    assert dataset["train"][0] == {
        "id": "0", "document_id": "filepdf-000-cas",
        "tokens": ["Une", "femme", "de", "20", "ans", ",", "d'", "origine", "africaine", ",", "était", "hospitalisée", "pour", "une", "toux", "sèche", "."],
        "ner_tags": [0, 3, 0, 1, 2, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0],
    }
    read = {split: {"names": dataset[split].features["ner_tags"].feature.names, "columns": dataset[split].column_names, "rows": list(dataset[split])}
            for split in sorted(dataset)}
    digest = hashlib.sha256(json.dumps(read, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert digest == "6e994227cdfd55e235a9e677338900b1d0e0021dc6b44b42ce2e70761bb6ca33"


def test_prepare_saves_a_corpus_from_the_files_of_its_distribution(corpus_command, repository, tmp_path):
    distribution = brat_corpus(tmp_path / "deft")
    printed = corpus_command("prepare", "deft2019", "--from", distribution)
    path = repository / "corpora" / "deft2019" / "default"
    assert printed == f"DEFT2019 is saved in {path}: 17 train, 8 validation, 7 test\n"
    manifest = read_json(path / "corpus.json")
    assert manifest["source"] == {"type": "files", "converter": "deft2019", "directory": str(distribution)}
    assert (manifest["corpus"], manifest["subset"], manifest["columns"]["ner_tags"]) == ("DEFT2019", None, "list of class")
    # A run reads it there
    assert len(store.load("DrBenchmark/DEFT2019", offline=True)["test"]) == 7

    assert refused(corpus_command, "prepare", "CAS", "--from", distribution) == (
        "CAS is on the HuggingFace Hub: it is saved with `python -m drbenchmark.corpus.cli download CAS`")
    assert refused(corpus_command, "prepare", "DEFT2019", "--from", tmp_path) == (
        f"{tmp_path}/distribution-corpus.txt does not exist: the directory of the corpus has distribution-corpus.txt and DEFT-cas-cliniques/")
    assert refused(corpus_command, "prepare", "Someone/Data", "--from", tmp_path).startswith("Someone/Data is not a corpus of the catalogue.")


class WebCorpus(registry.Corpus):
    """A corpus of the catalogue that is read where its authors distribute it: its files are the ones of DEFT-2019, and it reads them in the same way."""

    licence = "cc-by-4.0"
    # The subsets that it was asked for
    asked = []

    def convert(self, directory, subset=None):
        self.asked.append(subset)
        return registry.CORPORA["deft2019"].convert(directory, subset)


@pytest.fixture
def web_corpus(tmp_path, monkeypatch):
    """A corpus of the benchmark that is read where its authors distribute it: the address of its archive, and its SHA-256."""
    url, digest = distribution_archive(tmp_path / "web")
    monkeypatch.setattr(WebCorpus, "asked", [])
    monkeypatch.setitem(registry.CORPORA, "webcorpus", WebCorpus(source=sources.Web({None: {"distribution.zip": (url, digest)}})))
    return url, digest


def test_corpus_that_is_distributed_on_the_web_is_downloaded(corpus_command, repository, web_corpus, hub):
    url, digest = web_corpus
    path = repository / "corpora" / "webcorpus" / "default"
    assert refused(store.load, "DrBenchmark/WebCorpus", None, None, True) == (
        f"The corpus DrBenchmark/WebCorpus is not in {path}, where it is read.\n"
        "Save it with `python -m drbenchmark.corpus.cli download WebCorpus`, on a machine that has access to the web.")
    assert next(line for line in corpus_command("list").splitlines() if line.startswith("WebCorpus")).split() == ["WebCorpus", "-", "fr", "the", "web", "no", "-", "-", "-"]

    corpus_command("download", "webcorpus")
    manifest = read_json(path / "corpus.json")
    assert manifest["source"] == {"type": "web", "converter": "webcorpus", "files": {"distribution.zip": {"url": url, "sha256": digest}}}
    assert (manifest["corpus"], manifest["subset"], manifest["licence"], manifest["splits"]) == ("WebCorpus", None, "cc-by-4.0", {"train": 17, "validation": 8, "test": 7})
    assert next(line for line in corpus_command("list").splitlines() if line.startswith("WebCorpus")).split()[2:6] == ["fr", "the", "web", manifest["saved"]]
    # A run reads it there, without the network
    assert len(store.load("DrBenchmark/WebCorpus", offline=True)["test"]) == 7
    assert hub == []

    # Its files are the ones that their SHA-256 say: it has no other revision
    assert refused(corpus_command, "download", "WebCorpus", "--revision", "v1.0") == (
        "--revision is the revision of a corpus of the HuggingFace Hub: the files of WebCorpus are the ones that their SHA-256 say")
    # It is saved with the corpora of the Hub when no corpus is named, and by the first run that reads it with the network
    shutil.rmtree(repository / "corpora" / "webcorpus")
    corpus_command("download")
    assert (path / "corpus.json").is_file() and len(hub) == len(ON_THE_HUB)
    shutil.rmtree(repository / "corpora" / "webcorpus")
    assert len(store.load("DrBenchmark/WebCorpus")["train"]) == 17 and store.is_saved(str(path))


def test_prepare_saves_a_corpus_of_the_web_from_files_of_the_disk(corpus_command, repository, web_corpus, tmp_path, monkeypatch):
    """Without the network, the files of the distribution are carried to the machine: the corpus reads them in the same way."""
    distribution = brat_corpus(tmp_path / "files")
    path = repository / "corpora" / "webcorpus"
    assert corpus_command("prepare", "WebCorpus", "--from", distribution) == f"WebCorpus is saved in {path / 'default'}: 17 train, 8 validation, 7 test\n"
    manifest = read_json(path / "default" / "corpus.json")
    assert manifest["source"] == {"type": "files", "converter": "webcorpus", "directory": str(distribution)} and manifest["licence"] == "cc-by-4.0"

    # Each subset of a corpus that has several is saved: its subsets are the ones of its files
    monkeypatch.setitem(registry.CORPORA, "webcorpus", WebCorpus(source=sources.Web({"one": {}, "two": {}})))
    assert corpus_command("prepare", "WebCorpus", "--from", distribution).splitlines() == [
        f"WebCorpus ({subset}) is saved in {path / subset}: 17 train, 8 validation, 7 test" for subset in ("one", "two")]
    assert read_json(path / "two" / "corpus.json")["subset"] == "two" and WebCorpus.asked == [None, "one", "two"]


def test_prepare_saves_the_subsets_of_other_languages_when_they_are_asked_for(corpus_command, repository, tmp_path):
    """A corpus whose files have other languages: the subsets of the ones that are asked for are made of the files, as `download --languages` saves them."""
    def question(number, language):
        return {"id": number, "correct_option": 2, "full_question": f"Caso {number} ({language})?", "options": {"1": "Uno.", "2": "Dos.", "3": "Tres.", "4": "Cuatro.", "5": None}, "full_answer": "Dos.",
                "lang": language, "type": "PEDIATRÍA", "year": 2016}

    for language in ("fr", "es", "it"):
        for name, numbers in (("train", (1, 2)), ("dev", (3,)), ("test", (4,))):
            write(tmp_path / "files" / "data" / language / f"{name}.{language}.casimedicos.rag.jsonl", "".join(json.dumps(question(number, language)) + "\n" for number in numbers))
    path = repository / "corpora" / "medexpqa"
    assert corpus_command("prepare", "MedExpQA", "--from", tmp_path / "files", "--languages", "it", "ES").splitlines() == [
        f"MedExpQA ({language}) is saved in {path / language}: 2 train, 1 validation, 1 test" for language in ("it", "es")]
    assert [read_json(path / language / "corpus.json")["language"] for language in ("it", "es")] == ["it", "es"] and not (path / "default").exists()
    assert store.load("DrBenchmark/MedExpQA", "it", offline=True)["test"][0]["question"] == "Caso 4 (it)?"
    # Without a language, the subsets of the language of the corpus; French is a language as another one
    assert corpus_command("prepare", "MedExpQA", "--from", tmp_path / "files") == f"MedExpQA is saved in {path / 'default'}: 2 train, 1 validation, 1 test\n"
    assert corpus_command("prepare", "MedExpQA", "--from", tmp_path / "files", "--languages", "fr") == f"MedExpQA is saved in {path / 'default'}: 2 train, 1 validation, 1 test\n"
    assert read_json(path / "default" / "corpus.json")["language"] == "fr"
    # A language that the corpus does not have, and the files of a language that are not there
    assert refused(corpus_command, "prepare", "MedExpQA", "--from", tmp_path / "files", "--languages", "it", "de").startswith("MedExpQA has no subset in de: its subsets are in fr, en, es, it")
    assert refused(corpus_command, "prepare", "MedExpQA", "--from", tmp_path / "files", "--languages", "en").startswith(f"{tmp_path}/files/data/en/train.en.casimedicos.rag.jsonl does not exist")
    assert not (path / "en").exists()


def conll_files(directory):
    sentences = {"train": "Le\tO\npatient\tB-PER\n\nParis\tB-LOC\n\n", "validation": "Il\tO\ntousse\tO\n\n", "test": "Marie\tB-PER\nDupont\tI-PER\n\n"}
    return {split: write(directory / f"{split}.conll", text) for split, text in sentences.items()}


def test_import_saves_a_corpus_of_labelled_words(corpus_command, repository, tmp_path):
    files = conll_files(tmp_path / "files")
    printed = corpus_command("import", "--name", "mycorpus", *(argument for split in SPLITS for argument in (f"--{split}", files[split])))
    path = repository / "corpora" / "mycorpus" / "default"
    assert printed.splitlines() == [f"mycorpus is saved in {path}: 2 train, 1 validation, 1 test", "    ner_tags: 4 classes (O, B-LOC, B-PER, I-PER)"]

    manifest = read_json(path / "corpus.json")
    assert manifest["source"] == {"type": "files", "format": "conll", "files": {
        split: {"name": f"{split}.conll", "sha256": hashlib.sha256(files[split].read_bytes()).hexdigest()} for split in SPLITS}}
    assert manifest["columns"] == {"tokens": "list of string", "ner_tags": "list of class", "id": "string"}
    dataset = store.load("mycorpus", offline=True)
    assert dataset["test"][0] == {"tokens": ["Marie", "Dupont"], "ner_tags": [2, 3], "id": "0"}


def test_import_saves_a_corpus_that_has_no_validation_set(corpus_command, repository, tmp_path):
    """`--validation` is the file of the validation set of a corpus that has one: a training set and a test set are a corpus."""
    files = conll_files(tmp_path / "files")
    printed = corpus_command("import", "--name", "mycorpus", "--train", files["train"], "--test", files["test"])
    path = repository / "corpora" / "mycorpus" / "default"
    assert printed.splitlines()[0] == f"mycorpus is saved in {path}: 2 train, 1 test"
    manifest = read_json(path / "corpus.json")
    assert manifest["splits"] == {"train": 2, "test": 1} and list(manifest["source"]["files"]) == ["train", "test"]
    dataset = store.load("mycorpus", offline=True)
    assert list(dataset) == ["train", "test"] and dataset["test"][0] == {"tokens": ["Marie", "Dupont"], "ner_tags": [2, 3], "id": "0"}
    # Where the corpora are listed, it has no size for a validation set
    listed = [line.split() for line in corpus_command("list").splitlines() if line.startswith("mycorpus")]
    assert listed and listed[0][-3:] == ["2", "-", "1"]
    # The files of the two sets, without a name that says their format: it is asked for, as it is for three files
    assert refused(corpus_command, "import", "--name", "other", "--train", tmp_path / "train", "--test", tmp_path / "test") == (
        "Give the format of the files with --format: the ends of their names do not say one format")
    # The corpus is written back in two files
    corpus_command("export", "mycorpus", "--format", "conll", "--output", tmp_path / "exported")
    assert sorted(file.name for file in (tmp_path / "exported").iterdir()) == ["mycorpus-test.conll", "mycorpus-train.conll"]
    # A training set and a test set are what a corpus cannot do without
    with pytest.raises(SystemExit) as error:
        corpus_command("import", "--name", "another", "--train", files["train"], "--validation", files["validation"])
    assert error.value.code == 2 and not (repository / "corpora" / "another").exists()


def test_import_says_the_language_of_a_corpus(corpus_command, repository, tmp_path):
    files = conll_files(tmp_path / "files")
    arguments = [argument for split in SPLITS for argument in (f"--{split}", files[split])]
    corpus_command("import", "--name", "mycorpus", "--subset", "it", "--language", "IT", *arguments)
    assert read_json(repository / "corpora" / "mycorpus" / "it" / "corpus.json")["language"] == "it"
    # A corpus may not say its language
    corpus_command("import", "--name", "mycorpus", *arguments)
    assert read_json(repository / "corpora" / "mycorpus" / "default" / "corpus.json")["language"] is None
    assert refused(corpus_command, "import", "--name", "other", "--language", "italian", *arguments) == (
        "italian is not the code of a language: a language is given by its ISO 639 code, as fr, en or it")
    assert not (repository / "corpora" / "other").exists()


def test_import_gives_the_columns_their_types(corpus_command, repository, tmp_path):
    for split in SPLITS:
        write(tmp_path / f"{split}.tsv", "identifier\tfirst\tsecond\tmoy\tkind\ttopics\twords\n"
              "a\tune toux\tune fièvre\t2.5\tx\tvirology|etiology\tle patient tousse\nb\tun\tdeux\t0\ty\tetiology\til\n")
    arguments = [argument for split in SPLITS for argument in (f"--{split}", tmp_path / f"{split}.tsv")]
    corpus_command("import", "--name", "Mine", "--subset", "v1", *arguments, "--score-column", "moy", "--class-column", "kind",
                   "--labels-column", "topics", "--words-column", "words")
    manifest = read_json(repository / "corpora" / "mine" / "v1" / "corpus.json")
    assert (manifest["corpus"], manifest["subset"], manifest["source"]["format"]) == ("Mine", "v1", "tsv")
    assert manifest["columns"] == {
        "identifier": "string", "first": "string", "second": "string", "moy": "float32", "kind": "class", "topics": "list of class",
        "words": "list of string", "id": "string", "topics_one_hot": "list of float32"}
    assert manifest["classes"] == {"kind": ["x", "y"], "topics": ["etiology", "virology"]}
    assert store.load("Mine", "v1", offline=True)["train"][0]["topics_one_hot"] == [1.0, 1.0]


def test_import_reads_the_files_of_an_archive_of_the_web(corpus_command, repository, tmp_path):
    conll_files(tmp_path / "packed" / "corpus")
    archive = shutil.make_archive(str(tmp_path / "corpus"), "zip", tmp_path / "packed")
    digest = hashlib.sha256(open(archive, "rb").read()).hexdigest()
    arguments = ["import", "--name", "fromtheweb", "--url", "file://" + archive, *(argument for split in SPLITS for argument in (f"--{split}", f"corpus/{split}.conll"))]

    assert refused(corpus_command, *arguments, "--sha256", "0" * 64).startswith(f"file://{archive} does not have the SHA-256 that is expected")
    assert not (repository / "corpora").exists()
    corpus_command(*arguments, "--sha256", digest)
    source = read_json(repository / "corpora" / "fromtheweb" / "default" / "corpus.json")["source"]
    assert (source["type"], source["url"], source["sha256"]) == ("url", "file://" + archive, digest)


def test_import_refuses_what_it_cannot_save(corpus_command, repository, tmp_path):
    files = conll_files(tmp_path / "files")
    arguments = [argument for split in SPLITS for argument in (f"--{split}", files[split])]
    corpus_command("import", "--name", "mycorpus", *arguments)
    assert refused(corpus_command, "import", "--name", "mycorpus", *arguments) == (
        f"mycorpus is already saved in {repository}/corpora/mycorpus/default: give --force to replace it")
    corpus_command("import", "--name", "mycorpus", *arguments, "--force")
    assert refused(corpus_command, "import", "--name", "DrBenchmark/CAS", *arguments) == "DrBenchmark/CAS is the name of a corpus of the catalogue: give another name to yours"

    # The format: the one that the names of the files say, or the one that is given
    unnamed = {split: write(tmp_path / "unnamed" / f"{split}.txt", files[split].read_text()) for split in SPLITS}
    unnamed_arguments = [argument for split in SPLITS for argument in (f"--{split}", unnamed[split])]
    assert refused(corpus_command, "import", "--name", "other", *unnamed_arguments) == (
        "Give the format of the files with --format: the ends of their names do not say one format")
    corpus_command("import", "--name", "other", "--format", "conll", *unnamed_arguments)
    assert store.is_saved(str(repository / "corpora" / "other" / "default"))

    assert refused(corpus_command, "import", "--name", "third", "--train", tmp_path / "missing.conll", *arguments[2:]) == f"{tmp_path}/missing.conll does not exist"
    assert refused(corpus_command, "import", "--name", "third", *arguments, "--class-column", "label") == (
        "The example 1 of the split train has no column label: its columns are tokens, ner_tags")
    assert not (repository / "corpora" / "third").exists()


@pytest.mark.parametrize("recipe, subset, file_format, columns", [
    ("quaero", "emea", "conll", []),
    ("cas", "pos", "conll", ["--tags-column", "pos_tags"]),
    ("diamed", None, "csv", ["--class-column", "icd-10"]),
    ("clister", "source", "tsv", ["--score-column", "label"]),
    ("morfitt", "source", "jsonl", ["--labels-column", "specialities"]),
])
def test_exported_corpus_is_imported_back(recipe, subset, file_format, columns, corpus_command, repository, hub, tmp_path):
    """The splits of a corpus are written in files, which give the same examples when they are imported."""
    corpus_command("download", recipe)
    printed = corpus_command("export", recipe, *([subset] if subset else []), "--format", file_format, "--output", tmp_path / "exported", *columns[:2 * (file_format == "conll")])
    name = recipe + (f"-{subset}" if subset else "")
    files = {split: tmp_path / "exported" / f"{name}-{split}.{file_format}" for split in SPLITS}
    assert printed.splitlines() == [f"{files[split]}: {synthetic.SPLIT_SIZES[split]} examples" for split in SPLITS]

    corpus_command("import", "--name", "back", *(argument for split in SPLITS for argument in (f"--{split}", files[split])), *columns)
    original, back = store.load(f"DrBenchmark/{recipe}", subset, offline=True), store.load("back", offline=True)
    # The classes of an imported corpus are in alphabetical order: what numbers them is not compared
    kept = [column for column in back["train"].column_names
            if column in original["train"].column_names and (file_format != "conll" or column != "id") and not column.endswith("_one_hot")]
    assert len(kept) >= 2
    for split in SPLITS:
        first, second = cli.readable(original[split]), cli.readable(back[split])
        assert len(first) == len(second) == synthetic.SPLIT_SIZES[split]
        for expected, found in zip(first, second):
            # A number is written with the digits of a 32-bit one
            assert close({column: found[column] for column in kept}, {column: expected[column] for column in kept}), (found, expected)
    if "--labels-column" in columns:
        # 0 or 1 for each label, in the order of the labels of the corpus that is imported
        labels = back["train"].features["specialities"].feature.names
        assert labels == sorted(original["train"].features["specialities"].feature.names)
        for example in cli.readable(back["train"]):
            assert [label for label, value in zip(labels, example["specialities_one_hot"]) if value] == sorted(example["specialities"])


def test_export_refuses_what_it_cannot_write(corpus_command, repository, hub, tmp_path):
    corpus_command("download", "CAS", "DiaMED")
    assert refused(corpus_command, "export", "CAS", "--format", "csv") == "CAS has several subsets: give one of cls, ner_neg, ner_spec, pos"
    assert refused(corpus_command, "export", "DiaMED", "--format", "conll", "--output", tmp_path).startswith(
        "DiaMED does not label words: its examples are not written in a CoNLL file. Its columns are ")
    assert refused(corpus_command, "export", "QUAERO", "emea", "--format", "csv").startswith("The corpus QUAERO (subset emea) is not in ")
    assert list(tmp_path.iterdir()) == [repository]


def test_command_says_why_it_stops(tmp_path):
    """As a command: the message, without the lines of Python that lead to it. In a copy of the package: the repository may have corpora."""
    copy = tmp_path / "copy"
    copy.mkdir()
    copy_package(copy)
    completed = python_m("drbenchmark.corpus.cli", "info", "QUAERO", repository=copy)
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr.splitlines() == [
        f"No subset of the corpus QUAERO is saved in {copy}/corpora/quaero.",
        "Save it with `python -m drbenchmark.corpus.cli download QUAERO`, on a machine that has access to the HuggingFace Hub.",
    ]
    usage = python_m("drbenchmark.corpus.cli", "--help", repository=copy)
    assert usage.returncode == 0 and all(command in usage.stdout for command in ("download", "list", "info", "verify", "prepare", "import", "export"))


def test_corpus_that_another_run_saved_meanwhile_is_kept(repository, monkeypatch):
    """Two runs that start together download the same corpus: the first one that is saved is the one that both of them read."""
    path = store.directory("DrBenchmark/CAS", "pos")

    def fetch(self, subset):
        # While this run downloads the corpus, another one saves it
        store.save(small_corpus(sizes=(5, 2, 2)), path, "CAS", "pos", {"type": "hub", "saved by": "another run"})
        return small_corpus()

    monkeypatch.setattr(sources.Hub, "fetch", fetch)
    monkeypatch.setattr(sources.Hub, "describe", lambda self: ({"type": "hub", "saved by": "this run"}, None))
    dataset = store.load("DrBenchmark/CAS", "pos")
    assert len(dataset["train"]) == 5
    assert store.manifest_of(path)["source"] == {"type": "hub", "saved by": "another run"} and store.verify(path) == []
    assert [entry.name for entry in (repository / "corpora" / "cas").iterdir()] == ["pos"]
