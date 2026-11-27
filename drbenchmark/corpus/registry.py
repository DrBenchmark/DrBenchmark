"""The corpora of the benchmark: their subsets, and where each of them comes from.

The benchmark is in French: the subsets of its corpora are French ones. Some corpora have the same
annotations in other languages, in other subsets of their dataset: they are named here with their
language, and are saved when they are asked for.
"""

import dataclasses

from . import sources


# The organisation of the HuggingFace Hub that has the corpora of the benchmark
ORGANISATION = "DrBenchmark"
# The language of the subsets of the benchmark, as the manifest of a corpus writes it: an ISO 639-1 code
FRENCH = "fr"


@dataclasses.dataclass(frozen=True)
class Corpus:
    """A corpus: a dataset with the splits of a task, or several of them, its subsets."""
    # Its name. Its directory has this name in lower case
    name: str
    # Its subsets: None for a corpus that has no subset
    subsets: tuple
    # Where it comes from: None for a corpus that is prepared from files, with `python -m drbenchmark.corpus.cli prepare`
    source: object
    # The module of `converters` that reads its files, for a corpus that is not in the organisation of the benchmark on the HuggingFace Hub
    converter: str = None
    # The subsets that it has in other languages than French, which are not subsets of the benchmark: ((language, subsets), ...)
    others: tuple = ()

    def language_of(self, subset):
        """The language of a subset of the corpus: French for the ones of the benchmark, None for a subset that is not known here."""
        if subset in self.subsets:
            return FRENCH
        return next((language for language, subsets in self.others if subset in subsets), None)

    def in_languages(self, languages):
        """The subsets of the corpus in languages, in the order of the languages that are asked: the ones of the benchmark for French."""
        of_each = {FRENCH: self.subsets, **dict(self.others)}
        return tuple(subset for language in dict.fromkeys(languages) for subset in of_each.get(language, ()))

    def languages(self):
        """The languages that the corpus has, French first."""
        return (FRENCH, *(language for language, _ in self.others))


def on_the_hub(name, *subsets, others=None):
    """A corpus of the benchmark that is on the HuggingFace Hub: `DrBenchmark/<name>`. `others` are its subsets in other languages: {language: subsets}."""
    return Corpus(name, subsets or (None,), sources.Hub(f"{ORGANISATION}/{name}"), others=tuple((others or {}).items()))


def on_the_web(name, files, licence):
    """A corpus of the benchmark that is read where its authors distribute it.

    `files` are the files of each of its subsets, {subset: {name: (address, SHA-256)}}, with
    the subset None for a corpus that has none. The module of `converters` that has the name
    of the corpus, in lower case, makes the corpus of these files.
    """
    return Corpus(name, tuple(files), sources.Web(files, name.lower(), licence), converter=name.lower())


def file_of_the_hub(repository, revision, path):
    """The address of a file of a dataset of the HuggingFace Hub, at one commit of its repository."""
    return f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{path}"


def files_of_the_hub(repository, revision, files):
    """Files of a dataset of the HuggingFace Hub, at one commit of its repository, from their SHA-256: {name: (address, SHA-256)}."""
    return {name: (file_of_the_hub(repository, revision, name), sha256) for name, sha256 in files.items()}


def file_of_zenodo(record, name):
    """The address of a file of a record of Zenodo: a record is one version of what is deposited, and does not change."""
    return f"https://zenodo.org/records/{record}/files/{name}?download=1"


# The files of the corpora that are read where their authors distribute them, for each of their subsets
FRACCO_FILES = {None: {"FRACCO.zip": (file_of_zenodo(17284817, "FRACCO.zip"), "bdd1c949eaa7b2c90a1d9ffe39f0ef2537ef711b9dbc926485c3c84954d772a2")}}
# The subset that is read: the archive has the two subsets of the corpus
FRASIMED_FILES = {"distemist": {"FRASIMED.zip": (file_of_zenodo(8355629, "FRASIMED.zip"), "9b801c8e1d97c6ed1835e0d4869ed64d74f8a0030bedeeda4be875334cf7e067")}}
MEDIQAL = ("ANR-MALADES/MediQAl", "5af34948a74c7b8807c476204a21149ffb00ea2c")
MEDIQAL_FILES = {
    "mcqu": files_of_the_hub(*MEDIQAL, {
        "mcqu/train.json": "7c8f5bae0255e297955da633101bd0d43784be9fe4972572465c1285783f13f2",
        "mcqu/validation.json": "ef0af56870fe1b958a066a14c2099a00d5a2e82d90b96d67fa90e2c270f37015",
        "mcqu/test.json": "4801aee3e62f9e1d6ebc33c549f8f91767bd2ccc3be222d6c20db73abe078ed7",
    }),
    "mcqm": files_of_the_hub(*MEDIQAL, {
        "mcqm/train.json": "de87e95e00d847f967cb1bd6b603dab2c7437915b2bd7037736fea0e3955dc02",
        "mcqm/validation.json": "4ddda7ac6d097ec86db3050c50254fddf88a691a39166b862e178b1d7eee48d7",
        "mcqm/test.json": "b331ddb4795285477fa21b7ffbb4480c7fa8e9786a96734ae5547808449c7f63",
    }),
}
# One of its two directories: the other one has the same examples in other splits
FRBMEDQA_FILES = {None: files_of_the_hub("abdellahennajari/FrBMedQA", "284c4394327f694784e58998e6a35b1799a766fb", {
    "FrBMedQA/Setting_a/train.json": "17479a0bc907f946535690fd13d8289feddf00df2543f65076abcb0115cbb487",
    "FrBMedQA/Setting_a/val.json": "6f5d88d5f3df40d2b1a1e2474c0272b97bd5e034479916c0a2b15db3e1f942c7",
    "FrBMedQA/Setting_a/test.json": "d4407237ab149ec246f7344922866d595fa2c27a8481438f81684c89eb9e9c43",
})}
# Its French part
MEDEXPQA_FILES = {None: files_of_the_hub("HiTZ/MedExpQA", "78b57699763e00e38acd550f28de24d8a65f1643", {
    "data/fr/train.fr.casimedicos.rag.jsonl": "a3d6c868c4e7f3a015c57ab73d22de00f24c3c6960f08dac782e1082185a527b",
    "data/fr/dev.fr.casimedicos.rag.jsonl": "960b8e08345d7a28a5a88aca21232ced3769fbfc56ccb40cebb4184b15a84078",
    "data/fr/test.fr.casimedicos.rag.jsonl": "af484feba8c5af37aba3c9e21bafb769a1a72df4ce14eea081feafb7972f55e0",
})}
PARHAF_FILES = {None: files_of_the_hub("HealthDataHub/PARHAF", "60426ccdbbbb335e0281f2e5c236b89100ffbd42", {
    "data/train-00000-of-00001.parquet": "e125c9e9726a3472227c94f54ec8a476c98b9dbabab4e52192021417985dfc85",
})}


CORPORA = {corpus.name.lower(): corpus for corpus in (
    on_the_hub("CAS", "pos", "cls", "ner_neg", "ner_spec"),
    on_the_hub("CLISTER", "source"),
    # Its access is restricted: it is prepared from the files of its distribution
    Corpus("DEFT2019", (None,), None, converter="deft2019"),
    on_the_hub("DEFT2020", "task_1", "task_2"),
    on_the_hub("DEFT2021", "cls", "ner"),
    on_the_hub("DiaMED"),
    on_the_hub("E3C", "French_clinical", "French_temporal", others={
        "eu": ("Basque_clinical", "Basque_temporal"), "en": ("English_clinical", "English_temporal"), "it": ("Italian_clinical", "Italian_temporal"),
        "es": ("Spanish_clinical", "Spanish_temporal")}),
    on_the_hub("ESSAI", "pos", "cls", "ner_neg", "ner_spec"),
    on_the_web("FRACCO", FRACCO_FILES, "cc-by-4.0"),
    on_the_web("FRASIMED", FRASIMED_FILES, "cc-by-4.0"),
    on_the_web("FrBMedQA", FRBMEDQA_FILES, "cc-by-4.0"),
    on_the_hub("FrenchMedMCQA"),
    on_the_hub("MANTRAGSC", "fr_emea", "fr_medline", "fr_patents", others={
        "de": ("de_emea", "de_medline", "de_patents"), "en": ("en_emea", "en_patents"), "es": ("es_emea", "es_medline"), "nl": ("nl_emea", "nl_medline")}),
    on_the_web("MedExpQA", MEDEXPQA_FILES, "cc-by-4.0"),
    on_the_web("MediQAl", MEDIQAL_FILES, "cc-by-4.0"),
    on_the_hub("MORFITT", "source"),
    on_the_web("PARHAF", PARHAF_FILES, "cc-by-4.0 and etalab-2.0"),
    on_the_hub("PxCorpus"),
    on_the_hub("QUAERO", "emea", "medline"),
)}


def name_of(dataset):
    """The name of the directory of the corpus of a dataset: `cas` for `DrBenchmark/CAS`, as for `CAS`.

    The dataset of another organisation keeps its organisation, `someone__cas` for `someone/CAS`:
    it is not the corpus of the benchmark that has the same name.
    """
    parts = dataset.strip("/").split("/")
    if len(parts) > 1 and parts[0] == ORGANISATION:
        parts = parts[1:]
    return "__".join(parts).lower()


def find(dataset):
    """The corpus of a dataset: one of the benchmark, or else a dataset of the HuggingFace Hub when its name is the one of a repository.

    None for a name that says nothing of where the corpus comes from: a corpus of one's own, which is imported.
    """
    corpus = CORPORA.get(name_of(dataset))
    if corpus is not None:
        return corpus
    if "/" in dataset.strip("/"):
        return Corpus(dataset.strip("/"), (None,), sources.Hub(dataset.strip("/")))
    return None


def language_of(dataset, subset=None):
    """The language of a subset of a corpus of the benchmark, as its manifest writes it: None for a corpus, or a subset, that is not known here."""
    corpus = CORPORA.get(name_of(dataset))
    return None if corpus is None else corpus.language_of(subset_of(dataset, subset))


def is_of_the_benchmark(dataset):
    return name_of(dataset) in CORPORA


def subset_of(dataset, subset=None):
    """The subset of a corpus that is meant when none is given: the one of a corpus of the benchmark that has only one.

    MORFITT and CLISTER have one subset, `source`: it is the one that the HuggingFace Hub gives without a name.
    """
    corpus = CORPORA.get(name_of(dataset))
    if subset is None and corpus is not None and len(corpus.subsets) == 1:
        return corpus.subsets[0]
    return subset
