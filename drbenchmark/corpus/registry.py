"""The corpora of the catalogue: their subsets, and where each of them comes from.

Each corpus has a module of its own in `catalogue`, with its class: the corpora are the ones of
the modules that the catalogue has, and there is no list to add a corpus to.

The benchmark is in French: its corpora are the French ones of the catalogue, and their subsets
are French ones. The catalogue also has corpora in other languages, which are not corpora of the
benchmark. Some corpora have the same annotations in other languages than their own, in other
subsets of their dataset: the class of the corpus names them by language, and they are saved
when they are asked for.
"""

from . import catalogue, sources
# What a corpus is, and the language of the benchmark: what uses the corpora reads them here
from .base import FRENCH, Corpus  # noqa: F401

# The organisation of the HuggingFace Hub that has the corpora of the benchmark
ORGANISATION = "DrBenchmark"

# The corpora, by their names in lower case and in the order of these names
CORPORA = catalogue.corpora()


def name_of(dataset):
    """The name of the directory of the corpus of a dataset: `cas` for `DrBenchmark/CAS`, as for `CAS`.

    The dataset of another organisation keeps its organisation, `someone__cas` for `someone/CAS`:
    it is not the corpus of the catalogue that has the same name.
    """
    parts = dataset.strip("/").split("/")
    if len(parts) > 1 and parts[0] == ORGANISATION:
        parts = parts[1:]
    return "__".join(parts).lower()


def find(dataset):
    """The corpus of a dataset: one of the catalogue, or else a dataset of the HuggingFace Hub when its name is the one of a repository.

    None for a name that says nothing of where the corpus comes from: a corpus of one's own, which is imported.
    """
    corpus = CORPORA.get(name_of(dataset))
    if corpus is not None:
        return corpus
    if "/" in dataset.strip("/"):
        return Corpus(dataset.strip("/"), (None,), sources.Hub(dataset.strip("/")))
    return None


def language_of(dataset, subset=None):
    """The language of a subset of a corpus of the catalogue, as its manifest writes it: None for a corpus, or a subset, that is not known here."""
    corpus = CORPORA.get(name_of(dataset))
    return None if corpus is None else corpus.language_of(subset_of(dataset, subset))


def is_of_the_catalogue(dataset):
    """Whether a dataset is a corpus of the catalogue: one of the benchmark, or one in another language."""
    return name_of(dataset) in CORPORA


def subset_of(dataset, subset=None):
    """The subset of a corpus that is meant when none is given: the one of a corpus of the catalogue that has only one.

    MORFITT and CLISTER have one subset, `source`: it is the one that the HuggingFace Hub gives without a name.
    """
    corpus = CORPORA.get(name_of(dataset))
    if subset is None and corpus is not None and len(corpus.subsets) == 1:
        return corpus.subsets[0]
    return subset
