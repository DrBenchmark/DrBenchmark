"""What a corpus is: the class that the corpora of the catalogue are subclasses of.

A corpus of the catalogue has a module of its own in `catalogue`, with its class: what the class
says is what the toolkit knows of the corpus. `registry` reads the catalogue.

This module loads no library.
"""

import copy

from . import sources

# The language of the subsets of the benchmark, as the manifest of a corpus writes it: an ISO 639-1 code
FRENCH = "fr"


class Corpus:
    """A corpus: a dataset with the splits of a task, or several of them, its subsets.

    The class of a corpus of the catalogue gives what follows as attributes of the class, and
    defines `convert` when the corpus is read from files: the corpus is created without anything.
    A dataset that has no class, as a repository of the HuggingFace Hub that is not in the
    catalogue, is a `Corpus` that is given its name, its subsets and its source.
    """

    #: Its name: the one of its class, when the class gives no other one. Its directory has this name in lower case
    name = None
    #: Its subsets: `(None,)` for a corpus that has none. When the class does not give them, the subsets of a corpus that is read on the web are the ones of its files
    subsets = None
    #: Where it comes from, see `sources`: None for a corpus that is prepared from files, with `python -m drbenchmark.corpus.cli prepare`
    source = None
    #: The subsets that it has in other languages than French, which are not subsets of the benchmark: {language: subsets}
    others = {}
    #: Its licence, for a corpus that is read on the web: the HuggingFace Hub says the one of a corpus that is read there
    licence = None

    def __init__(self, name=None, subsets=None, source=None):
        described = type(self)
        if name is None and described is Corpus:
            raise TypeError("A corpus that has no class of its own is given its name")
        self.name = name or described.name or described.__name__
        if subsets is not None:
            self.subsets = tuple(subsets)
        if source is not None:
            self.source = source
        if isinstance(self.source, sources.Web):
            # The files are converted by the corpus, and are under its licence
            self.source = self.source.of(self)
            if self.subsets is None:
                self.subsets = tuple(self.source.files)
        if self.subsets is None:
            self.subsets = (None,)

    def __repr__(self):
        return f"<corpus {self.name}>"

    @property
    def key(self):
        """Its name in lower case: the one of its module in the catalogue, and of its directory."""
        return self.name.lower()

    @property
    def converter(self):
        """The name that a manifest gives to what converted the files of the corpus, its own: None for a corpus that is not read from files."""
        return self.key if type(self).convert is not Corpus.convert else None

    def convert(self, directory, subset=None):
        """The corpus that the files of a directory make, for a subset: its splits, as the library `datasets` has them.

        The class of a corpus that is read from files defines it. The files are the ones of its
        distribution, as they are downloaded (`sources.Web`) or as they were acquired
        (`python -m drbenchmark.corpus.cli prepare`). The directory is not trusted: it may have
        other files, and lack the ones that are expected, which is a `FileNotFoundError`.
        """
        raise NotImplementedError(f"{self.name} is not read from files")

    def with_source(self, source):
        """The same corpus, read from another source: another revision of its repository."""
        other = copy.copy(self)
        other.source = source
        return other

    def language_of(self, subset):
        """The language of a subset of the corpus: French for the ones of the benchmark, None for a subset that is not known here."""
        if subset in self.subsets:
            return FRENCH
        return next((language for language, subsets in self.others.items() if subset in subsets), None)

    def in_languages(self, languages):
        """The subsets of the corpus in languages, in the order of the languages that are asked: the ones of the benchmark for French."""
        of_each = {FRENCH: self.subsets, **self.others}
        return tuple(subset for language in dict.fromkeys(languages) for subset in of_each.get(language, ()))

    def languages(self):
        """The languages that the corpus has, French first."""
        return (FRENCH, *self.others)
