"""What a corpus is: the class that the corpora of the catalogue are subclasses of.

A corpus of the catalogue has a module of its own in `catalogue`, with its class: what the class
says is what the toolkit knows of the corpus. `registry` reads the catalogue.

This module loads no library.
"""

import copy
import re
import sys

from . import sources

# The language of the subsets of the benchmark, as the manifest of a corpus writes it: an ISO 639-1 code
FRENCH = "fr"
# How a corpus is obtained: it is downloaded as it is, or once its conditions are accepted on its page, with an account, or its files
# are asked for to its authors
OPEN, CONDITIONS, REQUEST = "open", "conditions", "request"
ACCESS = (OPEN, CONDITIONS, REQUEST)


class Corpus:
    """A corpus: a dataset with the splits of a task, or several of them, its subsets.

    The class of a corpus of the catalogue gives what follows as attributes of the class, and
    defines `convert` when the corpus is read from files: the corpus is created without anything.
    A dataset that has no class, as a repository of the HuggingFace Hub that is not in the
    catalogue, is a `Corpus` that is given its name, its subsets and its source: nothing says
    its language.
    """

    #: Its name: the one of its class, when the class gives no other one. Its directory has this name in lower case
    name = None
    #: Its subsets: `(None,)` for a corpus that has none. When the class does not give them, the subsets of a corpus that is read on the web are the ones of its files
    subsets = None
    #: Where it comes from, see `sources`: None for a corpus that is prepared from files, with `python -m drbenchmark.corpus.cli prepare`
    source = None
    #: The language of its subsets, by its ISO 639 code: French for the corpora of the benchmark
    language = FRENCH
    #: The same subsets in the other languages that it has, {language: subsets}: the ones of a language are in the order of `subsets`, with None for a subset that the language does not have
    others = {}
    #: Its licence, for a corpus that is read on the web: the HuggingFace Hub says the one of a corpus that is read there
    licence = None
    #: How it is obtained, one of `ACCESS`. When the class does not say it, a corpus that has a source is `OPEN`, and one that has none is `REQUEST`:
    #: its files are asked for, then it is prepared from them. `CONDITIONS` is said by the class of a corpus of the HuggingFace Hub that is only
    #: given to an account which accepted its conditions: its files are then asked for with the token of the account
    access = None
    #: The page where its authors describe it, or distribute it
    homepage = None

    def __init__(self, name=None, subsets=None, source=None):
        described = type(self)
        if name is None and described is Corpus:
            raise TypeError("A corpus that has no class of its own is given its name")
        self.name = name or described.name or described.__name__
        if described is Corpus:
            self.language = None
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
        wrong = [code for code in (self.language, *self.others) if code is not None and not re.fullmatch("[a-z]{2,3}", code)]
        if wrong:
            raise ValueError(f"{self.name}: a language is given by its ISO 639 code, in lower case, as fr, en or it: {', '.join(wrong)}")
        if self.language in self.others or any(len(subsets) != len(self.subsets) for subsets in self.others.values()):
            raise ValueError(f"{self.name}: `others` has the subsets of each other language than {self.language}, in the order of {self.subsets}, with None for a subset that a language does not have")
        self.access = self.access or (REQUEST if self.source is None else OPEN)
        if self.access not in ACCESS or (self.access == REQUEST) != (self.source is None):
            raise ValueError(f"{self.name}: `access` is {OPEN} or {CONDITIONS} for a corpus that has a source, and {REQUEST} for a corpus that has none, whose files are asked for")
        if isinstance(self.source, sources.Web):
            # The files of a corpus that has conditions are asked for with the token of the account that accepted them
            self.source.token = self.access == CONDITIONS

    def __repr__(self):
        return f"<corpus {self.name}>"

    @property
    def key(self):
        """Its name in lower case: the one of its module in the catalogue, and of its directory."""
        return self.name.lower()

    @property
    def description(self):
        """What the corpus is, in a sentence: the first line of the docstring of its module, after its name. None for a dataset that has no class."""
        written = getattr(sys.modules.get(type(self).__module__), "__doc__", None) if type(self) is not Corpus else None
        return written.strip().splitlines()[0].partition(": ")[2] or None if written else None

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
        """The language of a subset of the corpus: None for a subset that is not known here."""
        if subset in self.subsets:
            return self.language
        return next((language for language, subsets in self.others.items() if subset is not None and subset in subsets), None)

    def in_languages(self, languages):
        """The subsets of the corpus in languages, in the order of the languages that are asked."""
        of_each = {self.language: self.subsets, **{language: tuple(subset for subset in subsets if subset is not None) for language, subsets in self.others.items()}}
        return tuple(subset for language in dict.fromkeys(languages) for subset in of_each.get(language, ()))

    def in_language(self, subset, language):
        """The subset that one of the subsets of the corpus is in another of its languages: None when the language does not have it."""
        if language not in self.others or subset not in self.subsets:
            return None
        return self.others[language][self.subsets.index(subset)]

    def languages(self):
        """The languages that the corpus has: its own, then the other ones."""
        return (self.language, *self.others)
