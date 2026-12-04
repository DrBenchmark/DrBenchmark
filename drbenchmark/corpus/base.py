"""What a corpus is: the class that the corpora of the catalogue are subclasses of.

A corpus of the catalogue has a module of its own in `catalogue`, in the directory of its
language, with its class: what the class says is what the toolkit knows of the corpus.
`registry` reads the catalogue.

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
# The package of the catalogue: the module of a corpus is in the directory of its language there, `catalogue/fr/fracco.py`
CATALOGUE = f"{__package__}.catalogue"


def is_language_code(code):
    """Whether a text is the code of a language as a manifest writes it, and as the directories of the catalogue are named: ISO 639, in lower case."""
    return isinstance(code, str) and re.fullmatch("[a-z]{2,3}", code) is not None


def directory_of(module):
    """The language whose directory of the catalogue has a module, by its name: `fr` for `catalogue/fr/fracco.py`.

    None for a module that is not the one of a corpus of the catalogue: one of somewhere else,
    or of a directory whose name begins with an underscore, which has what several corpora
    share and is the directory of no language.
    """
    if not module.startswith(CATALOGUE + "."):
        return None
    language, _, name = module[len(CATALOGUE) + 1:].partition(".")
    return language if name and not language.startswith("_") else None


def language_said_by(described):
    """The language of the corpus of a class: what the nearest of the classes that it is made of says.

    A class of the catalogue says the language of the directory of its module, and another
    class says it with `language`: a class that is written somewhere else is in the language
    of the class of the catalogue that it is made of, unless it says another one. The class of
    the catalogue itself says no other language than the one of its directory, and neither do
    the classes that it is made of, up to the class of another corpus of the catalogue: a
    corpus may be made of the one of another language, which says its own, as what that one
    is made of. French, as the benchmark, when no class says a language.
    """
    of_the_catalogue, directory = None, None
    for parent in described.__mro__:
        if parent is Corpus:
            break
        of_the_parent, said = directory_of(parent.__module__), vars(parent).get("language")
        if of_the_catalogue is None:
            if of_the_parent is None:
                if said is not None:
                    return said
                continue
            of_the_catalogue, directory = parent, of_the_parent
        elif of_the_parent is not None:
            # The class of another corpus of the catalogue: what follows is what that corpus is made of, and says its language
            break
        if said is not None and said != directory:
            raise ValueError(f"{of_the_catalogue.name or of_the_catalogue.__name__}: its module is in the directory of the corpora in {directory}, "
                             f"and its class says that it is in {said}")
    return directory or FRENCH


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
    #: The language of its subsets, by its ISO 639 code. A corpus of the catalogue is in the language of the directory of its module, and its class
    #: does not say it. Another class says it, or is in the language of the class that it is made of: see `language_said_by`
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
        # A dataset that has no class does not say its language
        self.language = None if described is Corpus else language_said_by(described)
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
        wrong = [code for code in (self.language, *self.others) if code is not None and not is_language_code(code)]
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
        """Its name in lower case: the one of its module in the catalogue, and of the directory that it is saved in."""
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
