"""The catalogue of the corpora: one module for each corpus, with its class, in the directory of its language.

The module of a corpus has its name in lower case and is in the directory of the language of the
corpus, by its ISO 639 code: `fr/fracco.py` for FRACCO, which is in French. It defines the class
of the corpus, a `Corpus` whose name is the one of the module whatever its case. The class says
what the toolkit knows of the corpus:

- `source`: where it comes from. `Hub` for a dataset that the HuggingFace Hub gives as the runs
  read it, `Zenodo`, `HubFiles` or `GitHub` for the files that its authors distribute, each
  with its SHA-256, and nothing for a corpus whose files have to be acquired first, which is
  prepared from them (`python -m drbenchmark.corpus.cli prepare`): see `sources`;
- `subsets`: its subsets. Their language is the one of the directory of the module: the class
  does not say it;
- `others`: the same subsets in the other languages that the corpus has, by language. A task
  of the corpus is then a task in each of these languages, `e3c-ner_clinical@en`, when the
  table of the tasks gives its subset or the corpus has one subset;
- `licence`: its licence, when it is read from files;
- `access`: how it is obtained, when it is not downloaded as it is, and `homepage`, the page
  where its authors describe it: see `base`;
- `convert`: what makes its splits of the files of a directory, for a corpus that is read from
  files. The columns are the ones of the kind of its task: see `docs/adding_a_task.md`.

A corpus that has several languages has one module, in the directory of the language of its
subsets: E3C and MantraGSC are in `fr/`, with their French subsets, and name the subsets of
their other languages (`others`).

The docstring of the module describes the corpus: what it is, where it is read, and what its
class does of its files. Its first line is the name of the corpus as its authors write it, a
colon and what the corpus is, in a sentence: what the catalogue shows of the corpus
(`python -m drbenchmark.corpus.cli catalogue`).

The directory of a language is a package: it has an `__init__.py`, which says the language,
as `fr/`. A module or a directory whose name begins with an underscore is not the one of a
corpus, or of a language: what several corpora share.

A corpus is added by its module: there is no list to add it to. **The module of a corpus loads
no library when it is imported**: the catalogue is read by every command, which starts with any
Python and says the library that it lacks. The libraries are imported where they are used, in
`convert` and in what it calls.
"""

import importlib
import os
import pkgutil

from ..base import Corpus, is_language_code


def class_of(language, name):
    """The class of the corpus that a module of the directory of a language defines: the one whose name is the name of the module, whatever its case."""
    module = importlib.import_module(f"{__name__}.{language}.{name}")
    # A class once, whatever the names that the module gives it
    classes = {value for value in vars(module).values()
               if isinstance(value, type) and issubclass(value, Corpus) and value.__module__ == module.__name__ and (value.name or value.__name__).lower() == name}
    if len(classes) != 1:
        raise ImportError(f"{module.__file__} defines the class of one corpus, a `Corpus` whose name is {name} whatever its case: it has {len(classes)} of them")
    return classes.pop()


def languages():
    """The languages that the catalogue has a directory of, in the order of their codes.

    Next to its `__init__.py`, the catalogue has the directories of the languages, packages
    that have the code of their language as their name, and what begins with an underscore:
    what several corpora share. Three other things would leave corpora out without a word, and
    are refused: a module next to the directories, a directory that has another name, and a
    directory of modules that has no `__init__.py`, which Python does not list. A directory
    that has no module is not one of the catalogue: what is left of a directory that another
    version of the toolkit has. The directory of a language is read for its modules alone: a
    directory that it would have is not looked at.
    """
    # {name: whether it is a package, or None for a directory of modules that is not one}
    listed = {entry.name: entry.ispkg for entry in pkgutil.iter_modules(__path__)}
    for path in __path__:
        for name in os.listdir(path) if os.path.isdir(path) else ():
            inside = os.path.join(path, name)
            if name not in listed and not name.startswith(".") and os.path.isdir(inside) and any(file.endswith(".py") for file in os.listdir(inside)):
                listed[name] = None
    found = []
    for name, package in sorted(listed.items()):
        if name.startswith("_"):
            continue
        if package is False:
            raise ImportError(f"{name}.py is in no directory of the catalogue: the module of a corpus is in the directory of the language of the corpus, "
                              f"as fr/{name}.py for a corpus in French")
        if not is_language_code(name):
            raise ImportError(f"{name}/ is not the directory of a language: a directory of the catalogue has the ISO 639 code of a language as its name, "
                              "in lower case, as fr, en or it, or a name that begins with an underscore when it has what several corpora share")
        if package is None:
            raise ImportError(f"{name}/ has no __init__.py: the directory of a language is a package, as fr/, and the corpora of its modules would not be read")
        found.append(name)
    return found


def corpora():
    """The corpora of the catalogue, by their names in lower case and in the order of these names: {name: corpus}.

    The module of a corpus is in the directory of its language. A module whose name begins
    with an underscore is not the one of a corpus: what several corpora share.
    """
    found = {}
    for language in languages():
        of_the_language = importlib.import_module(f"{__name__}.{language}")
        for module in pkgutil.iter_modules(of_the_language.__path__):
            if module.name.startswith("_"):
                continue
            if module.name in found:
                raise ImportError(f"{module.name} is the name of two corpora of the catalogue, in {found[module.name].language} and in {language}: "
                                  "a corpus has one module, in the directory of the language of its subsets")
            found[module.name] = class_of(language, module.name)()
    return dict(sorted(found.items()))
