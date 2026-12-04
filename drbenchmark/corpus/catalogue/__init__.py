"""The catalogue of the corpora: one module for each corpus, with its class.

The module of a corpus has its name in lower case, `fracco.py` for FRACCO, and defines the
class of the corpus, a `Corpus` whose name is the one of the module whatever its case. The class
says what the toolkit knows of the corpus:

- `source`: where it comes from. `Hub` for a dataset that the HuggingFace Hub gives as the runs
  read it, `Zenodo`, `HubFiles` or `GitHub` for the files that its authors distribute, each
  with its SHA-256, and nothing for a corpus whose files have to be acquired first, which is
  prepared from them (`python -m drbenchmark.corpus.cli prepare`): see `sources`;
- `subsets`: its subsets, and `language`, the language that they are in, which is French when
  the class does not say it;
- `others`: the same subsets in the other languages that the corpus has, by language. A task
  of the corpus is then a task in each of these languages, `e3c-ner_clinical@en`, when the
  table of the tasks gives its subset or the corpus has one subset;
- `licence`: its licence, when it is read from files;
- `access`: how it is obtained, when it is not downloaded as it is, and `homepage`, the page
  where its authors describe it: see `base`;
- `convert`: what makes its splits of the files of a directory, for a corpus that is read from
  files. The columns are the ones of the kind of its task: see `docs/adding_a_task.md`.

The docstring of the module describes the corpus: what it is, where it is read, and what its
class does of its files. Its first line is the name of the corpus as its authors write it, a
colon and what the corpus is, in a sentence: what the catalogue shows of the corpus
(`python -m drbenchmark.corpus.cli catalogue`).

A corpus is added by its module: there is no list to add it to. **The module of a corpus loads
no library when it is imported**: the catalogue is read by every command, which starts with any
Python and says the library that it lacks. The libraries are imported where they are used, in
`convert` and in what it calls.
"""

import importlib
import pkgutil

from ..base import Corpus


def class_of(name):
    """The class of the corpus that a module of the catalogue defines: the one whose name is the name of the module, whatever its case."""
    module = importlib.import_module(f"{__name__}.{name}")
    # A class once, whatever the names that the module gives it
    classes = {value for value in vars(module).values()
               if isinstance(value, type) and issubclass(value, Corpus) and value.__module__ == module.__name__ and (value.name or value.__name__).lower() == name}
    if len(classes) != 1:
        raise ImportError(f"{module.__file__} defines the class of one corpus, a `Corpus` whose name is {name} whatever its case: it has {len(classes)} of them")
    return classes.pop()


def corpora():
    """The corpora of the catalogue, by their names in lower case and in the order of these names: {name: corpus}.

    A module whose name begins with an underscore is not the one of a corpus: what several
    corpora share.
    """
    names = sorted(module.name for module in pkgutil.iter_modules(__path__) if not module.name.startswith("_"))
    return {name: class_of(name)() for name in names}
