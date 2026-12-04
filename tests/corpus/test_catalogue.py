"""Tests of the catalogue of the corpora: the class of each corpus, in the module that has its name.

Nothing is downloaded: a class is read, and the address of a file is a text.
"""

import os
import subprocess
import sys
import types

import pytest

from helpers import PACKAGE, REPO, environ_of

from drbenchmark.corpus import base, catalogue, registry, sources

# The modules of the catalogue: the files of its directory, but the one of the package
MODULES = sorted(path.stem for path in (PACKAGE / "corpus" / "catalogue").glob("*.py") if path.stem != "__init__")


def test_catalogue_has_the_class_of_each_corpus_in_its_module():
    """A corpus is added by its module: the corpora are the ones of the modules, in the order of their names."""
    assert list(registry.CORPORA) == MODULES and len(MODULES) == 19
    for name, corpus in registry.CORPORA.items():
        described = type(corpus)
        assert described is catalogue.class_of(name) and described.__module__ == f"drbenchmark.corpus.catalogue.{name}", name
        assert issubclass(described, registry.Corpus) and described is not registry.Corpus
        # The name of the corpus is the one of its class, and the one of its module whatever its case
        assert corpus.name == described.__name__ and corpus.key == corpus.name.lower() == name
        # Its module describes it, from its first line: the name of the corpus as its authors write it, then what it is
        written, _, what_it_is = sys.modules[described.__module__].__doc__.splitlines()[0].partition(": ")
        assert written.replace("-", "").lower() == name and what_it_is.endswith(".") and len(what_it_is) > 20, name
    assert registry.Corpus is base.Corpus and registry.FRENCH == base.FRENCH == "fr"


def test_catalogue_is_read_without_any_library():
    """The module of a corpus loads no library: every command reads the catalogue, and starts with any Python."""
    program = (
        "import sys\n"
        "from drbenchmark import dependencies\n"
        "for library in dependencies.LIBRARIES:\n"
        "    sys.modules[library] = None\n"
        "from drbenchmark.corpus import registry\n"
        "print(len(registry.CORPORA), sum(name.startswith('drbenchmark.corpus.catalogue.') for name in sys.modules))\n"
    )
    done = subprocess.run([sys.executable, "-c", program], cwd=REPO, env=environ_of(REPO), capture_output=True, text=True, timeout=300)
    assert (done.returncode, done.stdout, done.stderr) == (0, f"{len(MODULES)} {len(MODULES)}\n", "")


def module_with(name, **values):
    """A module of the catalogue that has values: the classes that are given are defined in it."""
    module = types.ModuleType(f"drbenchmark.corpus.catalogue.{name}")
    module.__file__ = f"catalogue/{name}.py"
    for key, value in values.items():
        if isinstance(value, type) and value.__module__ == __name__:
            value.__module__ = module.__name__
        setattr(module, key, value)
    return module


def test_class_of_a_module_is_the_one_that_has_its_name(monkeypatch):
    class Mine(registry.Corpus):
        pass

    class Shared(registry.Corpus):
        """What several corpora share is not the corpus of the module."""

    class Renamed(registry.Corpus):
        name = "My-Corpus"

    class Other(registry.Corpus):
        """A corpus that does not have the name of its module."""

    class Borrowed(registry.Corpus):
        """A corpus that has the name of a module, and is the one of another module, which this one imports it from."""

    Borrowed.__module__ = "drbenchmark.corpus.catalogue.elsewhere"
    modules = {
        "mine": module_with("mine", Mine=Mine, CORPUS=Mine, Shared=Shared, Imported=registry.Corpus, text="mine"),
        "my-corpus": module_with("my-corpus", Renamed=Renamed),
        "empty": module_with("empty", Other=Other, Imported=Mine),
        "borrowed": module_with("borrowed", Borrowed=Borrowed),
    }
    monkeypatch.setattr(catalogue.importlib, "import_module", lambda name: modules[name.rpartition(".")[2]])
    assert catalogue.class_of("mine") is Mine
    # The name that a class gives is the one of the corpus
    assert catalogue.class_of("my-corpus") is Renamed and (Renamed().name, Renamed().key) == ("My-Corpus", "my-corpus")
    for name in ("empty", "borrowed"):
        with pytest.raises(ImportError) as error:
            catalogue.class_of(name)
        assert str(error.value) == f"catalogue/{name}.py defines the class of one corpus, a `Corpus` whose name is {name} whatever its case: it has 0 of them"

    # The corpora are the ones of the modules, in the order of their names: a module whose name begins with an underscore is not one of a corpus
    listed = [types.SimpleNamespace(name=name) for name in ("my-corpus", "_shared", "mine")]
    monkeypatch.setattr(catalogue.pkgutil, "iter_modules", lambda path: listed)
    corpora = catalogue.corpora()
    assert list(corpora) == ["mine", "my-corpus"] and [type(corpus) for corpus in corpora.values()] == [Mine, Renamed]


def test_corpus_is_what_its_class_says():
    class Mine(registry.Corpus):
        subsets = ("one", "two")
        others = {"en": ("one_en", None)}

    corpus = Mine()
    assert (corpus.name, corpus.key, corpus.subsets, corpus.source, corpus.licence, corpus.converter) == ("Mine", "mine", ("one", "two"), None, None, None)
    assert repr(corpus) == "<corpus Mine>"
    assert corpus.languages() == ("fr", "en") and corpus.language_of("one_en") == "en" and corpus.in_languages(["en", "fr"]) == ("one_en", "one", "two")
    # It is not read from files: its class does not say how
    with pytest.raises(NotImplementedError, match="Mine is not read from files"):
        corpus.convert("somewhere")

    # A corpus that says nothing has no subset
    class Bare(registry.Corpus):
        pass

    assert (Bare().subsets, Bare().others, Bare().languages()) == ((None,), {}, ("fr",))
    # A dataset that has no class is given what it is made of, and at least its name
    other = registry.Corpus("Someone/Data", ["fr"], sources.Hub("Someone/Data"))
    assert (other.name, other.subsets, other.source.repository, other.converter) == ("Someone/Data", ("fr",), "Someone/Data", None)
    with pytest.raises(TypeError, match="is given its name"):
        registry.Corpus()

    # The same corpus from another source: the corpus of the catalogue is not changed
    elsewhere = other.with_source(sources.Hub("Someone/Data", "v1"))
    assert (elsewhere.name, elsewhere.subsets, elsewhere.source.revision, other.source.revision) == ("Someone/Data", ("fr",), "v1", None)


def test_corpus_says_the_language_of_its_subsets():
    """A corpus is in its language, French when its class does not say it, and has the same subsets in other ones."""
    class Mine(registry.Corpus):
        language = "es"
        subsets = ("one", "two", "three")
        others = {"en": ("one_en", None, "three_en"), "fr": (None, "two_fr", None)}

    corpus = Mine()
    assert corpus.languages() == ("es", "en", "fr")
    assert [corpus.language_of(subset) for subset in ("one", "three_en", "two_fr", "four", None)] == ["es", "en", "fr", None, None]
    # The subsets of languages, in the order that the languages are asked in: a language only has the subsets that it has
    assert corpus.in_languages(["fr", "es", "en", "de", "fr"]) == ("two_fr", "one", "two", "three", "one_en", "three_en")
    # What a subset of the corpus is in another of its languages: nothing in a language that does not have it
    assert [corpus.in_language("one", language) for language in ("en", "fr", "es", "de")] == ["one_en", None, None, None]
    assert (corpus.in_language("two", "fr"), corpus.in_language("three", "en"), corpus.in_language("one_en", "fr"), corpus.in_language("four", "en")) == ("two_fr", "three_en", None, None)

    # A corpus that has no subset has the only subset of each of its other languages
    class Alone(registry.Corpus):
        others = {"it": ("italian",)}

    alone = Alone()
    assert (alone.language, alone.languages(), alone.in_language(None, "it"), alone.language_of(None), alone.language_of("italian")) == ("fr", ("fr", "it"), "italian", "fr", "it")
    assert alone.in_languages(["it", "fr"]) == ("italian", None)

    # The subsets of another language are the ones of the corpus, one for one, and the language of the corpus is not another one
    for others in ({"en": ("one_en",)}, {"en": ("a", "b", "c", "d")}, {"en": ("a", "b", "c"), "es": ("d", "e", "f")}):
        with pytest.raises(ValueError) as error:
            type("Wrong", (Mine,), {"others": others})()
        assert str(error.value) == ("Wrong: `others` has the subsets of each other language than es, in the order of ('one', 'two', 'three'), "
                                    "with None for a subset that a language does not have")
    # A language is given by its code, in lower case, as the manifest of a corpus writes it
    for said, wrong in (({"language": "ES"}, "ES"), ({"language": "spanish"}, "spanish"), ({"others": {"EN": ("a", "b", "c"), "fr": ("d", "e", "f"), "f": ("g", "h", "i")}}, "EN, f")):
        with pytest.raises(ValueError) as error:
            type("Wrong", (Mine,), said)()
        assert str(error.value) == f"Wrong: a language is given by its ISO 639 code, in lower case, as fr, en or it: {wrong}"
    # A dataset that has no class does not say its language
    assert registry.Corpus("Someone/Data", (None,), sources.Hub("Someone/Data")).language is None and Mine.language == "es" and registry.Corpus.language == "fr"


def test_corpus_of_the_web_is_added_with_its_files():
    """The class of a corpus: the files of each subset, at their addresses, and what makes the corpus of them."""
    class MyData(registry.Corpus):
        source = sources.HubFiles("Someone/Data", "0123abc", {"fr": {"fr/train.json": "0" * 64}, "en": {}})
        licence = "cc-by-4.0"

        def convert(self, directory, subset=None):
            return directory, subset

    address = "https://huggingface.co/datasets/Someone/Data/resolve/0123abc/fr/train.json"
    corpus = MyData()
    # Its subsets are the ones of its files, and its files are converted by the corpus, under its licence
    assert (corpus.name, corpus.subsets, corpus.converter) == ("MyData", ("fr", "en"), "mydata")
    assert (corpus.source.kind, corpus.source.label, corpus.source.converter, corpus.source.licence) == ("web", "the web", "mydata", "cc-by-4.0")
    assert corpus.source.files == {"fr": {"fr/train.json": (address, "0" * 64)}, "en": {}}
    assert (corpus.source.repository, corpus.source.revision) == ("Someone/Data", "0123abc") and corpus.convert("somewhere", "fr") == ("somewhere", "fr")
    # The source that the class gives is the one of every corpus of the class: it is left as it is
    assert corpus.source is not MyData.source and (MyData.source.converter, MyData.source.licence) == (None, None)

    # The subsets that the class gives are the ones of the corpus, whatever its files
    class Other(MyData):
        subsets = ("fr",)

    assert (Other().subsets, Other().converter, Other().source.converter) == (("fr",), "other", "other")
    # A source that says what converts its files, and their licence, keeps them
    said = sources.Web({None: {}}, "deft2019", "etalab-2.0")
    assert (MyData(source=said).source.converter, MyData(source=said).source.converts, MyData(source=said).source.licence) == ("deft2019", None, "etalab-2.0")


def test_source_of_a_corpus_converts_with_the_corpus_itself():
    """Whether the catalogue has the corpus or not, and whatever the corpus of the catalogue that has its name."""
    class FRACCO(registry.Corpus):
        source = sources.Web({None: {}, "part": {}})

        def convert(self, directory, subset=None):
            return "mine", subset, os.path.isdir(directory)

    class Unknown(FRACCO):
        """A corpus that the catalogue does not have."""

    for described, name in ((FRACCO, "fracco"), (Unknown, "unknown")):
        corpus = described()
        assert corpus.source.fetch("part") == ("mine", "part", True) and (corpus.source.fetched, corpus.source.converter) == ("part", name)
        assert corpus.source.describe() == ({"type": "web", "converter": name, "files": {}}, None)
    # The source of the class converts nothing: it is the one of a corpus that does
    assert FRACCO.source.converts is None and FRACCO().source.converts.__self__.name == "FRACCO" and registry.CORPORA["fracco"].source.converts.__self__ is registry.CORPORA["fracco"]


def test_files_of_a_record_and_of_a_repository_have_their_addresses():
    """A file is given by its name and its SHA-256: its address is the one of a version that does not change."""
    record = sources.Zenodo(17284817, {"FRACCO.zip": "a" * 64})
    assert record.files == {None: {"FRACCO.zip": ("https://zenodo.org/records/17284817/files/FRACCO.zip?download=1", "a" * 64)}}
    assert (record.record, record.kind, record.converter, record.licence, record.reached) == (17284817, "web", None, None, sources.WEB)
    # The files of each subset of a corpus that has several
    by_subset = sources.Zenodo(8355629, {"distemist": {"FRASIMED.zip": "b" * 64}, "cantemist": {"FRASIMED.zip": "b" * 64, "more.txt": "c" * 64}})
    assert list(by_subset.files) == ["distemist", "cantemist"] and list(by_subset.files["cantemist"]) == ["FRASIMED.zip", "more.txt"]
    assert by_subset.files["distemist"]["FRASIMED.zip"] == ("https://zenodo.org/records/8355629/files/FRASIMED.zip?download=1", "b" * 64)

    repository = sources.HubFiles("HiTZ/MedExpQA", "78b5769", {"data/fr/train.jsonl": "d" * 64})
    assert repository.files == {None: {"data/fr/train.jsonl": ("https://huggingface.co/datasets/HiTZ/MedExpQA/resolve/78b5769/data/fr/train.jsonl", "d" * 64)}}
    assert isinstance(record, sources.Web) and isinstance(repository, sources.Web) and not isinstance(repository, sources.Hub)
    # The addresses of what is given by subset, or not
    assert sources.addressed({"a": "1", "b": "2"}, str.upper) == {None: {"a": ("A", "1"), "b": ("B", "2")}}
    assert sources.addressed({"one": {"a": "1"}, None: {}}, str.upper) == {"one": {"a": ("A", "1")}, None: {}}
    assert sources.addressed({}, str.upper) == {None: {}}
    with pytest.raises(ValueError, match="not some of them by their names and other ones by subset"):
        sources.addressed({"a": "1", "one": {"b": "2"}}, str.upper)


def test_files_are_converted_by_the_corpus_that_is_named(tmp_path):
    """The source of a corpus names the corpus of the catalogue that reads its files: an unknown name is said."""
    with pytest.raises(sources.SourceError, match="unknown is not the name of a corpus of the catalogue, which reads these files"):
        sources.convert("unknown", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="the directory of FRACCO has FRACCO/ann_txt_files/"):
        sources.convert("fracco", str(tmp_path))
    with pytest.raises(NotImplementedError, match="QUAERO is not read from files"):
        sources.convert("quaero", str(tmp_path))


def test_files_of_a_repository_of_github_are_the_ones_of_a_commit():
    source = sources.GitHub("someone/corpus", "0123abc4567890", {"data/train set.conll": "a" * 64, "LICENSE": "b" * 64})
    assert source.files == {None: {
        "data/train set.conll": ("https://raw.githubusercontent.com/someone/corpus/0123abc4567890/data/train%20set.conll", "a" * 64),
        "LICENSE": ("https://raw.githubusercontent.com/someone/corpus/0123abc4567890/LICENSE", "b" * 64),
    }}
    assert (source.repository, source.commit, source.kind, source.reached) == ("someone/corpus", "0123abc4567890", "web", sources.WEB) and isinstance(source, sources.Web)
    # The name of a file is written in its address as an address has it: the file keeps its name where it is downloaded
    assert sources.Zenodo(1, {"my corpus.zip": "c" * 64}).files[None] == {"my corpus.zip": ("https://zenodo.org/records/1/files/my%20corpus.zip?download=1", "c" * 64)}
    # Where a corpus is, as the catalogue shows it
    assert source.where == "GitHub, files of someone/corpus at the commit 0123abc" and sources.Zenodo(17284817, {}).where == "Zenodo, record 17284817"
    assert sources.HubFiles("HiTZ/MedExpQA", "78b57699763e00e3", {}).where == "HuggingFace Hub, files of HiTZ/MedExpQA at the commit 78b5769"
    assert sources.Hub("DrBenchmark/CAS").where == "HuggingFace Hub, DrBenchmark/CAS" and sources.Hub("Someone/Data", "v1").where == "HuggingFace Hub, Someone/Data at v1"
    assert sources.Web({}).where == "the web"


def test_corpus_says_how_it_is_obtained_and_where_it_is_described():
    class Mine(registry.Corpus):
        source = sources.Hub("Someone/Data")
        homepage = "https://example.org/mine"

    # A corpus that has a source is downloaded as it is, unless its class says that its conditions are to accept first
    assert (Mine().access, Mine().homepage, registry.Corpus.access, registry.Corpus.homepage) == ("open", "https://example.org/mine", None, None)
    assert type("Gated", (Mine,), {"access": base.CONDITIONS})().access == "conditions"
    # A corpus that has no source is prepared from files that are asked for
    assert type("Asked", (registry.Corpus,), {})().access == "request" == base.REQUEST and base.ACCESS == ("open", "conditions", "request")
    assert registry.Corpus("Someone/Data", (None,), sources.Hub("Someone/Data")).access == "open"
    for name, parents, access in (("Wrong", (Mine,), "request"), ("Wrong", (registry.Corpus,), "open"), ("Wrong", (registry.Corpus,), "conditions"), ("Wrong", (Mine,), "free")):
        with pytest.raises(ValueError) as error:
            type(name, parents, {"access": access})()
        assert str(error.value) == "Wrong: `access` is open or conditions for a corpus that has a source, and request for a corpus that has none, whose files are asked for"

    # What a corpus is: the first line of its module, after its name
    assert registry.CORPORA["fracco"].description == "clinical cases of oncology in French, annotated by hand with the entities of the ICD-O classification."
    assert registry.Corpus("Someone/Data", (None,), sources.Hub("Someone/Data")).description is None
    # A class whose module is not one that is loaded has no description
    assert type("Elsewhere", (registry.Corpus,), {"__module__": "a_module_that_is_not_loaded"})().description is None


def test_corpora_of_the_catalogue_have_their_page():
    """Each corpus says how it is obtained and has the page that the README of the repository gives it."""
    import re

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    datasets = readme[readme.index("\n## Datasets\n"):readme.index("\n## Documentation\n")]
    pages = {name.replace("-", "").lower(): page for name, page in re.findall(r"^\[([^\]]+)\]\(([^)]+)\)", datasets, re.M)}
    assert {name: corpus.homepage for name, corpus in registry.CORPORA.items()} == pages and all(page.startswith(("http://", "https://")) for page in pages.values())
    # DEFT-2019 is the one whose files are asked for
    assert {name for name, corpus in registry.CORPORA.items() if corpus.access != base.OPEN} == {"deft2019"} and registry.CORPORA["deft2019"].access == base.REQUEST
    assert all(corpus.description and corpus.description.endswith(".") for corpus in registry.CORPORA.values())
