"""Tests of what a run says when its corpus or its model cannot be read.

`load_from_disk` and `from_pretrained` only say that they do not find a directory: the run
has to say which command saves the corpus and the copy of the model.
"""

import argparse
import json
import logging

import pytest

import synthetic
from helpers import REPO, Task, run_command, write_manifest_of_a_copy

MODELS_COMMAND = "`python -m drbenchmark.model.cli download Some-Org/Some-Model`"
HUB = "on a machine that has access to the HuggingFace Hub"


@pytest.fixture
def arguments(tmp_path):
    """The arguments of a run in offline mode, whose model is given by its name on the Hub."""
    def arguments(**changes):
        values = {
            "offline": True, "dataset": "DrBenchmark/CAS", "subset": "pos", "data_dir": f"{tmp_path}/corpora",
            # `arguments.parse_args` writes the directory of the copy of the model, and keeps its name
            "model": "Some-Org/Some-Model", "model_name": str(tmp_path / "models" / "Some-Org" / "Some-Model"), "hub_model_name": "Some-Org/Some-Model",
        }
        return argparse.Namespace(**{**values, **changes})

    return arguments


@pytest.fixture
def saved_corpus(tmp_path):
    synthetic.save(synthetic.dataset_of("cas", "pos"), tmp_path / "corpora", "cas", "pos")


@pytest.fixture
def saved_model(tmp_path, monkeypatch):
    """The copy of the model, as `python -m drbenchmark.model.cli download` saves it: its directory, where the copies are."""
    from drbenchmark import paths

    monkeypatch.setattr(paths, "PRETRAINED_DIR", str(tmp_path / "models"))
    copy = tmp_path / "models" / "Some-Org" / "Some-Model"
    copy.mkdir(parents=True)
    (copy / "config.json").write_text("{}")
    (copy / "model.safetensors").write_bytes(b"0" * 100)
    write_manifest_of_a_copy(copy, "Some-Org/Some-Model")
    return copy


def message_of(trainer, *args):
    with pytest.raises(SystemExit) as stopped:
        trainer.check_copies(*args)
    # A text, which Python writes on the standard error before it exits with the code 1
    assert isinstance(stopped.value.code, str)
    return stopped.value.code


def test_nothing_is_said_when_the_copies_exist(trainer, arguments, saved_corpus, saved_model):
    assert trainer.check_copies(arguments()) is None


def test_missing_corpus(trainer, arguments, saved_model, tmp_path):
    assert message_of(trainer, arguments()) == (
        f"The corpus DrBenchmark/CAS (subset pos) is not in {tmp_path}/corpora/cas/pos, where it is read.\n"
        f"Save it with `python -m drbenchmark.corpus.cli download CAS`, {HUB}.\n"
        "\n"
        f"To download the corpus instead, give `--offline false` or set `offline: False` in {REPO / 'config.yaml'}."
    )


def test_model_alone_is_looked_at_for_a_run_that_does_not_read_its_corpus(trainer, arguments, saved_model, tmp_path):
    """A computed run that is asked again with what it kept of its training reads its model, and not its corpus: the corpus that is missing is not what stops it."""
    assert message_of(trainer, arguments()).startswith("The corpus DrBenchmark/CAS (subset pos) is not in ")
    assert trainer.check_copies(arguments(), of_the_corpus=False) is None and trainer.check_copies(arguments(), "DrBenchmark/CAS", of_the_corpus=False) is None
    # The model that is missing still is
    (tmp_path / "models" / "Some-Org" / "Some-Model" / "model.safetensors").unlink()
    with pytest.raises(SystemExit) as stopped:
        trainer.check_copies(arguments(), of_the_corpus=False)
    assert "The corpus" not in stopped.value.code and "Some-Org/Some-Model" in stopped.value.code


def test_corpus_that_is_half_saved_is_missing(trainer, arguments, saved_model, tmp_path):
    """A corpus is saved when it has its manifest, which is written last: a directory is not enough."""
    (tmp_path / "corpora" / "cas" / "pos" / "dataset").mkdir(parents=True)
    assert message_of(trainer, arguments()).startswith("The corpus DrBenchmark/CAS (subset pos) is not in ")


def test_missing_corpus_without_subset(trainer, arguments, saved_model, tmp_path):
    message = message_of(trainer, arguments(dataset="DrBenchmark/DiaMED", subset=None))
    assert message.startswith(f"The corpus DrBenchmark/DiaMED is not in {tmp_path}/corpora/diamed/default, where it is read.\n"
                              "Save it with `python -m drbenchmark.corpus.cli download DiaMED`, ")


def test_corpus_of_the_hub_is_downloaded_with_the_network(trainer, arguments, saved_model):
    """Nothing is said: the corpus is read from the HuggingFace Hub and saved, and the model is read from the Hub."""
    assert trainer.check_copies(arguments(offline=False)) is None
    assert trainer.check_copies(arguments(offline=False, model_name="Some-Org/Some-Model")) is None


def test_missing_model(trainer, arguments, saved_corpus, tmp_path):
    assert message_of(trainer, arguments()) == (
        f"The model Some-Org/Some-Model is not a directory, and its copy is not in {tmp_path}/models/Some-Org/Some-Model, "
        "where it is read in offline mode.\n"
        f"Save it with {MODELS_COMMAND}, {HUB}.\n"
        "\n"
        f"To download the model instead, give `--offline false` or set `offline: False` in {REPO / 'config.yaml'}."
    )


def test_directory_without_a_model_is_not_the_copy_of_one(trainer, arguments, saved_corpus, tmp_path):
    """What a download that was interrupted may have left, or the directory of an organisation: `from_pretrained` would fail on it."""
    (tmp_path / "models" / "Some-Org" / "Some-Model").mkdir(parents=True)
    assert message_of(trainer, arguments()).startswith("The model Some-Org/Some-Model is not a directory, and its copy is not in ")


def test_copy_of_a_model_that_lost_a_file(trainer, arguments, saved_corpus, saved_model):
    """It is said before anything is loaded, with or without the network: a copy is read whenever it is there, the Hub is not asked instead."""
    (saved_model / "model.safetensors").write_bytes(b"0" * 60)
    for offline in (True, False):
        assert message_of(trainer, arguments(offline=offline)) == (
            f"The copy of Some-Org/Some-Model in {saved_model} is damaged: model.safetensors has 60 bytes instead of 100.\n"
            f"{MODELS_COMMAND} saves it again, {HUB}."
        )


def test_copy_that_lost_a_file_and_is_given_by_its_path(trainer, arguments, saved_corpus, saved_model, tmp_path, monkeypatch):
    """The command only saves the copy of a model in its place, not in a directory that was given: the message does not say that it saves this one again.

    The command that it gives saves the commit that the copy was: the runs of the model read the same files before and after.
    """
    from drbenchmark import paths

    monkeypatch.setattr(paths, "PRETRAINED_DIR", str(tmp_path / "copies"))
    (saved_model / "model.safetensors").write_bytes(b"0" * 60)
    for offline in (True, False):
        assert message_of(trainer, arguments(offline=offline)) == (
            f"The copy of Some-Org/Some-Model in {saved_model} is damaged: model.safetensors has 60 bytes instead of 100.\n"
            f"`download` saves the copy of Some-Org/Some-Model in {tmp_path}/copies/Some-Org/Some-Model, not in this directory: carry the copy again from where it was saved, "
            f"or save one with {MODELS_COMMAND[:-1]} --revision 0123456789abcdef0123456789abcdef01234567`, {HUB}, and give the model by its name."
        )


def test_copy_whose_manifest_cannot_be_read_and_is_given_by_its_path(trainer, arguments, saved_corpus, saved_model, tmp_path, monkeypatch):
    """Nothing says which model the directory is the copy of: the run stops, instead of being the run of a model named by this path.

    It may also be a model of one's own that has a file of this name: the message says what to do of both.
    """
    from drbenchmark import paths
    from drbenchmark.model import store

    monkeypatch.setattr(paths, "PRETRAINED_DIR", str(tmp_path / "copies"))
    (saved_model / "model.json").write_text('{"format": 1, "name": "Some-Org/So')
    model = store.resolve(str(saved_model))
    assert model.hub_name is None
    for offline in (True, False):
        assert message_of(trainer, arguments(offline=offline, model=model.name, model_name=model.location, hub_model_name=None)) == (
            f"{saved_model} has a file model.json that cannot be read: it is taken for the manifest of the copy of a model, and nothing says which model it is.\n"
            f"If this directory is the copy of a model, carry it again from where it was saved, or save one with `python -m drbenchmark.model.cli download <model>`, {HUB}, "
            "and give the model by its name. If it is a model of your own, give this file another name."
        )


def test_copy_of_a_model_that_an_earlier_version_saved(trainer, arguments, saved_corpus, saved_model, caplog):
    """The run is computed: it says once what its copy may not be, and the command that saves the files of the Hub."""
    (saved_model / "model.json").write_text(json.dumps({"name": "Some-Org/Some-Model", "revision": None, "saved": None}))
    with caplog.at_level(logging.WARNING):
        assert trainer.check_copies(arguments()) is None
    assert caplog.messages == [
        f"The copy of Some-Org/Some-Model in {saved_model} was saved by an earlier version of the toolkit: it may not be the files that the HuggingFace Hub "
        f"has for this model (see docs/model.md). `python -m drbenchmark.model.cli download Some-Org/Some-Model --force` saves it again, {HUB}."
    ]
    # Nothing is said of a copy that is whole, nor of a model that was put there by hand
    caplog.clear()
    write_manifest_of_a_copy(saved_model, "Some-Org/Some-Model")
    with caplog.at_level(logging.WARNING):
        assert trainer.check_copies(arguments()) is None
        (saved_model / "model.json").unlink()
        assert trainer.check_copies(arguments()) is None
    assert caplog.messages == []


INSTALL = "`pip install -U -r requirements.txt` installs the last versions that the benchmark allows."
# The file of a tokenizer as a later version of the library `tokenizers` would write it: with a kind of model that this one does not know
LATER_TOKENIZER = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None, "pre_tokenizer": None,
                   "post_processor": None, "decoder": None, "model": {"type": "FutureModel", "vocab": {}}}


@pytest.fixture
def configured(saved_model):
    """The copy of the model with another configuration: whole, with the manifest of its files, or as a model that was put there by hand."""
    def configured(config, manifest=True, tokenizer=None):
        (saved_model / "config.json").write_text(config if isinstance(config, str) else json.dumps(config))
        (saved_model / "model.json").unlink(missing_ok=True)
        (saved_model / "tokenizer.json").unlink(missing_ok=True)
        if tokenizer is not None:
            (saved_model / "tokenizer.json").write_text(tokenizer if isinstance(tokenizer, str) else json.dumps(tokenizer))
        if manifest:
            write_manifest_of_a_copy(saved_model, "Some-Org/Some-Model")

    return configured


def test_model_whose_architecture_the_installed_library_does_not_know(trainer, arguments, saved_corpus, saved_model, configured, tmp_path):
    """ModernBERT with a version of transformers before 4.48: the run says so, in place of the error of the tokenizer, which does not."""
    import transformers

    from drbenchmark.model import store

    configured({"model_type": "futurebert", "transformers_version": "9.9.0"})
    expected = (
        f"The model Some-Org/Some-Model is a `futurebert` model, an architecture that the version of transformers which is installed, "
        f"{transformers.__version__}, does not know: its files were written by transformers 9.9.0.\n{INSTALL}"
    )
    for offline in (True, False):
        assert message_of(trainer, arguments(offline=offline)) == expected
    # A tool stops in the same way
    with pytest.raises(SystemExit) as stopped:
        store.local_model("Some-Org/Some-Model", offline=True)
    assert stopped.value.code == expected
    # A model that was put there by hand, or one that is given by its path, is looked at too: nothing says which version wrote it
    configured({"model_type": "futurebert"}, manifest=False)
    assert message_of(trainer, arguments()) == expected.replace(": its files were written by transformers 9.9.0", "")
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "config.json").write_text(json.dumps({"model_type": "futurebert"}))
    assert store.too_recent(store.resolve(str(mine))).startswith(f"The model {mine} is a `futurebert` model, ")

    # An architecture that the library knows, and a configuration that says nothing
    for config in ({"model_type": "bert"}, {}, {"model_type": 3}, [], "{not json"):
        configured(config)
        assert trainer.check_copies(arguments()) is None, config
    # A model that has the code of its own classes is not of an architecture of the library: this code says what it is
    configured({"model_type": "futurebert", "auto_map": {"AutoConfig": "configuration_futurebert.FutureBertConfig"}})
    assert store.too_recent(store.resolve("Some-Org/Some-Model")) is None
    # A model that is read from the Hub has no file to look at
    assert store.too_recent(store.Model("Another-Org/Model", "Another-Org/Model", "Another-Org/Model")) is None


def test_model_whose_tokenizer_the_installed_library_cannot_read(trainer, arguments, saved_corpus, saved_model, configured):
    """A tokenizer.json that a later version of tokenizers wrote, as the one of doctolib-lab/doctobert-fr-base for tokenizers 0.19: the run says so."""
    import tokenizers

    from drbenchmark.model import store

    configured({"model_type": "roberta", "transformers_version": "9.9.0"}, tokenizer=LATER_TOKENIZER)
    expected = (f"The tokenizer of the model Some-Org/Some-Model cannot be read by the version of tokenizers which is installed, {tokenizers.__version__}: "
                f"its files were written by transformers 9.9.0.\n{INSTALL}")
    assert message_of(trainer, arguments()) == expected
    # The version that wrote the files is only said when it is a later one: EuroBERT has the configuration of a version before the first one of the benchmark
    for written in ("4.0.0.dev0", "not a version", 4):
        configured({"model_type": "roberta", "transformers_version": written}, tokenizer=LATER_TOKENIZER)
        assert message_of(trainer, arguments()) == expected.replace(": its files were written by transformers 9.9.0", "")
    configured({"model_type": "roberta", "transformers_version": "9.9.0"}, tokenizer=LATER_TOKENIZER)
    with pytest.raises(SystemExit) as stopped:
        store.local_model("Some-Org/Some-Model", offline=True)
    assert stopped.value.code == expected
    # The architecture is said first, when the library knows neither
    configured({"model_type": "futurebert"}, tokenizer=LATER_TOKENIZER)
    assert message_of(trainer, arguments()).startswith("The model Some-Org/Some-Model is a `futurebert` model, ")

    # A tokenizer that the library reads, and files that are wrong in another way: the load says what is wrong with them
    read = {**LATER_TOKENIZER, "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "vocab": {"[UNK]": 0}}}
    for tokenizer in (read, json.dumps(read)[:60], "{}", "not json", None):
        configured({"model_type": "roberta"}, tokenizer=tokenizer)
        assert trainer.check_copies(arguments()) is None, tokenizer


@pytest.fixture
def names(tmp_path, monkeypatch):
    """A `config.yaml` that names the models whose own code may be executed: the ones that are given."""
    from drbenchmark import paths

    def names(*models, written=None):
        config = tmp_path / "config.yaml"
        listed = "trust_remote_code:\n" + "".join(f"  - {model}\n" for model in models) if models else ""
        config.write_text("offline: True\n" + (listed if written is None else written))
        monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
        return config

    return names


OWN_CLASSES = {"AutoConfig": "configuration_own.OwnConfig", "AutoModelForTokenClassification": "modeling_own.OwnForTokenClassification"}


def test_model_that_has_the_code_of_its_own_classes(trainer, arguments, saved_corpus, saved_model, configured, names):
    """EuroBERT before transformers 5: loading it executes the code of its repository. A run only does for the models that config.yaml names."""
    from drbenchmark.model import store

    model = store.Model("Some-Org/Some-Model", str(saved_model), "Some-Org/Some-Model")
    for file in ("configuration_own.py", "modeling_own.py"):
        (saved_model / file).write_text("# The classes of the model\n")
    configured({"model_type": "own", "auto_map": OWN_CLASSES})
    assert store.own_code(str(saved_model)) == ["configuration_own.py", "modeling_own.py"]

    # Not named: the run stops before the library asks whether to execute the code, which would wait for an answer
    config = names()
    not_named = (
        f"The model Some-Org/Some-Model has the code of its own classes, configuration_own.py and modeling_own.py in {saved_model}: "
        "they are not classes of transformers, and loading the model executes this code.\n"
        f"The code of a model is only executed when {config} names the model. Read these files, then add the model there:\n\n"
        "trust_remote_code:\n  - Some-Org/Some-Model"
    )
    assert message_of(trainer, arguments()) == not_named and store.code_options(model) == {"trust_remote_code": False}
    names("Another-Org/Model")
    assert message_of(trainer, arguments()) == not_named
    # Named: the run goes on, and the library is told to execute the code
    names("Another-Org/Model", "Some-Org/Some-Model")
    assert trainer.check_copies(arguments()) is None and store.code_options(model) == {"trust_remote_code": True}
    assert trainer.code_options(arguments()) == {"trust_remote_code": True}
    for written in ("trust_remote_code: Some-Org/Some-Model\n", "trust_remote_code: [Some-Org/Some-Model, 3]\n"):
        names(written=written)
        assert store.trusted_code() == ["Some-Org/Some-Model"] and trainer.check_copies(arguments()) is None
    # What is not a list of names names no model, and so does a file that is not there or cannot be read
    for written in ("trust_remote_code: true\n", "trust_remote_code:\n", "trust_remote_code: {Some-Org/Some-Model: yes}\n", "- a\n- list\n", "{not yaml"):
        config = names(written=written)
        assert store.trusted_code() == [] and message_of(trainer, arguments()).startswith("The model Some-Org/Some-Model has the code of its own classes, "), written
    config.unlink()
    assert store.trusted_code() == [] and store.code_options(model) == {"trust_remote_code": False}


def test_code_of_a_copy_is_the_one_that_was_saved(trainer, arguments, saved_corpus, saved_model, configured, names):
    """The code that a run executes is the one of the copy, with the digests of its manifest: what could be read when the model was named."""
    from drbenchmark.model import store

    model = store.Model("Some-Org/Some-Model", str(saved_model), "Some-Org/Some-Model")
    for file in ("configuration_own.py", "modeling_own.py"):
        (saved_model / file).write_text("# The classes of the model\n")
    configured({"model_type": "own", "auto_map": OWN_CLASSES})
    names("Some-Org/Some-Model")
    assert trainer.check_copies(arguments()) is None

    # Another content of the same size: the copy is not damaged for a run, which only looks at the sizes
    (saved_model / "modeling_own.py").write_text("# The classes of THE model\n")
    assert store.state_of(str(saved_model))[0] == store.WHOLE
    again = f"`python -m drbenchmark.model.cli download Some-Org/Some-Model --force --revision {'0123456789abcdef' * 2}01234567` saves it again, {HUB}."
    assert message_of(trainer, arguments()) == (
        f"The code of the copy of Some-Org/Some-Model in {saved_model} is not the one that was saved: modeling_own.py changed. A run does not execute it.\n{again}")
    assert store.code_options(model) == {"trust_remote_code": False}
    # A file of code that was added, in a directory too: the code of the model may import it
    (saved_model / "modeling_own.py").write_text("# The classes of the model\n")
    (saved_model / "more").mkdir()
    (saved_model / "more" / "layers.py").write_text("")
    assert message_of(trainer, arguments()) == (
        f"The code of the copy of Some-Org/Some-Model in {saved_model} is not the one that was saved: more/layers.py was added. A run does not execute it.\n{again}")
    (saved_model / "more" / "layers.py").unlink()
    assert trainer.check_copies(arguments()) is None

    # A model that was put there by hand has no digests: it is the directory of whoever put it there
    (saved_model / "model.json").unlink()
    (saved_model / "modeling_own.py").write_text("# Other classes\n")
    assert trainer.check_copies(arguments()) is None and store.code_options(model) == {"trust_remote_code": True}


def test_code_that_is_not_in_the_directory_of_a_model_is_not_executed(trainer, arguments, saved_corpus, saved_model, configured, names):
    """What the library would download when the model is loaded: the code of another repository, or the one of a model that has no copy."""
    from drbenchmark.model import store

    config = names("Some-Org/Some-Model")
    configured({"model_type": "own", "auto_map": {"AutoConfig": "configuration_own.OwnConfig", "AutoModel": "Other-Org/Other--modeling_other.OtherModel"}})
    assert message_of(trainer, arguments()) == (
        f"The model Some-Org/Some-Model names code of another repository for its classes (Other-Org/Other--modeling_other.OtherModel, in {saved_model / 'config.json'}): "
        "the library would download this code to execute it, which a run does not do.")
    # Named, and read from the Hub: the code would be the one that its repository has that day
    online = arguments(offline=False, model_name="Some-Org/Some-Model")
    shutil_copy = saved_model.rename(saved_model.with_name("Moved"))
    assert message_of(trainer, online) == (
        f"{config} names Some-Org/Some-Model among the models whose own code may be executed (`trust_remote_code`): this code is only executed "
        f"from the copy of the model, which is saved at one commit.\n`python -m drbenchmark.model.cli download Some-Org/Some-Model` saves it, {HUB}.")
    assert store.code_options(store.Model("Some-Org/Some-Model", "Some-Org/Some-Model", "Some-Org/Some-Model")) == {"trust_remote_code": False}
    # Another model that is read from the Hub is loaded as before: the library is told not to execute code, and does not ask
    assert trainer.check_copies(arguments(offline=False, model="Another-Org/Model", model_name="Another-Org/Model", hub_model_name="Another-Org/Model")) is None
    assert shutil_copy.name == "Moved"


def test_model_without_code_of_its_own_is_loaded_as_before(trainer, arguments, saved_corpus, saved_model, configured, names):
    """The models of the paper have the classes of the library: nothing is executed for them, named or not."""
    from drbenchmark.model import store

    model = store.Model("Some-Org/Some-Model", str(saved_model), "Some-Org/Some-Model")
    for listed in ((), ("Some-Org/Some-Model",)):
        names(*listed)
        for config in ({"model_type": "bert"}, {"model_type": "bert", "auto_map": None}, {"model_type": "bert", "auto_map": {}}, {}, "{not json"):
            configured(config)
            assert store.own_code(str(saved_model)) == [] and trainer.check_copies(arguments()) is None
            assert store.code_options(model) == {"trust_remote_code": False}


def test_missing_corpus_and_model(trainer, arguments):
    message = message_of(trainer, arguments())
    assert "`python -m drbenchmark.corpus.cli download CAS`" in message and MODELS_COMMAND in message
    assert "To download the corpus and the model instead, give `--offline false`" in message


def test_model_given_by_a_path_is_not_looked_for_in_the_copies(trainer, arguments, saved_corpus, tmp_path):
    """`arguments.parse_args` only keeps the name on the Hub of a model that is not a path which exists."""
    assert trainer.check_copies(arguments(model=str(tmp_path), model_name=str(tmp_path), hub_model_name=None)) is None


@pytest.mark.parametrize("offline", [True, False])
def test_missing_corpus_which_is_not_on_the_hub(offline, trainer, arguments, saved_model, tmp_path):
    """DEFT-2019 is prepared from the files of its distribution: the network does not give it."""
    message = message_of(trainer, arguments(dataset="DrBenchmark/DEFT2019", subset=None, offline=offline))
    assert message == (
        f"The corpus DrBenchmark/DEFT2019 is not in {tmp_path}/corpora/deft2019/default, where it is read.\n"
        "It is not on the HuggingFace Hub: prepare it from the files of its distribution with "
        "`python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory>` (see the README of its recipe)."
    )


@pytest.mark.parametrize("offline", [True, False])
def test_missing_corpus_of_one_s_own(offline, trainer, arguments, saved_model, tmp_path):
    """A corpus that is imported from files has a name that is not the one of a repository of the Hub."""
    message = message_of(trainer, arguments(dataset="mycorpus", subset=None, offline=offline))
    assert message == (
        f"The corpus mycorpus is not in {tmp_path}/corpora/mycorpus/default, where it is read.\n"
        "It is not a corpus of the catalogue: import it from your files with `python -m drbenchmark.corpus.cli import --name mycorpus ...`."
    )


def test_missing_dataset_of_the_hub_that_is_not_of_the_benchmark(trainer, arguments, saved_model, tmp_path):
    """It is saved by the name of its repository, in a directory that has its organisation: it is not the corpus of the benchmark."""
    message = message_of(trainer, arguments(dataset="Someone/CAS", subset="pos"))
    assert message.startswith(
        f"The corpus Someone/CAS (subset pos) is not in {tmp_path}/corpora/someone__cas/pos, where it is read.\n"
        f"Save it with `python -m drbenchmark.corpus.cli download Someone/CAS --subset pos`, {HUB}.\n")
    assert trainer.check_copies(arguments(dataset="Someone/CAS", offline=False)) is None


def test_corpus_of_the_script_is_the_one_that_is_looked_for(trainer, arguments, saved_corpus, saved_model):
    """A script gives its dataset to the training: it is the one that is read."""
    assert trainer.check_copies(arguments(), "DrBenchmark/CAS") is None
    assert message_of(trainer, arguments(), "DrBenchmark/ESSAI").startswith("The corpus DrBenchmark/ESSAI (subset pos) is not in ")


@pytest.mark.e2e
def test_recipe_says_that_the_architecture_of_its_model_is_not_known(tmp_path):
    """The script of a task, as the command that trains starts it: it stops before it loads the tokenizer, with what to install and without the trace of an error."""
    import transformers

    synthetic.save(synthetic.dataset_of("cas", "pos"), tmp_path / "corpora", "cas", "pos")
    model = tmp_path / "future"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "futurebert", "transformers_version": "9.9.0"}))
    options = ["--offline", "true", "--seed", "0", "--data_dir", f"{tmp_path}/corpora/", "--run_dir", f"{tmp_path}/runs/", "--output_dir", f"{tmp_path}/kept/"]
    completed = run_command(Task("cas-pos").command(model) + options, cwd=tmp_path)

    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr.splitlines()[-2:] == [
        f"The model {model} is a `futurebert` model, an architecture that the version of transformers which is installed, "
        f"{transformers.__version__}, does not know: its files were written by transformers 9.9.0.",
        INSTALL,
    ]
    assert not list((tmp_path / "runs").glob("*.json"))


@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["cas-pos", "frenchmedmcqa-mcqa", "deft2019-ner"])
def test_recipe_stops_with_what_to_do(task_name, tmp_path):
    """Every training script checks the copies before it loads anything, the one that has a task of its own too."""
    task = Task(task_name)
    options = ["--offline", "true", "--seed", "0", "--data_dir", f"{tmp_path}/corpora/", "--run_dir", f"{tmp_path}/"]
    completed = run_command(task.command("Some-Org/Some-Model") + options, cwd=tmp_path)

    assert completed.returncode == 1
    assert "Traceback" not in completed.stderr
    subset = task.subset or "default"
    assert f"The corpus {task.config['dataset']}" in completed.stderr
    assert f"is not in {tmp_path}/corpora/{task.recipe}/{subset}, where it is read." in completed.stderr
    if task_name == "deft2019-ner":
        assert "`python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory>`" in completed.stderr
        assert "To download the model instead" in completed.stderr
    else:
        assert f"`python -m drbenchmark.corpus.cli download {task.config['dataset'].split('/')[1]}`" in completed.stderr
        assert "To download the corpus and the model instead" in completed.stderr
    # `models/pretrained/` at the root of the repository, where the models are saved under their names
    assert f"its copy is not in {REPO / 'models' / 'pretrained' / 'Some-Org' / 'Some-Model'}, where" in completed.stderr
    assert MODELS_COMMAND in completed.stderr
    assert not (tmp_path / "corpora").exists() and list(tmp_path.glob("*.json")) == []
