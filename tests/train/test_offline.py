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
        "It is not a corpus of the benchmark: import it from your files with `python -m drbenchmark.corpus.cli import --name mycorpus ...`."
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
