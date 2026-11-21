"""Tests of what a run says when its corpus or its model cannot be read.

`load_from_disk` and `from_pretrained` only say that they do not find a directory: the run
has to say which command saves the corpus and the copy of the model.
"""

import argparse

import pytest

import synthetic
from helpers import REPO, Task, run_command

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
def saved_model(tmp_path):
    (tmp_path / "models" / "Some-Org" / "Some-Model").mkdir(parents=True)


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
