"""Tests of the benchmark from Python: `from drbenchmark import train, predict, load_corpus`."""

import os
import shutil
import subprocess
import sys

import pytest

import synthetic
from helpers import RECIPES, REPO, copy_package, read_json, use_repository

from drbenchmark import api, load_corpus, predict, train
from drbenchmark.corpus import store as corpus_store


def test_package_has_the_three_functions():
    assert callable(train) and callable(predict) and callable(load_corpus)
    # `train` and `predict` are also the packages that have the commands and what they use
    assert train.__name__ == "drbenchmark.train" and predict.__name__ == "drbenchmark.predict"
    assert callable(predict.load) and callable(predict.list_runs)
    import drbenchmark.predict.cli
    import drbenchmark.train.cli

    assert drbenchmark.train is train and drbenchmark.predict is predict
    assert callable(drbenchmark.train.cli.main) and callable(drbenchmark.predict.cli.main)
    assert drbenchmark.__version__ == "0.1.0"


def test_importing_the_package_loads_nothing_that_trains():
    """A program that only reads a corpus, or the runs, does not wait for the libraries that train."""
    code = "from drbenchmark import train, predict, load_corpus; import sys; print([name for name in ('torch', 'transformers', 'datasets', 'numpy') if name in sys.modules])"
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.strip() == "[]"


def test_what_cannot_be_trained_is_said():
    with pytest.raises(ValueError, match="nothing-pos is not a task of the benchmark. Its tasks are: cas-cls, cas-ner_neg, "):
        train("nothing-pos", "a/model")
    with pytest.raises(TypeError) as error:
        train("cas-pos", "a/model", epoch=2, lr=0.1)
    assert str(error.value).startswith("epoch, lr: not an option of a run. The options of a run are: ")
    assert all(name in str(error.value) for name in ("epochs", "learning_rate", "offline", "devices", "keep_model", "run_dir"))
    # A task in another language is one when its corpus has this language
    with pytest.raises(ValueError, match="^e3c-ner_clinical@de is not a task of the benchmark. Its tasks are: cas-cls, .* as e3c-ner_clinical@en: e3c-ner_clinical is in fr, eu, en, it, es$"):
        train("e3c-ner_clinical@de", "a/model")
    with pytest.raises(ValueError, match="`--devices 2`: a run uses several GPUs with `--strategy ddp`"):
        train("e3c-ner_clinical@en", "a/model", devices=2)
    # What says which run it is is given by the arguments of the function
    assert not {"config", "model_name", "seed"} & set(api.options_of_a_run())
    with pytest.raises(ValueError, match="`--devices 2`: a run uses several GPUs with `--strategy ddp`"):
        train("cas-pos", "a/model", devices=2)
    # A method that is not one of the architecture of the model
    with pytest.raises(ValueError, match="`zero_shot` is not a method of a/model, which is an encoder: the methods of an encoder are full_finetuning."):
        train("cas-pos", "a/model", method="zero_shot")
    # A decoder is asked a prompt of its task: a prompt that the task does not have is refused before the run is started
    with pytest.raises(ValueError, match="^`another` is neither a prompt of .*recipes/fr/cas/prompts/cls.yaml, which has `default`, nor a file of prompts.$"):
        train("cas-cls", "a/model", architecture="decoder", prompt="another")
    with pytest.raises(ValueError, match="^`--prompt default`: a prompt is what a decoder is asked, and a/model is an encoder.$"):
        train("cas-cls", "a/model", prompt="default")
    assert {"architecture", "method", "prompt"} <= set(api.options_of_a_run())
    # An option that takes several values is given them one by one: the tasks that the model of the run is also tested on
    with pytest.raises(ValueError, match="^`test`: essai-poz, nothing: not a task of the benchmark. Its tasks are: cas-cls, "):
        train("cas-pos", "a/model", test=["essai-pos", "essai-poz", "nothing"])
    with pytest.raises(ValueError, match="^`test`: cas-cls is not a task of the kind of cas-pos."):
        train("cas-pos", "a/model", test=("essai-pos", "cas-cls"))
    # Before the run is started: it would train its model, then fail on a test set without examples
    with pytest.raises(ValueError, match="`max_test_samples` must be a whole number, at least 1, got -1: "):
        train("cas-pos", "a/model", max_test_samples=-1)


def test_option_is_still_read_under_its_earlier_name(monkeypatch, capsys):
    """`fewshot=...`, as `train_ratio` was named: it is an option of a run, which is refused as `train_ratio` is."""
    from drbenchmark.train import arguments

    monkeypatch.setattr(arguments, "_SAID", set())
    assert "train_ratio" in api.options_of_a_run() and "fewshot" not in api.options_of_a_run()
    with pytest.raises(ValueError, match="`train_ratio` must be a number above 0 and at most 1, got 2.0: "):
        train("cas-pos", "a/model", fewshot=2)
    assert capsys.readouterr().err == "`fewshot`, in the options of the run, is now named `train_ratio`: it is still read under its earlier name.\n"
    with pytest.raises(ValueError, match="`fewshot`, in the options of the run, is the earlier name of `train_ratio`: both are given, keep `train_ratio`."):
        train("cas-pos", "a/model", fewshot=0.5, train_ratio=0.25)


def test_texts_are_given_to_the_model_that_is_loaded(monkeypatch):
    """One text for an example, or the texts of an example for a task that reads several: the model of the run of a seed, when one is given."""
    from drbenchmark.predict import predictor

    asked = []

    class Loaded:
        def example(self, *texts, words=False):
            return {"texts": texts, "words": words}

        def predict(self, examples):
            return [(len(example["texts"]), example["words"]) for example in examples]

    monkeypatch.setattr(predictor, "load", lambda task, model, seed=None: asked.append((task, model, seed)) or Loaded())
    assert predict("clister-regr", "a/model", [("first sentence", "second sentence"), "alone"], seed=3, words=True) == [(2, True), (1, True)]
    assert predict("cas-pos", "a/model", ["a sentence"]) == [(1, False)]
    assert asked == [("clister-regr", "a/model", 3), ("cas-pos", "a/model", None)]


@pytest.fixture
def repository(tmp_path, monkeypatch, synthetic_data):
    """A copy of the repository with the recipe of CAS and the synthetic corpora: the package that is imported reads and writes there."""
    root = tmp_path / "repository"
    recipe = root / "recipes" / "fr" / "cas"
    recipe.mkdir(parents=True)
    copy_package(root)
    shutil.copy(REPO / "config.yaml", root)
    for name in ("scripts", "yaml"):
        shutil.copytree(RECIPES / "cas" / name, recipe / name, ignore=shutil.ignore_patterns("__pycache__"))
    os.symlink(synthetic_data, root / "corpora")
    use_repository(monkeypatch, root)
    return root


def test_corpus_is_read_where_it_is_saved(repository):
    corpus = load_corpus("CAS", "pos")
    assert {split: len(corpus[split]) for split in corpus} == synthetic.SPLIT_SIZES
    assert corpus["train"].features["pos_tags"].feature.names == synthetic.POS_TAGS
    assert list(load_corpus("DrBenchmark/CAS", "cls")["test"]) == list(synthetic.dataset_of("cas", "cls")["test"])

    # Without a value, the network is used as `config.yaml` says: not at all, in the repository
    assert read_config(repository)["offline"] is True
    with pytest.raises(corpus_store.CorpusError, match="The corpus mycorpus is not in .*, where it is read"):
        load_corpus("mycorpus")
    asked = []
    original = corpus_store.load

    def load(corpus, subset=None, root=None, offline=False):
        asked.append(offline)
        return original(corpus, subset, root, offline)

    corpus_store.load, restore = load, corpus_store.load
    try:
        load_corpus("CAS", "pos")
        load_corpus("CAS", "pos", offline=False)
        (repository / "config.yaml").write_text("offline: False\nmax_position_embeddings: 512\n")
        load_corpus("CAS", "pos")
    finally:
        corpus_store.load = restore
    assert asked == [True, False, False]


def read_config(repository):
    import yaml

    return yaml.safe_load((repository / "config.yaml").read_text())


@pytest.mark.e2e
def test_model_is_trained_and_predicts(repository, tiny_bert, capfd):
    """`train` does a run as the command does, in the same files, and `predict` predicts with the model that it kept."""
    run = train("cas-pos", tiny_bert, epochs=1, offline=True, quiet=True)
    assert (run.task, run.model, run.seed) == ("cas-pos", str(tiny_bert), 0)
    assert 0.0 <= run.metrics["overall_accuracy"] <= 1.0 and run.validation_metric == "overall_f1"
    assert run.path == str(next((repository / "runs" / "cas-pos").glob("*.json")))
    assert run.model_dir == str(repository / "models" / "fine_tuned" / "cas-pos" / os.path.basename(run.path)[:-len(".json")])
    assert read_json(run.path)["hyperparameters"]["epochs"] == 1
    # What the run prints is kept when it is asked
    assert capfd.readouterr().out == ""

    # The run is not computed again: it is the one that the command finds
    written = os.stat(run.path).st_mtime_ns
    again = train("cas-pos", str(tiny_bert), epochs=1, offline=True, quiet=True)
    assert (again.path, os.stat(again.path).st_mtime_ns) == (run.path, written)
    # Another seed is another run
    other = train("cas-pos", tiny_bert, seed=1, epochs=1, offline=True, keep_model=False, quiet=True)
    assert other.seed == 1 and other.path != run.path and other.model_dir is None

    # One text for an example: its words get their labels
    predictions = predict("cas-pos", tiny_bert, ["le patient présente une douleur", "pas de fièvre"])
    assert [len(prediction) for prediction in predictions] == [5, 3]
    assert all(label in synthetic.POS_TAGS for prediction in predictions for label in prediction)
    # The same ones with the model that is loaded once
    model = predict.load("cas-pos", str(tiny_bert))
    assert model.predict([model.example("le patient présente une douleur")]) == predictions[:1]
    assert predict("cas-pos", tiny_bert, ["le patient présente une douleur"], words=True) == predictions[:1]
    with pytest.raises(predict.PredictError, match="No run of cas-pos for .* has the seed 7"):
        predict("cas-pos", tiny_bert, ["le patient"], seed=7)


@pytest.mark.e2e
def test_run_that_fails_is_an_error(repository, tiny_bert):
    """With what the run printed, when it was kept."""
    with pytest.raises(api.TrainError) as error:
        train("cas-cls", tiny_bert, epochs=1, offline=True, data_dir=repository / "nowhere", quiet=True)
    message = str(error.value)
    assert message.startswith(f"The run of cas-cls for {tiny_bert} with the seed 0 failed with the exit code 1:\n")
    assert f"The corpus DrBenchmark/CAS (subset cls) is not in {repository}/nowhere/cas/cls, where it is read." in message
    assert not (repository / "runs").exists()
