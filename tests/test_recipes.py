"""End-to-end tests: each task of the benchmark is trained and evaluated on synthetic data.

The script of each task is started as the command that trains starts it, with a tiny model and one
epoch. The scores are meaningless: the tests only check that every recipe runs and
writes the results that the tools expect.
"""

import importlib.metadata
import math
import os
import platform
import shutil
import sys

import pytest

import synthetic
from helpers import ALL_TASKS, RECIPES, REPO, Task, read_json, run_command

from drbenchmark.train import run as run_module

pytestmark = pytest.mark.e2e

N_TEST = synthetic.SPLIT_SIZES["test"]


def task_ids(task):
    return task.name


def assert_score(value):
    assert isinstance(value, float) and 0.0 <= value <= 1.0, value


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_recipe(task, run_recipe, tiny_bert, synthetic_data):
    run = run_recipe(task.name, tiny_bert)
    result = run.result

    assert run.run_files[0].name.startswith(f"DrBenchmark-{task.name}-")
    assert result["hyperparameters"]["task"] == task.name
    assert result["hyperparameters"]["subset"] == task.subset
    assert result["trainer_state"]["epoch"] == 1

    # The best model is kept under the name of the run: the results name it from their directory, which the run created
    name = run.run_files[0].stem
    assert result["model_name"] == f"../models/{name}"
    assert (run.directory / "models" / name / "config.json").is_file() and run.model_dir == run.directory / "models" / name
    # Nothing else is left of the training: its checkpoints are removed
    assert [path.name for path in (run.directory / "models").iterdir()] == [name]
    # The model that is fine-tuned: a directory, which has no name on the HuggingFace Hub
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["model"], hyperparameters["model_name"], hyperparameters["hub_model_name"]) == (str(tiny_bert), str(tiny_bert), None)
    assert hyperparameters["config"] == f"recipes/{task.recipe}/yaml/{task.config_path.name}"

    # What the run was computed from: a model that is a directory has no revision, and the corpus says where it comes from
    manifest = read_json(synthetic.corpus_dir(synthetic_data, task.recipe, task.subset) / "corpus.json")
    assert result["sources"] == {
        "model": {"name": str(tiny_bert), "revision": None},
        "corpus": {"corpus": task.recipe, "subset": task.subset, "source": {"type": "synthetic"}, "fingerprint": manifest["fingerprint"], "saved": manifest["saved"]},
    }
    assert manifest["fingerprint"].startswith("sha256:") and len(manifest["fingerprint"]) == 71

    # The versions that computed the run
    environment = result["environment"]
    assert environment["python"] == platform.python_version()
    for library in ("torch", "transformers", "datasets", "numpy"):
        assert environment[library] == importlib.metadata.version(library)
    assert {"commit", "modified"} <= set(environment)

    # One prediction per example of the test set
    predictions = result["predictions"]
    assert len(predictions["identifiers"]) == N_TEST
    assert len(predictions["real_labels"]) == N_TEST
    assert len(predictions["system_predictions"]) == N_TEST

    # The metrics read by the tool that collects the scores
    metrics = result["metrics"]
    if task.kind in ("pos", "ner"):
        for name in ("overall_precision", "overall_recall", "overall_f1", "overall_accuracy"):
            assert_score(metrics[name])
        # One predicted label per word
        for reference, prediction in zip(predictions["real_labels"], predictions["system_predictions"]):
            assert len(reference) == len(prediction)
    elif task.kind == "cls":
        assert_score(metrics["weighted avg"]["f1-score"])
        assert_score(metrics["macro avg"]["f1-score"])
    elif task.kind == "mcqa":
        assert_score(metrics["hamming_score"])
        assert_score(metrics["exact_match"])
    elif task.kind == "regr":
        assert_score(metrics["EDRM"])
        # The correlation is undefined (NaN) when the tiny model predicts a constant
        assert isinstance(metrics["spearman_correlation_coef"], float)
    else:
        pytest.fail(f"Unknown kind of task: {task.kind}")


def names(directory):
    return sorted(path.name for path in directory.iterdir() if path.name != "__pycache__") if directory.is_dir() else None


# A task without subset, and one with a subset: by their launcher, and by their script as the command starts it
@pytest.mark.parametrize("task_name", ["cas-pos", "e3c-ner_clinical"])
@pytest.mark.parametrize("with_launcher", [True, False], ids=["launcher", "script"])
def test_recipe_started_from_another_directory(task_name, with_launcher, run_recipe, tiny_bert, synthetic_data, tmp_path):
    """A recipe is started by hand from a directory out of the repository, with paths relative to that directory."""
    task = Task(task_name)
    os.symlink(tiny_bert, tmp_path / "model")
    os.symlink(synthetic_data, tmp_path / "data")
    in_the_repository = [REPO / "runs", REPO / "models", REPO / "corpora", RECIPES / task.recipe, RECIPES / task.recipe / "scripts"]
    before = [names(directory) for directory in in_the_repository]

    arguments = "--data_dir data/ --run_dir runs/ --output_dir models/ --offline True --seed 0 --epochs 1"
    if with_launcher:
        command = f"{task.launcher_command('model', cwd=tmp_path)} {arguments}"
    else:
        script = os.path.relpath(task.scripts_dir / task.script, tmp_path)
        command = [sys.executable, script, *task.script_args("model", cwd=tmp_path), *arguments.split()]
    completed = run_command(command, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    # The script stays in the directory it is started from
    assert f"Working directory: {tmp_path}" in completed.stderr

    # The results are written in the directory given, which the run creates, and nothing in the repository
    (run_file,) = (tmp_path / "runs").glob("*.json")
    result = read_json(run_file)
    assert [names(directory) for directory in in_the_repository] == before

    # The directories are the ones that are given, whole: they are not in the repository
    hyperparameters = result["hyperparameters"]
    assert hyperparameters["config"] == f"recipes/{task.recipe}/yaml/{task.config_path.name}"
    for argument, typed in (("model_name", "model"), ("model", "model"), ("data_dir", "data"), ("run_dir", "runs"), ("output_dir", "models")):
        assert hyperparameters[argument] == str(tmp_path / typed), argument
    assert hyperparameters["hub_model_name"] is None

    # The kept model is named from the directory of the results, and nothing else is left of the training
    assert result["model_name"] == f"../models/{run_file.stem}"
    assert names(tmp_path / "models") == [run_file.stem]
    assert (tmp_path / "models" / run_file.stem / "config.json").is_file()

    # The run is the one that the command does
    reference = run_recipe(task_name, tiny_bert).result
    assert result["predictions"]["identifiers"] == reference["predictions"]["identifiers"]
    assert result["predictions"]["real_labels"] == reference["predictions"]["real_labels"]
    assert result["trainer_state"]["global_step"] == reference["trainer_state"]["global_step"]
    assert set(result["metrics"]) == set(reference["metrics"])


def test_results_and_kept_model_are_moved_together(run_recipe, tiny_bert, tmp_path):
    """The results name the model that the run kept from their own directory: a copy of both, somewhere else, is a run with its model."""
    from drbenchmark.train import runs

    run = run_recipe("cas-pos", tiny_bert)
    shutil.copytree(run.directory, tmp_path / "copy")
    (copied,) = (tmp_path / "copy" / "runs").glob("*.json")
    read = runs.read_run(str(copied))
    assert read.model_dir == str(tmp_path / "copy" / "models" / copied.stem) and read.missing is None
    assert (read.task, read.model, read.seed) == ("cas-pos", str(tiny_bert), 0)


def test_flaubert_sequence_classification(run_recipe, tiny_flaubert):
    """The tokenizer of FlauBERT is a slow one: check that the recipes accept it."""
    assert_score(run_recipe("cas-cls", tiny_flaubert).result["metrics"]["weighted avg"]["f1-score"])


@pytest.mark.parametrize("task_name", ["cas-pos", "quaero-ner_emea"])
def test_flaubert_token_classification(task_name, run_recipe, tiny_flaubert):
    run = run_recipe(task_name, tiny_flaubert)
    if run.returncode != 0 and "inconsistent numbers of samples" in run.log:
        pytest.xfail(
            "Known bug: with FlauBERT, the scripts predict one label per sub-token but "
            "compare them with one reference label per word, which seqeval rejects."
        )
    assert_score(run.result["metrics"]["overall_f1"])


GRADIENT_ACCUMULATION_TASKS = [task for task in ALL_TASKS if "gradient_accumulation_steps" in task.config]


@pytest.mark.parametrize("task", GRADIENT_ACCUMULATION_TASKS, ids=task_ids)
def test_gradient_accumulation_is_applied(task, run_recipe, tiny_bert):
    """The weights are updated once per effective batch: `batch_size * gradient_accumulation_steps` examples."""
    config = task.config
    examples_per_update = config["batch_size"] * config["gradient_accumulation_steps"]
    expected_updates = math.ceil(synthetic.SPLIT_SIZES["train"] / examples_per_update)
    # Without accumulation, there would be one update per batch
    assert expected_updates < math.ceil(synthetic.SPLIT_SIZES["train"] / config["batch_size"])

    result = run_recipe(task.name, tiny_bert).result
    assert result["hyperparameters"]["gradient_accumulation_steps"] == config["gradient_accumulation_steps"]
    assert result["trainer_state"]["global_step"] == expected_updates


def test_gradient_accumulation_given_on_the_command_line(run_recipe, tiny_bert):
    """6 batches of 2 examples, accumulated 3 by 3: the weights are updated twice instead of 6 times."""
    assert synthetic.SPLIT_SIZES["train"] == 12
    run = run_recipe("cas-cls", tiny_bert, "--batch_size", "2", "--gradient_accumulation_steps", "3")
    assert run.result["trainer_state"]["global_step"] == 2


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Known bug: `metric_for_best_model='rmse'` is used without `greater_is_better=False`, "
           "so the checkpoint with the highest validation RMSE is kept.",
)
@pytest.mark.parametrize("task", [task for task in ALL_TASKS if task.kind == "regr"], ids=task_ids)
def test_regression_keeps_the_checkpoint_with_the_lowest_rmse(task, run_recipe, tiny_bert):
    # A high learning rate makes the RMSE clearly different from one epoch to the next
    run = run_recipe(task.name, tiny_bert, "--epochs", "3", "--learning_rate", "0.01")
    state = run.result["trainer_state"]
    rmse = [log["eval_rmse"] for log in state["log_history"] if "eval_rmse" in log]
    assert len(rmse) >= 3
    assert state["best_metric"] == pytest.approx(min(rmse))


def expected_labels(task):
    """The names of the outputs of a model of a task: the classes of the column of its dataset that the model learns."""
    features = synthetic.dataset_of(task.recipe, task.subset)["train"].features
    if task.kind in ("pos", "ner"):
        return features["pos_tags" if task.kind == "pos" else "ner_tags"].feature.names
    if task.kind == "regr":
        return ["LABEL_0"]
    for column in ("label", "correct_cible", "icd-10", "number_correct_answers"):
        if column in features:
            return features[column].names
    return features["specialities"].feature.names


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_names_of_the_classes_are_saved_with_the_model(task, run_recipe, tiny_bert):
    """Without them a prediction is a number, which only the dataset explains."""
    config = read_json(run_recipe(task.name, tiny_bert).model_dir / "config.json")
    names = [config["id2label"][str(index)] for index in range(len(config["id2label"]))]
    if task.kind == "mcqa":
        # Every set of answers among five
        assert len(names) == 31 and sorted(names, key=lambda name: (len(name), name))[:6] == ["a", "b", "c", "d", "e", "ab"]
    else:
        assert names == expected_labels(task)
    assert config["label2id"] == {name: index for index, name in enumerate(names)}


def test_kept_model_is_described(run_recipe, tiny_bert):
    """What a run writes next to its model: the directory is enough to know what the model is."""
    run = run_recipe("quaero-ner_emea", tiny_bert)
    result, directory = run.result, run.model_dir
    description = read_json(os.path.join(directory, run_module.DESCRIPTION))
    assert run_module.DESCRIPTION == "drbenchmark.json"

    hyperparameters = result["hyperparameters"]
    assert description == {
        "task": "quaero-ner_emea",
        "kind": "token classification",
        "dataset": "DrBenchmark/QUAERO",
        "subset": "emea",
        "model": str(tiny_bert),
        "seed": 0,
        "script": "recipes/quaero/scripts/ner.py",
        "inputs": {"tokens": "words"},
        "labels": synthetic.UMLS_TAGS,
        "max_length": hyperparameters["max_position_embeddings"],
        "hyperparameters": {
            name: hyperparameters[name]
            for name in ("epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "fewshot")
        },
        "validation": {"metric": "accuracy", "score": result["trainer_state"]["best_metric"]},
        "metrics": result["metrics"],
        "environment": result["environment"],
        "sources": result["sources"],
    }
    # The results say which score chose the checkpoint too
    assert result["validation"] == description["validation"]

    card = open(os.path.join(directory, "README.md"), encoding="utf-8").read()
    header, text = card.split("---\n")[1:3]
    assert header.splitlines() == [
        "language: fr", "library_name: transformers", "tags:", "- drbenchmark", "- biomedical",
        "pipeline_tag: token-classification", "datasets:", "- DrBenchmark/QUAERO",
    ]
    assert text.startswith("\n# tiny-bert fine-tuned on quaero-ner_emea\n")
    for expected in (
        "token classification, on the dataset `DrBenchmark/QUAERO` (subset `emea`)", "with the seed 0", "the best `accuracy`",
        f"| overall_f1 | {result['metrics']['overall_f1']:.4f} |", "- learning_rate: ", "- at most 512 sub-word tokens per example",
        "The model reads `tokens` (the words of a sentence).", "`recipes/quaero/scripts/ner.py`",
        'python -m drbenchmark.predict.cli --model-dir <this directory> "..."',
    ):
        assert expected in text, expected


@pytest.mark.parametrize("task_name, pipeline, dataset", [
    ("cas-cls", "text-classification", ["datasets:", "- DrBenchmark/CAS"]),
    # A dataset that is not on the HuggingFace Hub
    ("deft2019-ner", "token-classification", []),
    ("clister-regr", "text-classification", ["datasets:", "- DrBenchmark/CLISTER"]),
])
def test_card_of_a_kept_model(task_name, pipeline, dataset, run_recipe, tiny_bert):
    directory = run_recipe(task_name, tiny_bert).model_dir
    header = open(os.path.join(directory, "README.md"), encoding="utf-8").read().split("---\n")[1].splitlines()
    assert header[5:] == [f"pipeline_tag: {pipeline}", *dataset]


def test_model_is_not_kept_when_it_is_asked(run_recipe, tiny_bert):
    """`--keep_model false`: the run is the same one, with its results, without its model."""
    kept = run_recipe("cas-pos", tiny_bert)
    not_kept = run_recipe("cas-pos", tiny_bert, "--keep_model", "false")
    result = not_kept.result

    assert result["model_name"] is None
    # Neither the model nor the checkpoints of the training
    assert list((not_kept.directory / "models").iterdir()) == []
    assert (result["hyperparameters"]["keep_model"], kept.result["hyperparameters"]["keep_model"]) == (False, True)
    # What the run computed does not depend on what is kept of it
    assert result["metrics"] == kept.result["metrics"] and result["predictions"] == kept.result["predictions"]
    assert kept.model_dir.is_dir()
