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
from helpers import ALL_TASKS, RECIPES, REPO, Task, close, half_precision_of_the_library, load_module, named, python_m, read_json, run_command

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
    # What the run did with its model, an encoder: all its weights were fine-tuned
    assert result["hyperparameters"]["method"] == "full_finetuning"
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
    assert hyperparameters["config"] == f"recipes/fr/{task.recipe}/yaml/{task.config_path.name}"

    # What the run was computed from: a model that is a directory has no revision, and the corpus says where it comes from
    manifest = read_json(synthetic.corpus_dir(synthetic_data, task.recipe, task.subset) / "corpus.json")
    assert result["sources"] == {
        "model": {"name": str(tiny_bert), "revision": None},
        "corpus": {"corpus": task.recipe, "subset": task.subset, "language": "fr", "source": {"type": "synthetic"}, "fingerprint": manifest["fingerprint"], "saved": manifest["saved"]},
    }
    assert manifest["fingerprint"].startswith("sha256:") and len(manifest["fingerprint"]) == 71

    # What the run was trained on: one device, the one that the libraries choose on this machine
    assert result["hardware"] == {"device": device_of_the_machine(), "gpus": result["hardware"]["gpus"], "processes": 1, "strategy": None}
    assert (hyperparameters["devices"], hyperparameters["strategy"]) == (1, None)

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
        # The accuracy of the questions that have one right answer, the score of their task: an encoder gives one answer, and it is their two other scores
        assert list(metrics) == (["accuracy"] if registry_of_scores().one_answer(task.name) else []) + ["hamming_score", "exact_match"]
        if "accuracy" in metrics:
            assert metrics["accuracy"] == metrics["exact_match"] == metrics["hamming_score"]
    elif task.kind == "regr":
        assert_score(metrics["EDRM"])
        # The correlation is undefined (NaN) when the tiny model predicts a constant
        assert isinstance(metrics["spearman_correlation_coef"], float)
    else:
        pytest.fail(f"Unknown kind of task: {task.kind}")


def device_of_the_machine():
    """The device that a run uses when it is not told which one: a GPU, the one of a Mac, or the CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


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
    # It says where its values come from: the files are not in this directory, and their paths are whole, however the first one is typed
    subset = f" --subset {task.cli_subset}" if task.cli_subset else ""
    assert (f"Configuration: {task.config_path}, then {REPO / 'config.yaml'}, then the command line "
            f"(--model_name model --output_dir models/ --run_dir runs/ --data_dir data/ --seed 0 --epochs 1{subset} --offline true)\n") in completed.stdout

    # The results are written in the directory given, which the run creates, and nothing in the repository
    (run_file,) = (tmp_path / "runs").glob("*.json")
    result = read_json(run_file)
    assert [names(directory) for directory in in_the_repository] == before

    # The directories are the ones that are given, whole: they are not in the repository
    hyperparameters = result["hyperparameters"]
    assert hyperparameters["config"] == f"recipes/fr/{task.recipe}/yaml/{task.config_path.name}"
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


def test_run_on_the_cpu(run_recipe, tiny_bert):
    """`--devices cpu`: neither a GPU nor the one of a Mac. It is the same run: it has the same name."""
    on_cpu = run_recipe("cas-pos", tiny_bert, "--devices", "cpu")
    result = on_cpu.result
    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 1, "strategy": None}
    assert result["hyperparameters"]["devices"] == "cpu"
    reference = run_recipe("cas-pos", tiny_bert)
    assert on_cpu.run_files[0].name == reference.run_files[0].name
    assert result["predictions"]["identifiers"] == reference.result["predictions"]["identifiers"]


# A label for each word, a class, a score and labels: the kinds of tasks
@pytest.mark.parametrize("task_name", ["cas-pos", "cas-cls", "clister-regr", "morfitt-cls"])
def test_training_is_shared_between_processes(task_name, run_recipe, tiny_bert, synthetic_data, monkeypatch):
    """`--devices 2 --strategy ddp`: two processes train together, here on the CPU, and the run evaluates and writes alone."""
    monkeypatch.setenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", "1")
    # A learning rate that changes the model at each update: what is evaluated is the model that was trained
    options = ("--epochs", "2", "--batch_size", "4", "--learning_rate", "0.01")
    shared = run_recipe(task_name, tiny_bert, *options, "--devices", "2", "--strategy", "ddp")
    result = shared.result
    alone = run_recipe(task_name, tiny_bert, *options)

    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 2, "strategy": "ddp"}
    # The run says where its values come from, and not each of its processes
    assert shared.log.count("Configuration: ") == 1 and "--devices 2 --strategy ddp)\n" in shared.log
    assert (result["hyperparameters"]["devices"], result["hyperparameters"]["strategy"], result["hyperparameters"]["batch_size"]) == (2, "ddp", 4)
    # It is the same run, which is not computed twice
    assert shared.run_files[0].name == alone.run_files[0].name

    # Each process reads half of a batch: the batch is the one of the task, and the weights are updated as often as by one process
    state, reference = result["trainer_state"], alone.result["trainer_state"]
    assert (state["train_batch_size"], reference["train_batch_size"]) == (2, 4)
    accumulated = Task(task_name).config.get("gradient_accumulation_steps", 1)
    assert state["global_step"] == reference["global_step"] == 2 * math.ceil(synthetic.SPLIT_SIZES["train"] / (4 * accumulated))
    assert (state["epoch"], state["num_train_epochs"]) == (2, 2)
    # The validation set after each epoch, then once more with the model that is kept: its score is the one that chose it
    evaluations = [entry for entry in state["log_history"] if "eval_loss" in entry]
    assert [entry["epoch"] for entry in evaluations] == [1.0, 2.0, 2.0]
    assert result["validation"]["score"] == state["best_metric"] and result["validation"]["score"] is not None

    # One process evaluated on the test set and wrote: every example once, in the order of the test set
    assert result["predictions"]["identifiers"] == alone.result["predictions"]["identifiers"]
    assert result["predictions"]["real_labels"] == alone.result["predictions"]["real_labels"]
    assert len(result["predictions"]["system_predictions"]) == N_TEST and set(result["metrics"]) == set(alone.result["metrics"])
    # The model that the processes kept is the one of the run, and nothing else is left of the training
    assert names(shared.directory / "models") == [shared.run_files[0].stem]
    assert sorted(path.name for path in shared.model_dir.iterdir()) == sorted(path.name for path in alone.model_dir.iterdir())
    assert read_json(shared.model_dir / "drbenchmark.json")["hardware"] == result["hardware"]

    # The run evaluated the model that its processes trained and kept, not the one that it had before they started
    from drbenchmark import predict

    task = Task(task_name)
    kept = predict.load(model_dir=str(shared.model_dir))
    examples = list(synthetic.test_set(synthetic_data, task.recipe, task.subset))
    assert close(kept.predict(examples), named(task, result["predictions"]["system_predictions"], kept.labels))


def test_gpus_that_a_shared_training_does_not_have_are_said(run_recipe, tiny_bert, monkeypatch):
    """Without GPUs, the processes stop with what to do: no result is written, and the run fails."""
    monkeypatch.delenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", raising=False)
    import torch

    if torch.cuda.device_count() >= 2:
        pytest.skip("this machine has the GPUs")
    run = run_recipe("cas-pos", tiny_bert, "--devices", "2", "--strategy", "ddp", "--max_train_samples", "4")
    assert run.returncode != 0 and run.run_files == []
    assert "`--devices 2 --strategy ddp`: 0 GPU(s) are visible on this machine. To try the training with processes that share the CPU, set DRBENCHMARK_DISTRIBUTED_ON_CPU=1." in run.log
    assert "The training on 2 GPUs failed: its processes stopped with the exit code " in run.log


def test_more_examples_than_the_splits_have_can_be_asked_for(run_recipe, tiny_bert):
    """`--max_*_samples 10000` on 12, 6 and 6 examples: the run uses all of them, as the run without these options does."""
    capped = run_recipe("cas-pos", tiny_bert, "--devices", "cpu",
                        "--max_train_samples", "10000", "--max_val_samples", "10000", "--max_test_samples", "10000")
    result, reference = capped.result, run_recipe("cas-pos", tiny_bert, "--devices", "cpu")
    assert len(result["predictions"]["system_predictions"]) == len(result["predictions"]["identifiers"]) == N_TEST
    # What it computes is what the run without the options computes, on the CPU where two trainings give the same numbers
    assert result["metrics"] == reference.result["metrics"] and result["predictions"] == reference.result["predictions"]
    assert result["validation"] == reference.result["validation"]
    assert "`--max_train_samples 10000`: the training set has 12 examples, all of them are used." in capped.log
    # It is another run: its results say what was asked
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["max_train_samples"], hyperparameters["max_val_samples"], hyperparameters["max_test_samples"]) == (10000, 10000, 10000)
    assert capped.run_files[0].name != reference.run_files[0].name


def test_model_that_a_try_kept_says_that_it_is_the_one_of_a_try(run_recipe, tiny_bert):
    """What a run writes next to its model: a reader of the card, or the command that is given the directory, does not take the scores of a try for the ones of the task."""
    options = ("--max_train_samples", "10000", "--max_val_samples", "10000", "--max_test_samples", "10000")
    tried, whole = run_recipe("cas-pos", tiny_bert, "--devices", "cpu", *options), run_recipe("cas-pos", tiny_bert, "--devices", "cpu")
    description, of_the_whole = (read_json(run.model_dir / run_module.DESCRIPTION) for run in (tried, whole))
    limits = {"max_train_samples": 10000, "max_val_samples": 10000, "max_test_samples": 10000}
    assert description["hyperparameters"] == {**of_the_whole["hyperparameters"], **limits}
    # The description of a run that was given none does not name them
    assert list(of_the_whole["hyperparameters"]) == ["epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "train_ratio"]

    card, card_of_the_whole = ((run.model_dir / "README.md").read_text(encoding="utf-8") for run in (tried, whole))
    said = ("\n**This run is a try**: it was given a number of examples of its corpus (train 10000, validation 10000, test 10000), "
            "and its scores are not the ones of the task.\n")
    assert f").\n{said}\n## Scores on the test set\n" in card
    assert "- train_ratio: 1.0\n- max_train_samples: 10000\n- max_val_samples: 10000\n- max_test_samples: 10000\n- at most 512 sub-word tokens per example\n" in card
    # The card of the other run is the same one without these lines
    without = card.replace(said, "").replace("- max_train_samples: 10000\n- max_val_samples: 10000\n- max_test_samples: 10000\n", "")
    assert card_of_the_whole == without and "a try" not in card_of_the_whole


def test_part_of_the_training_set_that_keeps_no_example_is_said(run_recipe, tiny_bert):
    """`--train_ratio 0.01` of 12 examples: the run stops with what to give, and leaves nothing."""
    run = run_recipe("cas-pos", tiny_bert, "--train_ratio", "0.01")
    assert run.returncode == 1 and "Traceback" not in run.log
    assert run.log.splitlines()[-1] == (
        "`--train_ratio 0.01` keeps no example of the training set, which has 12 examples: "
        "give a larger proportion, or a number of examples with `--max_train_samples`.")
    # Neither results, nor a model, nor the directory of the checkpoints of a training that did not start
    assert run.run_files == [] and not names(run.directory / "models")


@pytest.mark.parametrize("task_name", ["cas-pos", "frenchmedmcqa-mcqa", "clister-regr", "morfitt-cls"])
def test_run_already_computed_shows_what_it_showed_when_it_ended(task_name, run_recipe, tiny_bert, synthetic_data):
    """Started again, a run trains nothing: it writes the scores of its test set as its first run did, and where its results are."""
    run = run_recipe(task_name, tiny_bert)
    printed = run.log.splitlines()
    first = next(index for index, line in enumerate(printed) if line.startswith("Test set: "))
    last = next(index for index, line in enumerate(printed) if line.startswith("Results: "))
    assert first < last and printed[last] == f"Results: runs/{run.run_files[0].name}"
    written = os.stat(run.run_files[0]).st_mtime_ns

    arguments = ["--data_dir", f"{synthetic_data}/", "--output_dir", f"{run.directory / 'models'}/", "--run_dir", f"{run.directory / 'runs'}/",
                 "--offline", "True", "--seed", "0", "--epochs", "1"]
    again = run_command(Task(task_name).command(tiny_bert) + arguments, cwd=run.directory)
    assert again.returncode == 0, again.stdout + again.stderr
    # Where its values come from, as its first run said it, then that it is computed
    configuration = next(line for line in printed if line.startswith("Configuration: "))
    assert again.stdout.splitlines() == [configuration, f"This configuration was already computed (seed: 0, model: {tiny_bert}).", "", *printed[first:last + 1]]
    # Neither its arguments as a dictionary, nor a training, and its results are the ones of its first run
    assert "{" not in again.stdout and "Training: " not in again.stdout + again.stderr
    assert os.stat(run.run_files[0]).st_mtime_ns == written


def test_run_under_the_earlier_name_of_the_proportion_is_the_run_of_today(run_recipe, tiny_bert, synthetic_data):
    """`--fewshot 0.5`, as `--train_ratio` was named: the same run, which is not computed again under the name of today."""
    earlier = run_recipe("cas-pos", tiny_bert, "--devices", "cpu", "--fewshot", "0.5")
    result = earlier.result
    assert "`--fewshot` is now named `--train_ratio`: it is still read under its earlier name.\n" in earlier.log
    # Its results, and what describes its model, have the name of today
    assert result["hyperparameters"]["train_ratio"] == 0.5 and "fewshot" not in result["hyperparameters"]
    description = read_json(earlier.model_dir / run_module.DESCRIPTION)["hyperparameters"]
    assert description["train_ratio"] == 0.5 and "fewshot" not in description
    assert "- train_ratio: 0.5\n" in (earlier.model_dir / "README.md").read_text(encoding="utf-8")
    # Half of the 12 examples of the training set
    assert "Training: 6 examples, 1 epochs" in earlier.log

    # The same command with the name of today finds these results: nothing is trained
    arguments = ["--data_dir", f"{synthetic_data}/", "--output_dir", f"{earlier.directory / 'models'}/", "--run_dir", f"{earlier.directory / 'runs'}/",
                 "--offline", "True", "--seed", "0", "--epochs", "1", "--devices", "cpu"]
    written = os.stat(earlier.run_files[0]).st_mtime_ns
    for name in ("--train_ratio", "--fewshot"):
        again = run_command(Task("cas-pos").command(tiny_bert) + [*arguments, name, "0.5"], cwd=earlier.directory)
        assert again.returncode == 0 and "This configuration was already computed (seed: 0, " in again.stdout, again.stdout + again.stderr
        assert "Training: " not in again.stdout + again.stderr
        assert [os.stat(path).st_mtime_ns for path in earlier.run_files] == [written]

    # Computed under the name of today, it has the same name and the same numbers, on the CPU where two trainings give the same ones
    today = run_recipe("cas-pos", tiny_bert, "--devices", "cpu", "--train_ratio", "0.5")
    assert "is now named" not in today.log and today.run_files[0].name == earlier.run_files[0].name
    assert today.result["hyperparameters"]["train_ratio"] == 0.5
    assert today.result["metrics"] == result["metrics"] and today.result["predictions"] == result["predictions"]


def test_flaubert_sequence_classification(run_recipe, tiny_flaubert):
    """The tokenizer of FlauBERT is a slow one: check that the recipes accept it."""
    assert_score(run_recipe("cas-cls", tiny_flaubert).result["metrics"]["weighted avg"]["f1-score"])


@pytest.mark.parametrize("task_name", ["cas-pos", "quaero-ner_emea"])
def test_flaubert_token_classification(task_name, run_recipe, tiny_flaubert, tiny_bert, synthetic_data):
    """FlauBERT is given the words of a sentence one by one, and each sub-token of a word learns its label: a run scores one label per word.

    Until it did, a run compared the label of each sub-token with the labels of the words: the scores refused
    lists that have not the same length, and the run wrote no results after its training.
    """
    task = Task(task_name)
    run = run_recipe(task_name, tiny_flaubert)
    result = run.result
    assert_score(result["metrics"]["overall_f1"])
    # One label for each word of each sentence of the test set, whose words all have several sub-tokens for the tiny tokenizer
    sentences = [example["tokens"] for example in synthetic.test_set(synthetic_data, task.recipe, task.subset)]
    predictions = result["predictions"]
    assert all(len(word) > 1 for words in sentences for word in words)
    assert [len(labels) for labels in predictions["system_predictions"]] == [len(words) for words in sentences]
    assert [len(labels) for labels in predictions["real_labels"]] == [len(words) for words in sentences]
    assert {label for labels in predictions["system_predictions"] for label in labels} <= set(expected_labels(task))
    # The run says which label it scores for a word: it is not a run of before, which scored the one of each sub-token
    assert result["hyperparameters"]["label_of_a_word"] == "first sub-token"
    shown = [line.split()[1:] for line in run.log.splitlines() if line.startswith("    label_of_a_word ")]
    assert shown == [["first", "sub-token", "implicit:", "every", "sub-token", "of", "a", "word", "has", "a", "label", "for", "this", "model"]]
    # A model whose tokenizer says the word of a sub-token has nothing to say: its runs are the ones of before
    other = run_recipe(task_name, tiny_bert)
    assert other.result["hyperparameters"].get("label_of_a_word") is None and "label_of_a_word" not in other.log


def test_run_of_another_optimizer_says_what_updated_its_weights(run_recipe, tiny_bert):
    """`--optimizer muon`: another run than the one that AdamW trains alone, which says what updated its weights where a run and the model that it keeps say how it was trained."""
    import torch

    plain = run_recipe("cas-cls", tiny_bert)
    assert plain.result["hyperparameters"]["optimizer"] is None and "Muon" not in plain.log
    assert "optimizer" not in read_json(plain.model_dir / "drbenchmark.json")["hyperparameters"] and "optimizer" not in (plain.model_dir / "README.md").read_text()

    muon = run_recipe("cas-cls", tiny_bert, "--optimizer", "muon")
    if not hasattr(torch.optim, "Muon"):
        # An earlier torch than the one that Muon came with: nothing is trained, and nothing is written
        assert muon.returncode != 0 and muon.run_files == [] and "Traceback" not in muon.log
        assert muon.log.strip().splitlines()[-1] == (f"`--optimizer muon`: torch {torch.__version__} has no Muon, which came with torch 2.9 (`pip install -U \"torch<2.16\"`). "
                                                     "Without the option, the weights of the run are updated by AdamW.")
        return
    result = muon.result
    assert result["hyperparameters"]["optimizer"] == "muon" and muon.run_files[0].name != plain.run_files[0].name
    # The values of the run are the ones of the run of AdamW: Muon is given its learning rate and its weight decay
    for name in ("learning_rate", "weight_decay", "epochs", "batch_size", "gradient_accumulation_steps", "seed"):
        assert result["hyperparameters"][name] == plain.result["hyperparameters"][name], name
    assert_score(result["metrics"]["weighted avg"]["f1-score"])
    assert result["trainer_state"]["global_step"] == plain.result["trainer_state"]["global_step"] > 0
    shown = [line.split() for line in muon.log.splitlines() if line.startswith("    optimizer ")]
    assert shown == [["optimizer", "muon", "command", "line"]]

    # The run says, once, which weights each optimizer updates: the matrices of the two layers of the model and of its pooler are the ones of Muon
    from transformers import AutoModelForSequenceClassification
    kept = AutoModelForSequenceClassification.from_pretrained(muon.model_dir)
    matrices = [weight for name, weight in kept.named_parameters() if weight.ndim == 2 and name.startswith(("bert.encoder.", "bert.pooler."))]
    weights = sum(weight.numel() for weight in kept.parameters())
    in_matrices = sum(weight.numel() for weight in matrices)
    said = (f"`muon`: Muon updates {len(matrices)} matrices of the hidden layers of the model ({in_matrices:,} weights), "
            f"and AdamW its {len(list(kept.parameters())) - len(matrices)} other tensors of weights ({weights - in_matrices:,} weights).")
    assert len(matrices) == 13 and muon.log.count("Muon updates") == 1 and said in muon.log and "Traceback" not in muon.log
    # And that Muon is slow, when the run is trained on the CPU
    assert muon.log.count("this run is trained on the CPU, where the updates of Muon are slow") == (result["hardware"]["device"] == "cpu")
    # The model that the run keeps says what updated its weights
    assert read_json(muon.model_dir / "drbenchmark.json")["hyperparameters"]["optimizer"] == "muon"
    assert "\n- optimizer: muon\n" in (muon.model_dir / "README.md").read_text()


def test_processes_that_share_a_training_each_have_the_optimizer_of_the_run(run_recipe, tiny_bert, monkeypatch):
    """`--optimizer muon --devices 2 --strategy ddp`: each process updates its copy of the weights with Muon and AdamW, and the first one says so for both."""
    import torch

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("the torch that is installed has no Muon, which came with torch 2.9")
    monkeypatch.setenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", "1")
    options = ("--epochs", "2", "--batch_size", "4", "--learning_rate", "0.01", "--optimizer", "muon")
    shared = run_recipe("cas-cls", tiny_bert, *options, "--devices", "2", "--strategy", "ddp")
    result = shared.result
    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 2, "strategy": "ddp"}
    assert (result["hyperparameters"]["optimizer"], result["hyperparameters"]["strategy"]) == ("muon", "ddp")
    # One process says which weights each optimizer updates
    assert shared.log.count("Muon updates 13 matrices of the hidden layers of the model") == 1 and "Traceback" not in shared.log
    assert shared.log.count("this run is trained on the CPU, where the updates of Muon are slow") == 1
    # The weights are updated as often as by one process, and the run that one process would compute is this one
    accumulated = Task("cas-cls").config.get("gradient_accumulation_steps", 1)
    assert result["trainer_state"]["global_step"] == 2 * math.ceil(synthetic.SPLIT_SIZES["train"] / (4 * accumulated))
    assert shared.run_files[0].name == run_recipe("cas-cls", tiny_bert, *options).run_files[0].name
    assert_score(result["metrics"]["weighted avg"]["f1-score"])
    assert read_json(shared.model_dir / "drbenchmark.json")["hyperparameters"]["optimizer"] == "muon"


def test_half_precision_is_computed_on_a_gpu_and_refused_elsewhere(run_recipe, tiny_bert, tmp_path):
    """`--half_precision true`: another run than the one in single precision, computed where the library can, and a run that stops with what is wrong elsewhere."""
    import torch
    import transformers

    plain = run_recipe("cas-cls", tiny_bert)
    assert plain.result["hyperparameters"]["half_precision"] is None
    assert "half_precision" not in read_json(plain.model_dir / "drbenchmark.json")["hyperparameters"] and "half_precision" not in (plain.model_dir / "README.md").read_text()

    # On the CPU, whatever the machine has: nothing is trained, and nothing is written
    on_cpu = run_recipe("cas-cls", tiny_bert, "--half_precision", "true", "--devices", "cpu")
    assert on_cpu.returncode != 0 and on_cpu.run_files == [] and "Traceback" not in on_cpu.log
    assert on_cpu.log.strip().splitlines()[-1] == ("`--half_precision true` computes with numbers of 16 bits on a GPU, and this run is computed on the CPU: "
                                                   "without the option, the run is the one in single precision.")

    half = run_recipe("cas-cls", tiny_bert, "--half_precision", "true")
    # A GPU of NVIDIA computes so for every version of the libraries, and the GPU of a Mac for the versions that know how
    of_a_mac = torch.backends.mps.is_available() and not torch.cuda.is_available()
    if torch.cuda.is_available() or (of_a_mac and half.returncode == 0):
        assert half_precision_of_the_library(tmp_path)
        result = half.result
        assert result["hyperparameters"]["half_precision"] is True and half.run_files[0].name != plain.run_files[0].name
        assert_score(result["metrics"]["weighted avg"]["f1-score"])
        shown = [line.split() for line in half.log.splitlines() if line.startswith("    half_precision ")]
        assert shown == [["half_precision", "true", "command", "line"]]
        # The model that the run keeps has the weights of any model, numbers of 32 bits, and says how it was fine-tuned
        from transformers import AutoModelForSequenceClassification
        assert str(AutoModelForSequenceClassification.from_pretrained(half.model_dir).dtype) == "torch.float32"
        assert read_json(half.model_dir / "drbenchmark.json")["hyperparameters"]["half_precision"] is True
        assert "\n- half_precision: True\n" in (half.model_dir / "README.md").read_text()
    else:
        assert half.returncode != 0 and half.run_files == [] and "Traceback" not in half.log
        said = half.log.strip().splitlines()[-1]
        if not of_a_mac:
            # Without a GPU, the run is on the CPU
            assert said == "`--half_precision true` computes with numbers of 16 bits on a GPU, and this run is computed on the CPU: without the option, the run is the one in single precision."
        elif not half_precision_of_the_library(tmp_path):
            # With the GPU of a Mac, an earlier version of transformers says that it does not know how
            assert said == (f"`--half_precision true`: transformers {transformers.__version__} only computes with numbers of 16 bits on a GPU of NVIDIA, "
                            "which this machine does not have. Without the option, the run is the one in single precision.")
        else:
            # Or accelerate and torch do, when the Trainer is created
            assert said.startswith("`--half_precision true`: the libraries that are installed do not compute with numbers of 16 bits on this machine (")
            assert said.endswith("). Without the option, the run is the one in single precision.")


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


@pytest.mark.parametrize("task", [task for task in ALL_TASKS if task.kind == "regr"], ids=task_ids)
def test_regression_keeps_the_checkpoint_with_the_highest_edrm(task, run_recipe, tiny_bert):
    """The model of a run of a similarity task is the one of the epoch whose EDRM, the score of the task, is the highest on the validation set.

    It was chosen on the RMSE of this set: the highest one, which the library that trains took for the best, then the lowest one.
    """
    # A high learning rate makes the scores clearly different from one epoch to the next
    run = run_recipe(task.name, tiny_bert, "--epochs", "3", "--learning_rate", "0.01")
    result, state = run.result, run.result["trainer_state"]
    epochs = [log for log in state["log_history"] if "eval_edrm" in log][:3]
    edrm, rmse = [log["eval_edrm"] for log in epochs], [log["eval_rmse"] for log in epochs]
    assert len(edrm) == 3 and max(edrm) > min(edrm) and all(0 <= value <= 1 for value in edrm) and all(value > 0 for value in rmse)
    assert state["best_metric"] == pytest.approx(max(edrm)) and state["best_metric"] != pytest.approx(min(edrm))
    assert result["validation"] == {"metric": "edrm", "score": state["best_metric"]}
    # The checkpoint of this epoch is the one that the run read again, and what it shows says which epoch it is
    best = edrm.index(max(edrm)) + 1
    assert state["best_model_checkpoint"].endswith(f"checkpoint-{best * state['global_step'] // 3}")
    assert f"* The model of epoch {best} is kept: edrm {max(edrm):.4f} on the validation set." in run.log.splitlines()
    # The run says which epoch it keeps: it is not a run of before, which kept another one
    assert result["hyperparameters"]["kept_epoch"] == "highest edrm"


@pytest.mark.parametrize("task", [task for task in ALL_TASKS if task.name in ("cas-cls", "diamed-cls", "frenchmedmcqa-cls", "parhaf-cls")], ids=task_ids)
def test_classification_keeps_the_checkpoint_with_the_highest_weighted_f1(task, run_recipe, tiny_bert):
    """The model of a run of a classification is the one of the epoch whose weighted F1, the score of its table, is the highest on the validation set.

    It was chosen on the accuracy of this set, which each epoch still shows.
    """
    run = run_recipe(task.name, tiny_bert, "--epochs", "3", "--learning_rate", "0.01")
    result, state = run.result, run.result["trainer_state"]
    # The evaluations of the epochs: the last one of the history is the one of the model that is kept, after the training. A task that
    # updates its weights every few batches (DiaMED) has fewer steps than batches, and an earlier version of the library ends its
    # training with them, before the third epoch
    epochs = [log for log in state["log_history"] if "eval_weighted_f1" in log][:-1]
    weighted, accuracy = [log["eval_weighted_f1"] for log in epochs], [log["eval_accuracy"] for log in epochs]
    assert len(weighted) in (2, 3) and all(0 <= value <= 1 for value in weighted + accuracy) and not any("eval_f1" in log for log in epochs)
    assert state["best_metric"] == pytest.approx(max(weighted)) and result["validation"] == {"metric": "weighted_f1", "score": state["best_metric"]}
    # The checkpoint of this epoch is the one that the run read again, and what it shows says which epoch it is: the first one of the highest score
    best = epochs[weighted.index(max(weighted))]
    assert state["best_model_checkpoint"].endswith(f"checkpoint-{best['step']}")
    assert f"* The model of epoch {best['epoch']:g} is kept: weighted f1 {max(weighted):.4f} on the validation set." in run.log.splitlines()
    # The run says which epoch it keeps: it is not a run of before, which chose it on its accuracy
    assert result["hyperparameters"]["kept_epoch"] == "highest weighted_f1"


@pytest.mark.parametrize("task_name, score, kept_epoch", [
    ("cas-cls", "accuracy", "highest accuracy"), ("cas-pos", "loss", "lowest loss"), ("quaero-ner_emea", "macro_f1", "highest macro_f1"),
    ("clister-regr", "rmse", "lowest rmse"), ("frenchmedmcqa-mcqa", "accuracy", "highest accuracy"), ("morfitt-cls", "f1_micro", "highest f1_micro"),
    # Questions that have one right answer, whose task chooses on their accuracy
    ("medexpqa-mcqa", "hamming_score", "highest hamming_score"),
])
def test_run_keeps_the_checkpoint_of_the_score_that_it_is_given(task_name, score, kept_epoch, run_recipe, tiny_bert):
    """`--selection_metric`: the model of the run is the one of the epoch whose score is the best on the validation set, the lowest one for a loss or an error, and the run says so."""
    run = run_recipe(task_name, tiny_bert, "--epochs", "3", "--learning_rate", "0.01", "--selection_metric", score)
    result, state = run.result, run.result["trainer_state"]
    # The evaluations of the epochs: the last one of the history is the one of the model that is kept, after the training
    epochs = [log for log in state["log_history"] if "eval_loss" in log][:-1]
    values = [log[f"eval_{score}"] for log in epochs]
    best = min(values) if kept_epoch.startswith("lowest") else max(values)
    assert len(values) in (2, 3) and state["best_metric"] == pytest.approx(best) and result["validation"] == {"metric": score, "score": state["best_metric"]}
    # The checkpoint of this epoch is the one that the run read again, and what it shows says which epoch it is: the first one of the best score
    kept = epochs[values.index(best)]
    assert state["best_model_checkpoint"].endswith(f"checkpoint-{kept['step']}")
    printed = run.log.splitlines()
    assert f"* The model of epoch {kept['epoch']:g} is kept: {score.replace('_', ' ')} {best:.4f} on the validation set." in printed
    # The line of each epoch has this score, also for a kind of task that names the ones of its lines: the star is the one of the model that is kept so far
    header = next(line for line in printed if line.startswith(" epoch  train loss    loss"))
    titles = [title.strip() for title in header.split("  ") if title.strip()]
    assert score.replace("_", " ") in titles
    if task_name == "frenchmedmcqa-mcqa":
        assert titles == ["epoch", "train loss", "loss", "hamming score", "exact match", "accuracy"]
    if task_name == "medexpqa-mcqa":
        # The accuracy of the questions that have one right answer, then the score that the run is given
        assert titles == ["epoch", "train loss", "loss", "accuracy", "hamming score"]
    lines = printed[printed.index(header) + 1:printed.index(header) + 1 + len(epochs)]
    so_far, starred = None, []
    for value in values:
        better = so_far is None or (value < so_far if kept_epoch.startswith("lowest") else value > so_far)
        starred.append(better)
        so_far = value if better else so_far
    assert [line.endswith("  *") for line in lines] == starred
    # The run says the score that it was given and the epoch that it keeps: it is another run than the one of the task
    hyperparameters = result["hyperparameters"]
    assert (hyperparameters["selection_metric"], hyperparameters["kept_epoch"]) == (score, kept_epoch)
    of_the_task = run_recipe(task_name, tiny_bert, "--epochs", "3", "--learning_rate", "0.01")
    assert of_the_task.result["hyperparameters"]["selection_metric"] is None and of_the_task.run_files[0].name != run.run_files[0].name
    # The card of the model that it kept says which score chose it
    assert f"the one that has the best `{score}`\non the validation set ({best:.4f})." in (run.model_dir / "README.md").read_text(encoding="utf-8")


def test_run_that_is_given_the_score_of_its_task_is_the_run_of_the_task(run_recipe, tiny_bert):
    """`--selection_metric` with the score that the task chooses its model on: the same run, under the same name, which keeps the same epoch."""
    # The accuracy of the questions that have one right answer is the score of their tasks
    for task_name, score in (("cas-cls", "weighted_f1"), ("quaero-ner_emea", "overall_accuracy"), ("cas-pos", "overall_f1"), ("medexpqa-mcqa", "accuracy"),
                             ("frbmedqa-mcqa", "accuracy")):
        of_the_task = run_recipe(task_name, tiny_bert, "--epochs", "2")
        given = run_recipe(task_name, tiny_bert, "--epochs", "2", "--selection_metric", score)
        assert given.run_files[0].name == of_the_task.run_files[0].name
        assert given.result["validation"]["metric"] == of_the_task.result["validation"]["metric"] == score
        assert given.result["hyperparameters"]["kept_epoch"] == of_the_task.result["hyperparameters"]["kept_epoch"]
        assert (given.result["hyperparameters"]["selection_metric"], of_the_task.result["hyperparameters"]["selection_metric"]) == (score, None)


def test_score_that_the_training_of_a_task_of_one_s_own_does_not_compute_stops_its_run(run_recipe, tiny_bert, tmp_path):
    """A classification of one's own whose examples have several labels, which its name does not say: it may be given the scores of several labels, and its training says the ones that it computes."""
    import yaml

    file = tmp_path / "cls.yaml"
    file.write_text(yaml.safe_dump({**Task("morfitt-cls").config, "task": "mine-cls"}), encoding="utf-8")
    run = run_recipe("morfitt-cls", tiny_bert, "--config", str(file), "--epochs", "2", "--selection_metric", "f1_micro")
    result = run.result
    assert (result["hyperparameters"]["task"], result["hyperparameters"]["kept_epoch"], result["validation"]["metric"]) == ("mine-cls", "highest f1_micro", "f1_micro")
    # The weighted F1 of one class is a score of the kind that its name says, and not one that its training computes: the run stops once its
    # first epoch is evaluated, with any version of the library, and says what it may be given
    run = run_recipe("morfitt-cls", tiny_bert, "--config", str(file), "--epochs", "2", "--selection_metric", "weighted_f1")
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert ("`weighted_f1` is not a score that the training of mine-cls computes on its validation set: it computes f1_macro, f1_micro, f1_weighted, accuracy, roc, loss. "
            "The model of a run is chosen on one of them.") in run.log
    # The same score is refused to the task of the benchmark before anything is loaded: what its training computes is known
    run = run_recipe("morfitt-cls", tiny_bert, "--selection_metric", "weighted_f1")
    assert run.returncode == 1 and "Training: " not in run.log and "is not a score that the training of morfitt-cls computes on its validation set. " in run.log


def test_score_that_a_run_is_given_and_does_not_compute_stops_it_before_it_trains(run_recipe, tiny_bert):
    """A score that the training of the task does not compute on its validation set, or that is not one of its test set: the script says which ones there are, and loads nothing."""
    run = run_recipe("cas-cls", tiny_bert, "--selection_metric", "overall_f1")
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log and "Training: " not in run.log
    assert run.log.strip().splitlines()[-1] == ("`selection_metric`: 'overall_f1' is not a score that the training of cas-cls computes on its validation set. "
                                                "The model of a run is chosen on one of them: accuracy, weighted_f1, precision, recall, loss.")
    run = run_recipe("cas-cls", tiny_bert, "--main_metric", "overall_f1")
    assert run.returncode == 1 and run.run_files == [] and "Traceback" not in run.log
    assert run.log.strip().splitlines()[-1] == ("`main_metric`: 'overall_f1' is not a score of cas-cls. The main score of this task is one of the scores of its test set: "
                                                "macro_f1, weighted_f1, accuracy.")


@pytest.mark.parametrize("task_name, score, shown", [
    ("cas-cls", "accuracy", ["accuracy", "macro f1", "weighted f1"]), ("cas-cls", "weighted_f1", ["weighted f1", "macro f1"]),
    ("cas-pos", "overall_recall", ["overall recall", "overall f1", "overall accuracy"]), ("frenchmedmcqa-mcqa", "exact_match", ["exact match", "hamming score"]),
    # Questions that have one right answer: one of the two scores of the other questions, before their accuracy
    ("medexpqa-mcqa", "hamming_score", ["hamming score", "accuracy"]),
])
def test_run_shows_the_main_score_of_its_task_first(task_name, score, shown, run_recipe, tiny_bert, synthetic_data):
    """`--main_metric`: the scores of the test set start with the main score of the task. The run is the one of the task: it computes the same scores, under the same name."""
    run, of_the_task = run_recipe(task_name, tiny_bert, "--main_metric", score), run_recipe(task_name, tiny_bert)
    assert run.run_files[0].name == of_the_task.run_files[0].name and run.result["hyperparameters"]["main_metric"] == score
    assert of_the_task.result["hyperparameters"]["main_metric"] is None and set(run.result["metrics"]) == set(of_the_task.result["metrics"])

    def scores_shown(printed):
        first = next(index for index, line in enumerate(printed) if line.startswith("Test set: "))
        last = next(index for index, line in enumerate(printed) if line.startswith("Results: "))
        return [line.strip().rsplit("  ", 1)[0].strip() for line in printed[first + 1:last]], [float(line.split()[-1]) for line in printed[first + 1:last]]

    names, values = scores_shown(run.log.splitlines())
    assert names == shown
    kept = registry_of_scores().every_score_of(task_name, run.result["metrics"])
    assert values == [pytest.approx(kept[name.replace(" ", "_")], abs=1e-4) for name in names]
    # Without it, the scores that are kept of the kind of the task, in their order
    assert scores_shown(of_the_task.log.splitlines())[0] == [name.replace("_", " ") for name in registry_of_scores().scores_of(task_name, run.result["metrics"])]

    # Started again with a main score, the run is not computed again: it shows the scores of its results, this one first. A score that is not
    # the first one of the kind of the task: a run that is given none shows that one first
    arguments = ["--data_dir", f"{synthetic_data}/", "--output_dir", f"{run.directory / 'models'}/", "--run_dir", f"{run.directory / 'runs'}/",
                 "--offline", "True", "--seed", "0", "--epochs", "1"]
    first = scores_shown(of_the_task.log.splitlines())[0][0].replace(" ", "_")
    other = [name for name in registry_of_scores().may_be_main(task_name) if name != first][-1]
    again = run_command(Task(task_name).command(tiny_bert) + arguments + ["--main_metric", other], cwd=run.directory)
    assert again.returncode == 0 and f"This configuration was already computed (seed: 0, model: {tiny_bert})." in again.stdout, again.stdout + again.stderr
    assert scores_shown(again.stdout.splitlines())[0][0] == other.replace("_", " ")


def registry_of_scores():
    from drbenchmark.metrics import registry

    return registry


@pytest.fixture(scope="module")
def without_validation(tmp_path_factory):
    """The corpora of a few tasks, each with its training set and its test set alone: a directory of corpora, as `--data_dir` reads one."""
    from datasets import DatasetDict

    root = tmp_path_factory.mktemp("without_validation")
    for task_name in WITHOUT_VALIDATION:
        task = Task(task_name)
        subset = None if task.subset in (None, "None") else task.subset
        dataset = synthetic.dataset_of(task.recipe, task.subset)
        synthetic.save(DatasetDict({split: dataset[split] for split in ("train", "test")}), root, task.recipe, subset)
    return root


# One task of each kind, and the one whose corpus has a column of classes next to the labels of its words
WITHOUT_VALIDATION = ("cas-cls", "quaero-ner_emea", "pxcorpus-ner", "clister-regr", "morfitt-cls", "frenchmedmcqa-mcqa")


@pytest.mark.parametrize("task_name", WITHOUT_VALIDATION)
def test_run_of_a_corpus_without_a_validation_set_keeps_the_model_of_its_last_epoch(task_name, run_recipe, tiny_bert, without_validation):
    """A corpus may have a training set and a test set alone: a run evaluates nothing while it trains, keeps the model of its last epoch, and scores it on the test set."""
    run = run_recipe(task_name, tiny_bert, "--epochs", "2", "--data_dir", f"{without_validation}/")
    result, printed = run.result, run.log.splitlines()
    # No score chose the model, and none of the validation set was computed
    assert result["validation"] is None
    history = result["trainer_state"]["log_history"]
    assert not [entry for entry in history if any(name.startswith("eval_") for name in entry)] and result["trainer_state"]["best_metric"] is None
    assert [entry["epoch"] for entry in history if "loss" in entry] == [1.0, 2.0]
    # What the run shows: the loss of each epoch, and which model it keeps
    header = printed.index(" epoch  train loss")
    assert [line.split()[0] for line in printed[header + 1:header + 3]] == ["1", "2"] and printed[header + 3] == ""
    assert printed[header + 4] == "* The model of the last epoch is kept: the corpus has no validation set to choose another one on."
    assert not [line for line in printed if "validation set (" in line]
    # The scores of the test set are the ones of any run, and the model is kept where a run keeps its model
    with_one = run_recipe(task_name, tiny_bert, "--epochs", "2")
    assert set(result["metrics"]) == set(with_one.result["metrics"]) and result["predictions"]["identifiers"] == with_one.result["predictions"]["identifiers"]
    assert with_one.result["validation"]["score"] is not None
    description = read_json(run.model_dir / "drbenchmark.json")
    assert description["validation"] is None and description["metrics"] == result["metrics"]
    card = (run.model_dir / "README.md").read_text()
    assert "the one of its last epoch, since its corpus has no validation set" in card and "on the validation set (" not in card
    # No checkpoint is left, as for any run
    assert not list(run.model_dir.parent.glob("*.checkpoints"))
    # The same arguments: the same name as the run on the corpus that has a validation set, in another directory of runs
    assert run.run_files[0].name == with_one.run_files[0].name


def test_training_on_a_corpus_without_a_validation_set_is_shared_between_processes(run_recipe, tiny_bert, without_validation, monkeypatch):
    """Two processes train together and evaluate nothing: the run takes the model of their last epoch, and what they left of their training."""
    monkeypatch.setenv("DRBENCHMARK_DISTRIBUTED_ON_CPU", "1")
    options = ("--epochs", "2", "--batch_size", "4", "--learning_rate", "0.01", "--data_dir", f"{without_validation}/")
    shared = run_recipe("cas-cls", tiny_bert, *options, "--devices", "2", "--strategy", "ddp")
    result = shared.result
    assert result["hardware"] == {"device": "cpu", "gpus": [], "processes": 2, "strategy": "ddp"} and result["validation"] is None
    state = result["trainer_state"]
    assert (state["epoch"], state["train_batch_size"]) == (2, 2) and not [entry for entry in state["log_history"] if "eval_loss" in entry]
    alone = run_recipe("cas-cls", tiny_bert, *options)
    assert result["predictions"]["identifiers"] == alone.result["predictions"]["identifiers"] and len(result["predictions"]["system_predictions"]) == N_TEST
    # The model of the run, and nothing else of its training
    assert names(shared.directory / "models") == [shared.run_files[0].stem]
    assert sorted(path.name for path in shared.model_dir.iterdir()) == sorted(path.name for path in alone.model_dir.iterdir())


def test_decoder_is_trained_on_a_corpus_without_a_validation_set(run_recipe, tiny_decoder, without_validation):
    """The small matrices of a decoder are the ones of its last epoch when no validation set chooses another one: they are kept, and the model answers the test set with them."""
    run = run_recipe("cas-cls", tiny_decoder, "--architecture", "decoder", "--method", "lora", "--epochs", "2", "--data_dir", f"{without_validation}/")
    result = run.result
    assert result["validation"] is None and not [entry for entry in result["trainer_state"]["log_history"] if "eval_loss" in entry]
    assert "* The model of the last epoch is kept: the corpus has no validation set to choose another one on." in run.log.splitlines()
    assert len(result["answers"]["texts"]) == N_TEST and (run.model_dir / "adapter_config.json").is_file()
    card = (run.model_dir / "README.md").read_text()
    assert "These weights are the ones that the run answered its test set with: the ones of its last epoch, since its corpus has no validation set" in card
    assert "on the validation set" not in card and read_json(run.model_dir / "drbenchmark.json")["validation"] is None


def test_predictions_with_the_model_of_a_corpus_without_a_validation_set(run_recipe, tiny_bert, without_validation):
    """The model of a run that has no validation score is taken as any model that a run kept: by its directory."""
    run = run_recipe("cas-cls", tiny_bert, "--epochs", "2", "--data_dir", f"{without_validation}/")
    completed = python_m("drbenchmark.predict.cli", "--model-dir", run.model_dir, "le patient présente une douleur", cwd=run.directory)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.strip() in synthetic.NEGATION_CLASSES


@pytest.mark.parametrize("task, metric, said", [
    ("morfitt-cls", "f1_weighted", None), ("deft2021-cls", "f1_weighted", None),
    ("frenchmedmcqa-mcqa", "hamming_score", "highest hamming_score"), ("mediqal-mcqa_mcqu", "accuracy", None), ("frbmedqa-mcqa", "accuracy", None),
])
def test_tasks_that_are_not_a_classification_choose_their_epoch_on_their_own_score(task, metric, said, run_recipe, tiny_bert):
    """Several labels for an example: the weighted F1 of the labels, as before. The questions that are answered as classes are: their Hamming score, or their accuracy for the ones that have one right answer, and not the weighted F1 of their classes."""
    result = run_recipe(task, tiny_bert, "--epochs", "2").result
    assert result["validation"]["metric"] == metric and result["hyperparameters"]["kept_epoch"] == said
    assert result["validation"]["score"] == pytest.approx(max(log[f"eval_{metric}"] for log in result["trainer_state"]["log_history"] if f"eval_{metric}" in log))


@pytest.fixture(scope="module")
def bert_that_scores_above_the_scale(tiny_bert, tmp_path_factory):
    """The tiny BERT with a head that gives a score, whose first scores are far above the highest one: a short training leaves them there."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = tmp_path_factory.mktemp("models") / "tiny-bert-above-the-scale"
    model = AutoModelForSequenceClassification.from_pretrained(tiny_bert, num_labels=1)
    with torch.no_grad():
        model.classifier.bias.fill_(7.0)
    model.save_pretrained(path)
    AutoTokenizer.from_pretrained(tiny_bert).save_pretrained(path)
    return path


@pytest.mark.filterwarnings("ignore:An input array is constant")
@pytest.mark.parametrize("task", [task for task in ALL_TASKS if task.kind == "regr"], ids=task_ids)
def test_edrm_of_a_run_brings_the_scores_of_its_model_back_between_the_lowest_and_the_highest_ones(task, run_recipe, bert_that_scores_above_the_scale):
    """A model predicts a number, which nothing holds between 0 and 5: a score that is outside is the nearest of the two for the EDRM, and no longer an answer that is missing."""
    from drbenchmark.metrics import similarity

    result = run_recipe(task.name, bert_that_scores_above_the_scale).result
    predictions = result["predictions"]
    identifiers, references, predicted = predictions["identifiers"], predictions["real_labels"], predictions["system_predictions"]
    # The scores are written as the model predicts them: all of them above the highest one here
    assert references == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] and all(score > similarity.HIGHEST for score in predicted), predicted
    # Each of them is the highest score for the EDRM: a pair has what the highest score has for it, and the pair whose score is 5 has everything
    assert result["metrics"]["EDRM"] == pytest.approx(sum(reference / 5 for reference in references) / len(references)) == pytest.approx(0.5)
    assert result["metrics"]["EDRM"] == pytest.approx(similarity.scores(identifiers, references, [similarity.bounded(score) for score in predicted])["EDRM"])
    # Counted as answers that are missing, as they were, they had nothing
    assert similarity.edrm(dict(zip(identifiers, references)), {}) == 0.0
    # The correlation is the one of the scores as they are predicted
    as_predicted = similarity.spearman_correlation(dict(zip(identifiers, references)), dict(zip(identifiers, predicted)))[0]
    assert result["metrics"]["spearman_correlation_coef"] == pytest.approx(as_predicted, nan_ok=True)


def expected_labels(task):
    """The names of the outputs of a model of a task: the classes of the column of its dataset that the model learns."""
    features = synthetic.dataset_of(task.recipe, task.subset)["train"].features
    if task.kind in ("pos", "ner"):
        return features["pos_tags" if task.kind == "pos" else "ner_tags"].feature.names
    if task.kind == "regr":
        return ["LABEL_0"]
    for column in ("label", "correct_cible", "icd-10", "number_correct_answers", "specialty"):
        if column in features:
            return features[column].names
    return features["specialities"].feature.names


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_names_of_the_classes_are_saved_with_the_model(task, run_recipe, tiny_bert):
    """Without them a prediction is a number, which only the dataset explains."""
    config = read_json(run_recipe(task.name, tiny_bert).model_dir / "config.json")
    names = [config["id2label"][str(index)] for index in range(len(config["id2label"]))]
    if task.kind == "mcqa":
        # The sets of answers that the script of the task gives as the classes of its model
        script = load_module("drbenchmark_script_of_" + task.name.replace("-", "_"), task.scripts_dir / task.script)
        if script.TASK.labels is None:
            # The numbers of the candidates of a question, which are the classes of a column of its dataset
            assert names == synthetic.dataset_of(task.recipe, task.subset)["train"].features[script.TASK.label_column].names
        else:
            assert names == list(script.TASK.labels)
        assert len(names) == len(set(names))
        if task.recipe == "frenchmedmcqa":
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
        "script": "recipes/fr/quaero/scripts/ner.py",
        "inputs": {"tokens": "words"},
        "labels": synthetic.UMLS_TAGS,
        "max_length": hyperparameters["max_position_embeddings"],
        "hyperparameters": {
            name: hyperparameters[name]
            for name in ("epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "train_ratio")
        },
        "validation": {"metric": "overall_accuracy", "score": result["trainer_state"]["best_metric"]},
        "metrics": result["metrics"],
        "environment": result["environment"],
        "hardware": result["hardware"],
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
        "token classification, on the dataset `DrBenchmark/QUAERO` (subset `emea`)", "with the seed 0", "the best `overall_accuracy`",
        f"| overall_f1 | {result['metrics']['overall_f1']:.4f} |", "- learning_rate: ", "- at most 512 sub-word tokens per example",
        "The model reads `tokens` (the words of a sentence).", "`recipes/fr/quaero/scripts/ner.py`",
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
