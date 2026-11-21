"""Tests of the tools that work on the results of the runs (`drbenchmark.tools`)."""

import ast
import json
import os
import re
import shutil
import statistics

import pandas
import pytest

from helpers import ALL_TASKS, PACKAGE, REPO, Runs, copy_package, python_m, read_json, run_tool, run_without_slurm

from drbenchmark import protocol
from drbenchmark.tools import cli as tools_cli

# The names of the tools for the command, `python -m drbenchmark.tools.cli <tool>`
TOOLS = sorted(tools_cli.TOOLS)


def file_of(tool):
    """The file of a tool, from the directory of the tools: `scores/collect_and_average_scores.py`."""
    return tools_cli.TOOLS[tool].replace(".", "/") + ".py"


# Metrics collected by the tool `collect-and-average-scores` for each kind of task
COLLECTED_METRICS = {
    "pos": {"overall_f1", "overall_accuracy"},
    "ner": {"overall_f1", "overall_accuracy"},
    "cls": {"macro_f1", "weighted_f1"},
    "mcqa": {"hamming_score", "exact_match"},
    "regr": {"edrm", "spearman_correlation_coef"},
}


def results_key(task):
    """Key of a task in `reports/results.json`, for the runs on the whole training set."""
    return f"{task.recipe}|{task.name.split('-')[1]}|1.0"


# Functions whose first argument is the path of a file or of a directory
PATH_FUNCTIONS = {"open", "makedirs", "listdir", "glob", "savefig", "to_excel", "to_csv", "read_csv", "read_excel"}


def beginning_of_literal(node):
    """What a string written in the code starts with: a constant, or the first part of an f-string."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return node.values[0].value
    return None


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_does_not_use_a_path_relative_to_the_current_directory(tool):
    """The tools find the files of the repository with `drbenchmark.paths`: they can be run from any directory."""
    relative_paths = []
    for node in ast.walk(ast.parse((PACKAGE / "tools" / file_of(tool)).read_text())):
        if isinstance(node, ast.Call) and node.args:
            function = getattr(node.func, "id", getattr(node.func, "attr", None))
            path = beginning_of_literal(node.args[0])
            if function in PATH_FUNCTIONS and path is not None and not os.path.isabs(path):
                relative_paths.append(f"line {node.lineno}: {function}({path!r}")
    assert not relative_paths


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_does_nothing_when_it_is_imported(tool):
    """The work of a tool is in its function `main`, which the command calls: it has options and can be tested."""
    tree = ast.parse((PACKAGE / "tools" / file_of(tool)).read_text())
    work = [f"line {node.lineno}" for node in tree.body if isinstance(node, (ast.For, ast.While, ast.With))]
    assert not work
    assert "main" in [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]


@pytest.mark.parametrize("tool", TOOLS)
def test_tool_is_documented(tool):
    """The README of the tools says what each tool does."""
    assert f"[{tool}](./{file_of(tool)})" in (PACKAGE / "tools" / "README.md").read_text()


def test_tools_are_listed_by_family():
    """Without a tool, or with `--help`, the command lists the tools."""
    for arguments in ([], ["--help"]):
        completed = python_m("drbenchmark.tools.cli", *arguments)
        assert completed.returncode == 0, completed.stderr[-3000:]
        lines = completed.stdout.splitlines()
        assert lines[0] == "usage: python -m drbenchmark.tools.cli TOOL [options of the tool]"
        assert [line.strip() for line in lines if line.startswith("  ")] == list(tools_cli.TOOLS)
        assert [line for line in lines if line.endswith(":")] == ["scores:", "runs:", "analysis:"]


def test_unknown_tool_is_refused():
    completed = python_m("drbenchmark.tools.cli", "nothing")
    assert completed.returncode == 1 and completed.stdout == ""
    assert completed.stderr.startswith("nothing is not a tool.\n\nusage: ") and "  collect-and-average-scores\n" in completed.stderr


def test_every_tool_has_a_name_for_the_command():
    """The modules of the three families are the tools of the command: each has the name of its file."""
    families = sorted(path.name for path in (PACKAGE / "tools").iterdir() if path.is_dir() and path.name != "__pycache__")
    assert families == ["analysis", "runs", "scores"]
    modules = sorted(f"{family}.{path.stem}" for family in families for path in (PACKAGE / "tools" / family).glob("*.py") if path.stem != "__init__")
    assert sorted(tools_cli.TOOLS.values()) == modules
    assert all(name == module.split(".")[1].replace("_", "-") for name, module in tools_cli.TOOLS.items())
    # Nothing else in the directory of the tools: its command and what describes it
    assert sorted(path.name for path in (PACKAGE / "tools").glob("*.*") if not path.name.startswith(".")) == ["README.md", "__init__.py", "cli.py"]


@pytest.fixture(scope="module")
def results_repository(run_recipe, tiny_bert, tmp_path_factory):
    """A copy of the layout of the repository, with the tools and one run of every task."""
    repository = tmp_path_factory.mktemp("results")
    copy_package(repository)
    for task in ALL_TASKS:
        run = run_recipe(task.name, tiny_bert)
        run.check()
        runs_directory = repository / "runs" / task.name
        runs_directory.mkdir(parents=True, exist_ok=True)
        for run_file in run.run_files:
            shutil.copy(run_file, runs_directory)
    return repository


@pytest.mark.e2e
def test_collect_and_average_scores(results_repository, tiny_bert, tmp_path):
    # The tool is run from another directory: it must find the results in its repository
    completed = run_tool("collect-and-average-scores", results_repository, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert not list(tmp_path.iterdir())

    results = read_json(results_repository / "reports" / "results.json")
    averages = read_json(results_repository / "reports" / "overall_averaged_metrics.json")
    assert list(results) == list(averages) == [str(tiny_bert)]

    expected = {results_key(task): COLLECTED_METRICS[task.kind] for task in ALL_TASKS}
    for scores in (results[str(tiny_bert)], averages[str(tiny_bert)]):
        assert {key: set(metrics) for key, metrics in scores.items()} == expected
    # One run per task
    assert all(len(values) == 1 for metrics in results[str(tiny_bert)].values() for values in metrics.values())


@pytest.mark.e2e
def test_build_excel_table_of_scores(results_repository, tmp_path):
    assert run_tool("collect-and-average-scores", results_repository, cwd=tmp_path).returncode == 0
    completed = run_tool("build-excel-table-of-scores", results_repository, "--nb-run", "1", "--csv", cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]

    lines = completed.stdout.strip().splitlines()
    assert lines[0].startswith("dataset,task,metric")
    # One line per score shown on the benchmark: every task but DEFT-2019,
    # and two scores for the question answering and similarity tasks
    two_scores = sum(task.kind in ("mcqa", "regr") for task in ALL_TASKS)
    assert len(lines) - 1 == len(ALL_TASKS) - 1 + two_scores

    # A path given on the command line is relative to the current directory, as usual
    shutil.copy(results_repository / "reports" / "results.json", tmp_path / "copy.json")
    with_path = run_tool(
        "build-excel-table-of-scores", results_repository, "--nb-run", "1", "--csv", "--results", "copy.json", cwd=tmp_path,
    )
    assert with_path.returncode == 0, with_path.stderr[-3000:]
    assert with_path.stdout == completed.stdout


@pytest.mark.e2e
def test_report_collects_counts_and_builds_the_table(results_repository, tiny_bert, tmp_path):
    """One command for three tools: the scores are collected, the runs are counted and the table is built."""
    completed = run_tool("report", results_repository, "--nb-run", "1", "--csv", cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    # The standard output only has the table, as the tool that builds it prints it
    table = run_tool("build-excel-table-of-scores", results_repository, "--nb-run", "1", "--csv", cwd=tmp_path)
    assert completed.stdout == table.stdout and completed.stdout.startswith("dataset,task,metric,")
    for said in ("== The scores of the runs\nReading run results...", "Dumping to reports/results.json\n",
                 "\n== The scores that do not come from 1 runs\nEvery score comes from 1 runs.\n", "\n== The table of the benchmark\n"):
        assert said in completed.stderr, said
    assert not list(tmp_path.iterdir())

    # Without `--csv`, the table is an Excel file, and everything is said on the standard output
    completed = run_tool("report", results_repository, "--nb-run", "2", cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert lines[0] == "== The scores of the runs" and "== The table of the benchmark" in lines
    # One run of each task: no score comes from two
    first = lines.index("== The scores that do not come from 2 runs")
    listed = lines[first + 1:lines.index("== The table of the benchmark") - 1]
    assert f"{tiny_bert}  ->  cas|pos|1.0  ->  overall_f1  ->  1" in listed
    assert len(listed) == sum(len(COLLECTED_METRICS[task.kind]) for task in ALL_TASKS)
    assert (results_repository / "reports" / "overall_results_2runs.xlsx").is_file()


def test_report_stops_when_the_scores_cannot_be_collected(runs):
    runs.write_run("first")
    runs.write_run("second", epochs=10)
    completed = run_tool("report", runs.repository, cwd=runs.elsewhere)
    assert completed.returncode == 1 and "cannot be averaged: their runs were not trained in the same way." in completed.stderr
    assert completed.stdout.splitlines()[0] == "== The scores of the runs" and "== The table of the benchmark" not in completed.stdout
    assert not list(runs.reports.glob("*"))

    # The difference is accepted as the first tool accepts it
    completed = run_tool("report", runs.repository, "--ignore", "epochs", "--nb-run", "2", cwd=runs.elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "Every score comes from 2 runs." in completed.stdout.splitlines()
    assert sorted(path.name for path in runs.reports.glob("*")) == [
        "overall_averaged_metrics.json", "overall_results_2runs.xlsx", "overall_std_metrics.json", "results.json",
    ]


class RunsRepository:
    """A copy of the tools in a directory where runs are written by hand, to run `collect-and-average-scores` on them."""

    def __init__(self, directory):
        self.repository = directory / "repository"
        self.repository.mkdir()
        copy_package(self.repository)
        self.elsewhere = directory / "elsewhere"
        self.elsewhere.mkdir()
        self.reports = self.repository / "reports"

    def write_run(self, name, *, task="morfitt-cls", updates_per_epoch=None, scores=(0.5, 0.25), environment=None, sources=None,
                  **hyperparameters):
        """Write the results of a run of a classification task, as its training script does.

        The hyper-parameters are the ones the first scripts wrote: `hyperparameters`
        replaces them or adds the ones of the later scripts. The state of the trainer
        and the versions that computed the run, which the first scripts did not write
        either, are given by `updates_per_epoch` and by `environment`.
        """
        run = {
            "hyperparameters": {
                "task": task, "model_name": "../../../models/some_model", "fewshot": 1.0, "epochs": 35,
                "batch_size": 12, "learning_rate": 2e-05, "weight_decay": 0.01, "max_position_embeddings": 512,
                **hyperparameters,
            },
            "metrics": {"macro avg": {"f1-score": scores[0]}, "weighted avg": {"f1-score": scores[1]}},
        }
        if updates_per_epoch is not None:
            epochs = run["hyperparameters"]["epochs"]
            run["trainer_state"] = {"epoch": float(epochs), "global_step": updates_per_epoch * epochs}
        if environment is not None:
            run["environment"] = environment
        if sources is not None:
            run["sources"] = sources
        runs_directory = self.repository / "runs" / task
        runs_directory.mkdir(parents=True, exist_ok=True)
        (runs_directory / f"{name}.json").write_text(json.dumps(run))

    def collect_and_average_scores(self, *arguments):
        return run_tool("collect-and-average-scores", self.repository, *arguments, cwd=self.elsewhere)

    def results(self):
        return read_json(self.reports / "results.json")


@pytest.fixture
def runs(tmp_path):
    return RunsRepository(tmp_path)


def test_runs_trained_in_the_same_way_are_averaged(runs):
    """The seed, the location of the files and what is kept of a run are what distinguishes the runs of a task."""
    runs.write_run("first", scores=(0.5, 0.25), seed=1, run_dir="../runs/", offline=True)
    # A run that did not keep its model: the first scripts always kept it, and did not say so
    runs.write_run("second", scores=(1.0, 0.75), seed=2, run_dir="/somewhere/else/", offline=False, keep_model=False)

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert {metric: sorted(values) for metric, values in runs.results()["some/model"]["morfitt|cls|1.0"].items()} == {
        "macro_f1": [0.5, 1.0], "weighted_f1": [0.25, 0.75],
    }
    averages = read_json(runs.reports / "overall_averaged_metrics.json")
    assert averages["some/model"]["morfitt|cls|1.0"] == {"macro_f1": 0.75, "weighted_f1": 0.5}


def test_standard_deviation_of_the_runs(runs):
    """The scores of the runs of a task are averaged: their standard deviation says how much they differ."""
    macro, weighted = [0.5, 0.75, 0.25, 1.0], [0.25, 0.5, 0.5, 0.25]
    for seed, scores in enumerate(zip(macro, weighted)):
        runs.write_run(f"seed_{seed}", scores=scores, seed=seed)
    # A task that has one run has no standard deviation
    runs.write_run("alone", task="deft2021-cls", scores=(0.5, 0.25))

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    deviations = read_json(runs.reports / "overall_std_metrics.json")
    # The one of a sample: n - 1
    expected = {"macro_f1": statistics.stdev(macro), "weighted_f1": statistics.stdev(weighted)}
    assert deviations["some/model"]["morfitt|cls|1.0"] == pytest.approx(expected)
    assert deviations["some/model"]["deft2021|cls|1.0"] == {"macro_f1": None, "weighted_f1": None}
    # The averages are the ones of the same tasks
    assert {model: set(tasks) for model, tasks in deviations.items()} == {
        model: set(tasks) for model, tasks in read_json(runs.reports / "overall_averaged_metrics.json").items()
    }
    average, deviation = round(100 * statistics.mean(weighted), 2), round(100 * expected["weighted_f1"], 2)

    # The table of the benchmark: the score of a classification task is its weighted F1
    def table(*arguments):
        completed = run_tool("build-excel-table-of-scores", runs.repository, *arguments, cwd=runs.elsewhere)
        assert completed.returncode == 0, completed.stderr[-3000:]
        return completed.stdout.splitlines()

    lines = table("--csv")
    assert lines[0] == "dataset,task,metric,some/model"
    assert f"MorFITT,Multi-Label CLS,wF1,{average}" in lines
    lines = table("--csv", "--std")
    assert lines[0] == "dataset,task,metric,some/model,some/model (std)"
    assert f"MorFITT,Multi-Label CLS,wF1,{average},{deviation}" in lines

    # The Excel file: the averages in its first sheet, as before, and the standard deviations in a second one
    table()
    sheets = pandas.read_excel(runs.reports / "overall_results_4runs.xlsx", sheet_name=None)
    assert list(sheets) == ["Sheet1", "std"]
    for name, value in (("Sheet1", average), ("std", deviation)):
        (row,) = [row for _, row in sheets[name].iterrows() if row["dataset"] == "MorFITT"]
        assert row["some/model"] == pytest.approx(value)
    # The task that has less than 4 runs is not in the table
    assert all(sheets["Sheet1"]["some/model"].isna() == (sheets["Sheet1"]["dataset"] != "MorFITT"))

    # The LaTeX table
    def latex(*arguments):
        completed = run_tool("build-latex-table-of-scores", runs.repository, "--models", "some/model", *arguments, cwd=runs.elsewhere)
        assert completed.returncode == 0, completed.stderr[-3000:]
        return completed.stdout

    assert f"& CLS & {average} \\\\" in latex()
    with_deviations = latex("--std")
    assert f"& CLS & {average} {{\\scriptsize $\\pm$ {deviation}}} \\\\" in with_deviations
    # No standard deviation for the task that has one run
    assert "& CLS & 25.0 \\\\" in with_deviations
    assert latex("--std", str(runs.reports / "overall_std_metrics.json")) == with_deviations


def test_runs_computed_from_another_corpus_or_another_model_are_not_averaged(runs):
    """The same arguments do not always read the same examples, nor the same model: the runs say what they were computed from."""
    def sources(fingerprint, revision):
        return {"corpus": {"corpus": "MORFITT", "fingerprint": fingerprint}, "model": {"name": "some/model", "revision": revision}}

    runs.write_run("first", seed=0, sources=sources("sha256:aaa", "0123abc"))
    runs.write_run("second", seed=1, sources=sources("sha256:aaa", "0123abc"))
    # What a run does not say is not known to differ: a run of the earlier scripts, and a model that has no revision
    runs.write_run("earlier", seed=2)
    runs.write_run("directory", seed=3, sources=sources("sha256:aaa", None))
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert len(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == 4

    runs.write_run("other_corpus", seed=4, sources=sources("sha256:bbb", "0123abc"))
    runs.write_run("other_model", seed=5, sources=sources("sha256:aaa", "4567def"))
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert (
        "    corpus_fingerprint (the examples of the corpus that the run read)\n"
        "        sha256:aaa: 4 run(s)\n"
        "            runs/morfitt-cls/directory.json\n            runs/morfitt-cls/first.json\n"
        "            runs/morfitt-cls/other_model.json\n            runs/morfitt-cls/second.json\n"
        "        sha256:bbb: 1 run(s)\n            runs/morfitt-cls/other_corpus.json\n"
    ) in completed.stderr
    assert (
        "    model_revision (the commit, on the HuggingFace Hub, of the model that the run fine-tuned)\n"
        "        0123abc: 3 run(s)\n"
    ) in completed.stderr
    assert "accept these differences with: --ignore corpus_fingerprint model_revision" in completed.stderr

    assert runs.collect_and_average_scores("--ignore", "corpus_fingerprint").returncode == 1
    completed = runs.collect_and_average_scores("--ignore", "corpus_fingerprint", "model_revision")
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert len(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == 6


def test_versions_that_differ_between_the_runs_are_listed(runs):
    """The runs say which versions of the code and of the libraries computed them: the tool lists the ones that differ."""
    recent = {"python": "3.12.1", "transformers": "4.57.6", "torch": "2.15.0", "commit": "a" * 40, "modified": False}
    runs.write_run("first", seed=0, environment=recent)
    runs.write_run("second", seed=1, environment=recent)

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "not all computed with the same versions" not in completed.stdout

    # Another version of transformers, and scripts that were changed after another commit
    runs.write_run("third", seed=2, environment={**recent, "transformers": "4.40.0", "commit": "b" * 40, "modified": True})
    # A run of the first scripts, which did not write their versions
    runs.write_run("fourth", seed=3)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "\n".join([
        "The runs were not all computed with the same versions:",
        "  code of the repository: aaaaaaa (2 runs), bbbbbbb with changes (1 run), unknown (1 run)",
        "  python: 3.12.1 (3 runs), unknown (1 run)",
        "  torch: 2.15.0 (3 runs), unknown (1 run)",
        "  transformers: 4.57.6 (2 runs), 4.40.0 (1 run), unknown (1 run)",
    ]) in completed.stdout
    # The versions do not prevent the runs from being averaged
    assert len(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == 4


def test_runs_with_different_hyperparameters_are_not_averaged(runs):
    runs.write_run("ten_epochs", epochs=10)
    runs.write_run("ten_epochs_too", epochs=10)
    runs.write_run("three_epochs", epochs=3)

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert not (runs.reports / "results.json").exists()
    assert not (runs.reports / "overall_averaged_metrics.json").exists()
    # The report says which runs differ, on what, and how to go on
    for expected in (
        "some/model | morfitt-cls | 1.0 of the training set",
        "    epochs\n        10: 2 run(s)\n",
        "        3: 1 run(s)\n            runs/morfitt-cls/three_epochs.json\n",
        "1 set(s) of runs cannot be averaged",
        "--ignore epochs",
    ):
        assert expected in completed.stderr, completed.stderr

    # The difference can be accepted
    accepted = runs.collect_and_average_scores("--ignore", "epochs")
    assert accepted.returncode == 0, accepted.stderr[-3000:]
    assert len(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == 3


def test_hyperparameter_which_is_not_set_is_a_value(runs):
    runs.write_run("truncated", max_position_embeddings=512)
    runs.write_run("not_truncated", max_position_embeddings=None)

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert "    max_position_embeddings\n" in completed.stderr
    assert "        not set: 1 run(s)\n            runs/morfitt-cls/not_truncated.json\n" in completed.stderr


def test_effective_batch_size_is_compared(runs):
    """12 examples per batch and 12 accumulated batches of one example are the same training."""
    runs.write_run("batches_of_12", batch_size=12)
    runs.write_run("accumulated", batch_size=1, gradient_accumulation_steps=12)
    runs.write_run("accumulated_by_4", batch_size=3, gradient_accumulation_steps=4)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]

    # What the scripts did when they read the accumulation without applying it
    runs.write_run("one_example_per_update", batch_size=1, gradient_accumulation_steps=1)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert "    effective_batch_size (batch_size x gradient_accumulation_steps)\n        12: 3 run(s)\n" in completed.stderr
    assert "        1: 1 run(s)\n            runs/morfitt-cls/one_example_per_update.json\n" in completed.stderr
    assert "--ignore effective_batch_size" in completed.stderr


def test_updates_of_the_weights_are_compared(runs):
    """The state of the trainer says what the training did, even when the hyper-parameters are the same."""
    accumulation = {"batch_size": 1, "gradient_accumulation_steps": 12}
    runs.write_run("accumulated", updates_per_epoch=127, **accumulation)
    # One update more or less per epoch: the last batches of an epoch are not counted in the same way
    # by every version of transformers
    runs.write_run("accumulated_too", updates_per_epoch=126, **accumulation)
    # The first scripts did not write the state of the trainer: unknown is not different
    runs.write_run("first_scripts", batch_size=12)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]

    # The accumulation is written in the hyper-parameters, but the weights were updated after each example
    runs.write_run("not_accumulated", updates_per_epoch=1514, **accumulation)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert "    updates_per_epoch (measured: updates of the weights during the training / epochs)\n" in completed.stderr
    assert "        1514: 1 run(s)\n            runs/morfitt-cls/not_accumulated.json\n" in completed.stderr
    assert "effective_batch_size" not in completed.stderr
    assert runs.collect_and_average_scores("--ignore", "updates_per_epoch").returncode == 0


def test_runs_of_different_versions_of_the_scripts_are_compared(runs):
    """The first scripts wrote the learning rate as a string, and had fewer arguments."""
    runs.write_run("first_scripts", learning_rate="2e-5")
    runs.write_run(
        "last_scripts", learning_rate=2e-05, seed=3, run_dir="../runs/", gradient_accumulation_steps=1,
        max_train_samples=None, max_val_samples=None, max_test_samples=None, updates_per_epoch=127,
    )
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]

    runs.write_run("another_learning_rate", learning_rate="1e-5")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert "    learning_rate\n        2e-05: 2 run(s)\n" in completed.stderr


def test_runs_of_a_model_are_gathered_under_its_name_on_the_hub(runs):
    """Online or offline, old or recent: the runs of a model are the runs of one model."""
    local_copy, name = "../../../models/dr-bert_drbert-7gb", "Dr-BERT/DrBERT-7GB"
    runs.write_run("recent_offline", scores=(0.1, 0.1), model_name=local_copy, hub_model_name=name)
    runs.write_run("recent_online", scores=(0.2, 0.2), model_name=name, hub_model_name=name)
    # The runs older than `hub_model_name`: the name is the one of the recent runs
    runs.write_run("old_offline", scores=(0.3, 0.3), model_name=local_copy)
    runs.write_run("old_online", scores=(0.4, 0.4), model_name=name)
    # The same model, named with other upper case letters
    runs.write_run("other_case", scores=(0.5, 0.5), model_name="dr-bert/DrBERT-7GB", hub_model_name="dr-bert/DrBERT-7GB")

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = runs.results()
    assert list(results) == [name]
    assert sorted(results[name]["morfitt|cls|1.0"]["macro_f1"]) == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert list(read_json(runs.reports / "overall_averaged_metrics.json")) == [name]


def test_name_of_an_old_run_is_looked_for_in_the_models_file(runs):
    """An old offline run only has the directory of its model, in lower case."""
    (runs.repository / "models.yaml").write_text(
        "# Models to evaluate\nXLM-RoBERTa: FacebookAI/xlm-roberta-base\n\n   # Not: Not/This-One\nFlauBERT: flaubert/flaubert_base_uncased"
    )
    runs.write_run("in_the_file", model_name="../../../models/facebookai_xlm-roberta-base")
    runs.write_run("underscores_in_the_name", model_name="../../../models/flaubert_flaubert_base_uncased")
    # Unknown: the name is rebuilt from the directory, in lower case
    runs.write_run("not_in_the_file", model_name="../../../models/dr-bert_drbert-7gb")
    # A model given by a path is named by its path
    runs.write_run("path", model_name="/somewhere/my_model", hub_model_name=None)
    runs.write_run("other_relative_path", model_name="../../../assets/my_model", hub_model_name=None)

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert set(runs.results()) == {
        "FacebookAI/xlm-roberta-base", "flaubert/flaubert_base_uncased", "dr-bert/drbert-7gb",
        "/somewhere/my_model", "../../../assets/my_model",
    }


def test_runs_gathered_under_the_name_of_a_model_are_compared(runs):
    """Online and offline runs are averaged together: they have to be trained in the same way."""
    name = "Dr-BERT/DrBERT-7GB"
    runs.write_run("offline", epochs=10, model_name="../../../models/dr-bert_drbert-7gb", hub_model_name=name)
    runs.write_run("online", epochs=3, model_name=name, hub_model_name=name)

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert "Dr-BERT/DrBERT-7GB | morfitt-cls | 1.0 of the training set\n    epochs\n" in completed.stderr
    # The name of the model is not a difference between the runs
    assert "model_name" not in completed.stderr


def test_only_the_runs_that_are_averaged_together_are_compared(runs):
    runs.write_run("reference", epochs=10)
    runs.write_run("another_model", epochs=3, model_name="../../../models/another_model")
    runs.write_run("another_task", epochs=3, task="diamed-cls")
    runs.write_run("part_of_the_training_set", epochs=3, fewshot=0.5)

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = runs.results()
    assert set(results) == {"some/model", "another/model"}
    assert set(results["some/model"]) == {"morfitt|cls|1.0", "diamed|cls|1.0", "morfitt|cls|0.5"}


MODEL_OF_THE_FILE = "Dr-BERT/DrBERT-7GB"


@pytest.fixture
def write_slurm_script(tmp_path):
    """Run `the tool write-slurm-script-for-missing-runs` in a repository whose `models.yaml` has one model.

    `write_slurm_script(seeds, *arguments)` first writes the results of runs of this model: the
    seeds given for each task.
    """
    pytest.importorskip("liquid", reason="python-liquid is needed by the tool write-slurm-script-for-missing-runs")
    repository = tmp_path / "repository"
    repository.mkdir()
    copy_package(repository)
    (repository / "models.yaml").write_text(f"# The models to evaluate\nDrBERT-FS: {MODEL_OF_THE_FILE}\n")
    runs = Runs(repository)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    def run(seeds_of_tasks, *arguments, **how_they_are_written):
        for task_name, seeds in seeds_of_tasks.items():
            for seed in seeds:
                runs.write(task=task_name, seed=seed, model=MODEL_OF_THE_FILE, **how_they_are_written)
        return run_tool("write-slurm-script-for-missing-runs", repository, *arguments, cwd=elsewhere)

    run.repository, run.runs = repository, runs
    return run


def job(task_name, seed, model=MODEL_OF_THE_FILE):
    """The job of a missing run: a run of the command that trains, with the seed of the run."""
    return f"python -m drbenchmark.train.cli --tasks {task_name} --models {model} --nb-run 1 --seed {seed}"


def jobs_of(script, task_name=None):
    """The jobs of a generated script, or its jobs for a task."""
    jobs = re.findall(r'^    "(python -m drbenchmark\.train\.cli .+)"$', script, re.M)
    return jobs if task_name is None else [command for command in jobs if f" --tasks {task_name} " in command]


def test_write_slurm_script_for_missing_runs(write_slurm_script):
    """The generated job array has one job per missing run, for 4 runs per task: the command that trains with the seed that has no run."""
    completed = write_slurm_script({"cas-pos": [0, 1, 2, 3], "cas-cls": [0, 2]})
    assert completed.returncode == 0, completed.stderr[-3000:]
    script = completed.stdout

    jobs = jobs_of(script)
    # Nothing for cas-pos, 2 runs for cas-cls and 4 runs for each of the other tasks
    assert len(jobs) == 2 + 4 * (len(ALL_TASKS) - 2)
    assert jobs_of(script, "cas-pos") == []
    assert jobs_of(script, "cas-cls") == [job("cas-cls", 1), job("cas-cls", 3)]
    assert jobs_of(script, "quaero-ner_emea") == [job("quaero-ner_emea", seed) for seed in (0, 1, 2, 3)]
    # The tasks are in the order `--tasks all` does them
    tasks = [command.split()[command.split().index("--tasks") + 1] for command in jobs]
    assert tasks == sorted(tasks) and set(tasks) == {task.name for task in ALL_TASKS} - {"cas-pos"}

    first, last = re.search(r"^#SBATCH --array=(\d+)-(\d+)%\d+", script, re.M).groups()
    assert (int(first), int(last)) == (0, len(jobs) - 1)


def test_runs_whose_seed_was_drawn_are_counted(write_slurm_script):
    """A launcher draws the seed of a run: the run is one of its task, and the missing ones get the first seeds."""
    completed = write_slurm_script({"cas-cls": [123456, 1], "cas-pos": [5, 6, 7, 8, 9]})
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert jobs_of(completed.stdout, "cas-cls") == [job("cas-cls", 0), job("cas-cls", 2)]
    assert jobs_of(completed.stdout, "cas-pos") == []


def test_write_slurm_script_with_another_number_of_runs(write_slurm_script):
    """`--nb-run` is the number of runs that each task must have."""
    completed = write_slurm_script({"cas-pos": [0, 1, 2, 3], "cas-cls": [0], "clister-regr": [0, 1]}, "--nb-run", "2")
    assert completed.returncode == 0, completed.stderr[-3000:]

    # Nothing for cas-pos and clister-regr, 1 run for cas-cls and 2 runs for each of the other tasks
    assert len(jobs_of(completed.stdout)) == 1 + 2 * (len(ALL_TASKS) - 3)
    assert jobs_of(completed.stdout, "cas-cls") == [job("cas-cls", 1)]
    assert jobs_of(completed.stdout, "cas-pos") == jobs_of(completed.stdout, "clister-regr") == []


def test_write_slurm_script_without_missing_run(write_slurm_script):
    completed = write_slurm_script({task.name: [0, 1, 2, 3] for task in ALL_TASKS})
    assert completed.returncode != 0
    assert completed.stdout == ""
    assert "No missing run" in completed.stderr


def test_runs_that_are_not_the_ones_of_the_benchmark_are_not_counted(write_slurm_script):
    """A run on a part of the training set, and a run of a model that is not asked for."""
    write_slurm_script.runs.write(task="cas-cls", seed=0, model=MODEL_OF_THE_FILE, fewshot=0.5)
    write_slurm_script.runs.write(task="cas-cls", seed=1, model="another/model")
    completed = write_slurm_script({"cas-cls": [2]})
    assert jobs_of(completed.stdout, "cas-cls") == [job("cas-cls", 0), job("cas-cls", 1), job("cas-cls", 3)]


def test_run_of_the_copy_of_a_model_is_one_of_the_model(write_slurm_script):
    """In offline mode a run has the copy of its model, `models/dr-bert_drbert-7gb`: the first scripts did not write its name."""
    completed = write_slurm_script({"cas-cls": [0, 1, 2]}, recent=False, offline=True)
    assert jobs_of(completed.stdout, "cas-cls") == [job("cas-cls", 3)]


def test_models_that_have_to_have_their_runs(write_slurm_script):
    """The models of `models.yaml`, or the ones of `--models`: a name is given to the command that trains as one argument."""
    completed = write_slurm_script({"cas-cls": [0, 1, 2, 3]}, "--models", MODEL_OF_THE_FILE, "some org/a model")
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert jobs_of(completed.stdout, "cas-cls") == [job("cas-cls", seed, "'some org/a model'") for seed in (0, 1, 2, 3)]
    assert jobs_of(completed.stdout, "cas-pos")[:5] == (
        [job("cas-pos", seed) for seed in (0, 1, 2, 3)] + [job("cas-pos", 0, "'some org/a model'")])

    (write_slurm_script.repository / "models.yaml").unlink()
    completed = write_slurm_script({})
    assert completed.returncode == 1
    assert completed.stderr == f"`models.yaml` is not in {write_slurm_script.repository}: give the models with --models.\n"
    assert write_slurm_script({}, "--models", "another/model").returncode == 0


def test_jobs_can_be_left_out_of_the_slurm_script(write_slurm_script):
    completed = write_slurm_script({}, "--filter", "cas-", "quaero", "--seed 3")
    jobs = jobs_of(completed.stdout)
    assert len(jobs) == 3 * (len(ALL_TASKS) - 6)
    assert not any(text in command for command in jobs for text in ("cas-", "quaero", "--seed 3"))


def test_number_of_runs_is_checked(tmp_path):
    """`check-number-of-runs` lists the scores that do not come from the expected number of runs: 4, or `--nb-run`."""
    repository = tmp_path / "repository"
    repository.mkdir()
    copy_package(repository)
    (repository / "reports" / "results.json").write_text(json.dumps({
        "some/model": {
            "cas|pos|1.0": {"overall_f1": [0.5] * 4, "overall_accuracy": [0.5] * 4},
            "cas|cls|1.0": {"macro_f1": [0.5] * 2, "weighted_f1": [0.5] * 2},
        },
        "another/model": {"cas|pos|1.0": {"overall_f1": [0.5] * 5, "overall_accuracy": [0.5] * 5}},
    }))

    def listed(*arguments):
        completed = run_tool("check-number-of-runs", repository, *arguments, cwd=tmp_path)
        assert completed.returncode == 0, completed.stderr[-3000:]
        # model  ->  dataset|task|fewshot  ->  metric  ->  number of runs
        return [tuple(line.split("  ->  ")) for line in completed.stdout.splitlines()]

    assert listed() == [
        ("some/model", "cas|cls|1.0", "macro_f1", "2"), ("some/model", "cas|cls|1.0", "weighted_f1", "2"),
        ("another/model", "cas|pos|1.0", "overall_f1", "5"), ("another/model", "cas|pos|1.0", "overall_accuracy", "5"),
    ]
    assert listed("--nb-run", "2") == [
        ("some/model", "cas|pos|1.0", "overall_f1", "4"), ("some/model", "cas|pos|1.0", "overall_accuracy", "4"),
        ("another/model", "cas|pos|1.0", "overall_f1", "5"), ("another/model", "cas|pos|1.0", "overall_accuracy", "5"),
    ]
    assert listed("--nb-run", "5") == [
        ("some/model", "cas|pos|1.0", "overall_f1", "4"), ("some/model", "cas|pos|1.0", "overall_accuracy", "4"),
        ("some/model", "cas|cls|1.0", "macro_f1", "2"), ("some/model", "cas|cls|1.0", "weighted_f1", "2"),
    ]


@pytest.mark.parametrize("tool", ["check-number-of-runs", "write-slurm-script-for-missing-runs", "build-excel-table-of-scores"])
def test_tools_expect_the_same_number_of_runs(tool):
    """The number of runs of the benchmark is written once, in `drbenchmark.protocol`."""
    if tool == "write-slurm-script-for-missing-runs":
        pytest.importorskip("liquid", reason="python-liquid is needed by the tool write-slurm-script-for-missing-runs")
    nb_runs = protocol.NB_RUNS
    usage = run_tool(tool, REPO, "--help", cwd=REPO)
    assert usage.returncode == 0, usage.stderr[-3000:]
    assert f"(default: {nb_runs})" in " ".join(usage.stdout.split())


@pytest.mark.parametrize("arguments", [[], ["--jeanzay"]], ids=["slurm", "jean-zay"])
def test_generated_slurm_script_is_submitted_from_the_root_of_the_repository(arguments, write_slurm_script, tmp_path):
    """The jobs of the generated script run the command that trains in the directory it is submitted from: it refuses to run elsewhere."""
    script = tmp_path / "missing_runs.sh"
    script.write_text(write_slurm_script({"cas-pos": [0, 1, 2, 3], "cas-cls": [0]}, *arguments).stdout)
    root = tmp_path / "root"
    (root / "recipes").mkdir(parents=True)
    # A directory that has a directory named `drbenchmark`, without the recipes
    not_the_repository = tmp_path / "not_the_repository"
    (not_the_repository / "drbenchmark").mkdir(parents=True)

    # Without `drbenchmark/` or without `recipes/`, or elsewhere: nothing is run, neither the set up of the environment nor a job
    for directory in (tmp_path / "elsewhere", root, not_the_repository):
        refused, commands = run_without_slurm(script, cwd=directory, directory=tmp_path / "slurm")
        assert refused.returncode == 1
        assert f"has to be submitted from the root of the DrBenchmark repository, not from {directory}" in refused.stderr
        assert commands == []

    # From the root of the repository, the environment is set up and the job does its run
    (root / "drbenchmark").mkdir()
    for task_id, command in ((0, job("cas-cls", 1)), (3, job("cas-ner_neg", 0))):
        accepted, commands = run_without_slurm(script, cwd=root, directory=tmp_path / "slurm", task_id=task_id)
        assert accepted.returncode == 0 and "has to be submitted" not in accepted.stderr
        assert commands[-2:] == ["conda activate DrBenchmark", command]
        assert f"index: {task_id}, value: {command}" in accepted.stdout
