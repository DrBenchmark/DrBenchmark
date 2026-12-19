"""Tests of the tools that work on the results of the runs (`drbenchmark.tools`)."""

import ast
import json
import os
import shutil
import statistics

import pandas
import pytest

from helpers import ALL_TASKS, PACKAGE, REPO, copy_package, python_m, read_json, run_tool

from drbenchmark import protocol
from drbenchmark.metrics import registry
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


def collected_of(task):
    """The scores that are collected of a task: the accuracy of questions that have one right answer, which the name of their task does not say."""
    return {"accuracy"} if registry.one_answer(task.name) else COLLECTED_METRICS[task.kind]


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
    """The page of the tools says what each tool does."""
    assert f"[{tool}](../drbenchmark/tools/{file_of(tool)})" in (REPO / "docs" / "tools.md").read_text()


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
    # Nothing else in the directory of the tools, but its command: they are described in docs/tools.md
    assert sorted(path.name for path in (PACKAGE / "tools").glob("*.*") if not path.name.startswith(".")) == ["__init__.py", "cli.py"]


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

    expected = {results_key(task): collected_of(task) for task in ALL_TASKS}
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
    # and two scores for the questions that have several right answers and for the similarity tasks
    two_scores = sum(task.kind in ("mcqa", "regr") and not registry.one_answer(task.name) for task in ALL_TASKS)
    assert two_scores == 4
    assert len(lines) - 1 == len(ALL_TASKS) - 1 + two_scores

    # A path given on the command line is relative to the current directory, as usual
    shutil.copy(results_repository / "reports" / "results.json", tmp_path / "copy.json")
    with_path = run_tool(
        "build-excel-table-of-scores", results_repository, "--nb-run", "1", "--csv", "--results", "copy.json", cwd=tmp_path,
    )
    assert with_path.returncode == 0, with_path.stderr[-3000:]
    assert with_path.stdout == completed.stdout


@pytest.mark.e2e
def test_build_latex_table_of_scores(results_repository, tiny_bert, tmp_path):
    """The LaTeX table of the scores that are collected from real runs: one row per task of the benchmark, for a model that is a directory."""
    assert run_tool("collect-and-average-scores", results_repository, cwd=tmp_path).returncode == 0
    completed = run_tool("build-latex-table-of-scores", results_repository, "--models", tiny_bert, cwd=tmp_path)
    assert completed.returncode == 0 and completed.stderr == "", completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert lines[0].startswith("% ") and lines[1] == "\\begin{table*}[t!]" and lines[-1] == "\\end{table*}"
    # The path of the model is the title of its column, with its underscores written for LaTeX
    assert lines[6] == "\\textbf{Dataset} & \\textbf{Task} & \\textbf{" + str(tiny_bert).replace("_", "\\_") + "} \\\\"
    rows = [line for line in lines[7:-5] if line != "\\hline"]
    assert len(rows) == len(ALL_TASKS)
    # Two scores for the questions that have several right answers and for the similarities, and a score for every task
    assert sum(" / " in row for row in rows) == sum(task.kind in ("mcqa", "regr") and not registry.one_answer(task.name) for task in ALL_TASKS) == 4
    assert not [row for row in rows if row.endswith("& - \\\\")]
    # Without the file of the models, the models of the table are the ones of the scores
    assert not (results_repository / "models.yaml").exists()
    assert run_tool("build-latex-table-of-scores", results_repository, cwd=tmp_path).stdout == completed.stdout
    assert not list(tmp_path.iterdir())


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
    assert len(listed) == sum(len(collected_of(task)) for task in ALL_TASKS)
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

    def write_run(self, name, *, task="morfitt-cls", updates_per_epoch=None, scores=(0.5, 0.25), environment=None, sources=None, hardware=None,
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
        if "train_ratio" in hyperparameters:
            # The later scripts name the proportion of the training set `train_ratio`: a run has one name or the other
            del run["hyperparameters"]["fewshot"]
        if updates_per_epoch is not None:
            epochs = run["hyperparameters"]["epochs"]
            run["trainer_state"] = {"epoch": float(epochs), "global_step": updates_per_epoch * epochs}
        if environment is not None:
            run["environment"] = environment
        if sources is not None:
            run["sources"] = sources
        if hardware is not None:
            run["hardware"] = hardware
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

    assert f"MorFITT & Multi-Label CLS & {average:.2f} \\\\" in latex().splitlines()
    with_deviations = latex("--std")
    assert f"MorFITT & Multi-Label CLS & {average:.2f} {{\\scriptsize $\\pm$ {deviation:.2f}}} \\\\" in with_deviations.splitlines()
    # No standard deviation for the task that has one run
    assert "DEFT-2021 & Multi-Label CLS & 25.00 \\\\" in with_deviations.splitlines()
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


def test_hardware_that_differs_between_the_runs_is_listed(runs):
    """A training does not give the same numbers on a CPU, on a GPU and on several of them: the runs are averaged, and it is said."""
    gpu = {"device": "cuda", "gpus": ["NVIDIA A100"], "processes": 1, "strategy": None}
    runs.write_run("first", seed=0, hardware=gpu)
    runs.write_run("second", seed=1, hardware=gpu)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "hardware" not in completed.stdout

    runs.write_run("on_two_gpus", seed=2, hardware={"device": "cuda", "gpus": ["NVIDIA A100", "NVIDIA A100"], "processes": 2, "strategy": "ddp"})
    runs.write_run("on_a_mac", seed=3, hardware={"device": "mps", "gpus": [], "processes": 1, "strategy": None})
    # A run of the earlier scripts, which did not say it
    runs.write_run("earlier", seed=4)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert (
        "The runs were not all trained on the same hardware: 1 x NVIDIA A100 (2 runs), "
        "2 x NVIDIA A100, shared between 2 processes (ddp) (1 run), mps (1 run), unknown (1 run)\n"
    ) in completed.stdout
    assert len(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == 5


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


def test_run_that_does_not_say_what_it_was_computed_on_is_averaged_with_the_ones_that_do(runs):
    """The first scripts did not write `devices`: a run of theirs, as `migrate-layout` moves it, is averaged with the runs of the toolkit."""
    runs.write_run("first_scripts")
    runs.write_run("toolkit", seed=1, devices=1, strategy=None)
    runs.write_run("toolkit_too", seed=2, devices=1, strategy=None)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert len(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == 3

    # What the runs say is compared: the run that says nothing is in neither list
    runs.write_run("on_the_cpu", seed=3, devices="cpu", strategy=None)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert ("    devices\n        1: 2 run(s)\n            runs/morfitt-cls/toolkit.json\n            runs/morfitt-cls/toolkit_too.json\n"
            "        cpu: 1 run(s)\n            runs/morfitt-cls/on_the_cpu.json\n") in completed.stderr
    assert "first_scripts.json" not in completed.stderr and "--ignore devices" in completed.stderr
    assert runs.collect_and_average_scores("--ignore", "devices").returncode == 0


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


def test_runs_are_averaged_whatever_the_name_of_the_proportion_of_the_training_set(runs):
    """A run that was computed before `train_ratio` had its name wrote `fewshot`: it is averaged with the runs of today."""
    runs.write_run("earlier", scores=(0.5, 0.25))
    runs.write_run("of_today", scores=(1.0, 0.75), train_ratio=1.0)
    runs.write_run("earlier_part", scores=(0.25, 0.25), fewshot=0.5)
    runs.write_run("part_of_today", scores=(0.75, 0.5), train_ratio=0.5)
    for name, written in (("earlier", "fewshot"), ("of_today", "train_ratio"), ("earlier_part", "fewshot"), ("part_of_today", "train_ratio")):
        hyperparameters = read_json(runs.repository / "runs" / "morfitt-cls" / f"{name}.json")["hyperparameters"]
        assert {"fewshot", "train_ratio"} & set(hyperparameters) == {written}

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = runs.results()["some/model"]
    assert {task: {metric: sorted(values) for metric, values in scores.items()} for task, scores in results.items()} == {
        "morfitt|cls|1.0": {"macro_f1": [0.5, 1.0], "weighted_f1": [0.25, 0.75]},
        "morfitt|cls|0.5": {"macro_f1": [0.25, 0.75], "weighted_f1": [0.25, 0.5]},
    }
    # The two names are not a difference between the runs, and the average is the one of the whole training set
    assert read_json(runs.reports / "overall_averaged_metrics.json") == {"some/model": {"morfitt|cls|1.0": {"macro_f1": 0.75, "weighted_f1": 0.5}}}


def test_runs_that_were_computed_before_a_run_had_a_method_are_averaged_with_the_ones_of_today(runs):
    """They fine-tuned all the weights of an encoder, as a run of today that says so: another method is another way to train."""
    runs.write_run("earlier", scores=(0.5, 0.25))
    runs.write_run("of_today", scores=(1.0, 0.75), method="full_finetuning")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert {metric: sorted(values) for metric, values in runs.results()["some/model"]["morfitt|cls|1.0"].items()} == {
        "macro_f1": [0.5, 1.0], "weighted_f1": [0.25, 0.75]}

    # What a run of today says of its model, which was true of every earlier run: an encoder, which is asked nothing
    runs.write_run("with_its_architecture", scores=(1.0, 0.75), method="full_finetuning", architecture="encoder", prompt=None, prompt_file=None, prompt_digest=None)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert sorted(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == [0.5, 1.0, 1.0]

    runs.write_run("another_method", scores=(1.0, 1.0), method="lora")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert "some/model | morfitt-cls | 1.0 of the training set\n    method\n        full_finetuning: 3 run(s)\n" in completed.stderr
    assert "        lora: 1 run(s)\n" in completed.stderr


def test_runs_of_a_decoder_are_averaged_when_they_have_the_same_prompt(runs):
    """A prompt is compared by what it has: its name and its file are not a difference, and another prompt is another way to evaluate."""
    decoder = {"model": "some/writer", "architecture": "decoder", "method": "zero_shot", "epochs": None, "batch_size": None, "learning_rate": None,
               "weight_decay": None, "max_position_embeddings": None, "train_ratio": None}
    runs.write_run("first", scores=(0.5, 0.25), seed=0, prompt="default", prompt_file="recipes/fr/morfitt/prompts/cls.yaml", prompt_digest="0123456789abcdef", **decoder)
    runs.write_run("second", scores=(1.0, 0.75), seed=1, prompt="default", prompt_file="/somewhere/else.yaml", prompt_digest="0123456789abcdef", **decoder)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    # The runs of a decoder are gathered under its name and what they did with it
    assert {metric: sorted(values) for metric, values in runs.results()["some/writer [zero_shot]"]["morfitt|cls|1.0"].items()} == {
        "macro_f1": [0.5, 1.0], "weighted_f1": [0.25, 0.75]}
    assert read_json(runs.reports / "overall_averaged_metrics.json") == {"some/writer [zero_shot]": {"morfitt|cls|1.0": {"macro_f1": 0.75, "weighted_f1": 0.5}}}

    runs.write_run("another_prompt", scores=(1.0, 1.0), seed=0, prompt="default", prompt_file="recipes/fr/morfitt/prompts/cls.yaml", prompt_digest="fedcba9876543210", **decoder)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert ("some/writer [zero_shot] | morfitt-cls | 1.0 of the training set\n    prompt_digest (what the prompt of a decoder has: its texts, and the number of tokens that the model "
            "may generate)\n        0123456789abcdef: 2 run(s)\n") in completed.stderr
    assert "        fedcba9876543210: 1 run(s)\n" in completed.stderr and "--ignore prompt_digest" in completed.stderr


def test_runs_of_a_decoder_are_gathered_by_what_they_did_with_it(runs):
    """A method, a number of examples and a prompt: each way to ask a decoder has its scores, and its column in the tables. An encoder has its name."""
    def decoder(method, **more):
        return {"model": "some/writer", "architecture": "decoder", "method": method, "prompt": "default", "prompt_file": "recipes/fr/morfitt/prompts/cls.yaml",
                "prompt_digest": "0123456789abcdef", "epochs": None, "batch_size": None, "learning_rate": None, "weight_decay": None, "max_position_embeddings": None,
                "train_ratio": None, **more}

    runs.write_run("zero", scores=(0.1, 0.1), **decoder("zero_shot", shots=None))
    runs.write_run("zero_again", scores=(0.3, 0.3), seed=1, **decoder("zero_shot", shots=None))
    runs.write_run("one", scores=(0.2, 0.2), **decoder("one_shot", shots=1))
    runs.write_run("five", scores=(0.5, 0.5), **decoder("few_shot", shots=5))
    runs.write_run("three", scores=(0.4, 0.4), **decoder("few_shot", shots=3))
    runs.write_run("short", scores=(0.6, 0.6), **decoder("zero_shot", shots=None, prompt="short", prompt_digest="fedcba9876543210"))
    # How the examples are chosen, when they are not drawn with the seed of the run: a run that says that it draws them is one of the runs that say nothing
    runs.write_run("five_again", scores=(0.45, 0.45), seed=1, **decoder("few_shot", shots=5, shot_selection=None, shot_encoder=None))
    runs.write_run("balanced", scores=(0.55, 0.55), **decoder("few_shot", shots=5, shot_selection="balanced", shot_encoder=None))
    runs.write_run("semantic", scores=(0.65, 0.65), **decoder("few_shot", shots=5, shot_selection="semantic", shot_encoder="Dr-BERT/DrBERT-7GB"))
    runs.write_run("closest", scores=(0.35, 0.35), **decoder("one_shot", shots=1, shot_selection="semantic", shot_encoder="Dr-BERT/DrBERT-7GB"))
    runs.write_run("balanced_short", scores=(0.15, 0.15), **decoder("few_shot", shots=5, shot_selection="balanced", prompt="short", prompt_digest="fedcba9876543210"))
    lora = {"epochs": 3, "batch_size": 4, "learning_rate": 2e-4, "weight_decay": 0.0, "train_ratio": 1.0, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
    runs.write_run("lora", scores=(0.7, 0.7), **decoder("lora", shots=None, **lora))
    # The same matrices, trained with magnitudes: another way to train the model, with the same values
    runs.write_run("dora", scores=(0.75, 0.75), **decoder("dora", shots=None, **lora))
    runs.write_run("encoder", scores=(0.8, 0.8), method="full_finetuning", architecture="encoder")
    runs.write_run("earlier_encoder", scores=(0.9, 0.9), seed=1)
    # A model that is given tokens to think with before its answers, and another number of them: other columns than the one of the answers alone
    runs.write_run("thinking", scores=(0.25, 0.25), **decoder("zero_shot", shots=None, thinking=512))
    runs.write_run("thinking_more", scores=(0.35, 0.35), **decoder("zero_shot", shots=None, thinking=2048))
    runs.write_run("thinking_shown", scores=(0.85, 0.85), **decoder("few_shot", shots=5, shot_selection="balanced", thinking=512, prompt="short", prompt_digest="fedcba9876543210"))
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    gathered = {name: sorted(scores["morfitt|cls|1.0"]["macro_f1"]) for name, scores in runs.results().items()}
    assert gathered == {
        "some/model": [0.8, 0.9],
        "some/writer [zero_shot, thinking 512]": [0.25], "some/writer [zero_shot, thinking 2048]": [0.35],
        "some/writer [few_shot 5, balanced, thinking 512, prompt short]": [0.85],
        "some/writer [zero_shot]": [0.1, 0.3], "some/writer [one_shot]": [0.2], "some/writer [few_shot 5]": [0.45, 0.5], "some/writer [few_shot 3]": [0.4],
        "some/writer [zero_shot, prompt short]": [0.6], "some/writer [lora]": [0.7], "some/writer [dora]": [0.75],
        "some/writer [few_shot 5, balanced]": [0.55], "some/writer [few_shot 5, semantic]": [0.65], "some/writer [one_shot, semantic]": [0.35],
        "some/writer [few_shot 5, balanced, prompt short]": [0.15],
    }
    assert read_json(runs.reports / "overall_averaged_metrics.json")["some/writer [zero_shot]"]["morfitt|cls|1.0"]["macro_f1"] == pytest.approx(0.2)

    # The closest examples for another encoder are not the same ones: the two runs are not averaged
    runs.write_run("semantic_again", scores=(0.6, 0.6), seed=1, **decoder("few_shot", shots=5, shot_selection="semantic", shot_encoder="almanach/camembert-base"))
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert ("some/writer [few_shot 5, semantic] | morfitt-cls | 1.0 of the training set\n    shot_encoder (the encoder that says which examples are the closest to an example, "
            "for the runs that show these ones)\n        Dr-BERT/DrBERT-7GB: 1 run(s)\n") in completed.stderr
    assert "        almanach/camembert-base: 1 run(s)\n" in completed.stderr and "--ignore shot_encoder" in completed.stderr


def test_classification_runs_that_did_not_keep_the_same_epoch_are_not_averaged(runs):
    """A run of a classification that keeps the epoch of its highest weighted F1 says so: the runs that chose their epoch on the accuracy are other runs, and no message is needed for them."""
    runs.write_run("before", task="cas-cls", scores=(0.5, 0.6), seed=0)
    runs.write_run("before_too", task="cas-cls", scores=(0.7, 0.8), seed=1)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    # The runs of before were not wrong: nothing is said of them, and they are averaged as they were
    assert "computed before" not in completed.stdout and sorted(runs.results()["some/model"]["cas|cls|1.0"]["weighted_f1"]) == [0.6, 0.8]

    runs.write_run("now", task="cas-cls", scores=(0.9, 0.9), seed=0, kept_epoch="highest weighted_f1")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert ("some/model | cas-cls | 1.0 of the training set\n"
            "    kept_epoch (the epoch whose model a run keeps, for a similarity, a classification and questions: a run that does not say it kept the one of the highest RMSE "
            "of the validation set for a similarity, and of the highest accuracy for the other ones)\n"
            "        not set: 2 run(s)\n") in completed.stderr
    assert "        highest weighted_f1: 1 run(s)\n            runs/cas-cls/now.json\n" in completed.stderr and "--ignore kept_epoch" in completed.stderr
    # The runs of a task that has several labels always kept this epoch, and say nothing: the ones of before and of today are the same runs
    runs.write_run("several", scores=(0.5, 0.5), seed=0)
    runs.write_run("several_too", scores=(0.25, 0.25), seed=1, kept_epoch=None)
    for name in ("before", "before_too"):
        (runs.repository / "runs" / "cas-cls" / f"{name}.json").unlink()
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert sorted(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == [0.25, 0.5] and runs.results()["some/model"]["cas|cls|1.0"]["macro_f1"] == [0.9]


def test_tries_are_left_out_of_the_scores(runs):
    """A run that was given a number of examples: its scores are the ones of a few examples, not the ones of its task."""
    runs.write_run("whole", scores=(0.5, 0.5))
    runs.write_run("whole_too", scores=(0.25, 0.25), max_train_samples=None, max_val_samples=None, max_test_samples=None)
    runs.write_run("try", scores=(1.0, 1.0), max_train_samples=8, max_val_samples=3, max_test_samples=3)
    runs.write_run("try_of_the_test_set", scores=(1.0, 1.0), max_test_samples=3)
    runs.write_run("try_of_another_model", scores=(1.0, 1.0), max_val_samples=3, model_name="../../../models/another_model")

    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    # It is said, and the runs on the whole sets are averaged: the tries are not runs that differ from them
    assert ("3 runs left out: a run that was given a number of examples (--max_train_samples, --max_val_samples or --max_test_samples) "
            "is a try, and its scores are not the ones of its task.") in completed.stdout.splitlines()
    assert runs.results() == {"some/model": {"morfitt|cls|1.0": {"macro_f1": [0.5, 0.25], "weighted_f1": [0.5, 0.25]}}}
    assert read_json(runs.reports / "overall_averaged_metrics.json") == {"some/model": {"morfitt|cls|1.0": {"macro_f1": 0.375, "weighted_f1": 0.375}}}

    # Nothing is said without one
    (runs.repository / "runs" / "morfitt-cls" / "try.json").unlink()
    (runs.repository / "runs" / "morfitt-cls" / "try_of_the_test_set.json").unlink()
    assert "1 run left out: " in runs.collect_and_average_scores().stdout
    (runs.repository / "runs" / "morfitt-cls" / "try_of_another_model.json").unlink()
    assert "left out" not in runs.collect_and_average_scores().stdout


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
        # model  ->  dataset|task|proportion of the training set  ->  metric  ->  number of runs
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


@pytest.mark.parametrize("tool", ["check-number-of-runs", "build-excel-table-of-scores", "report"])
def test_tools_expect_the_same_number_of_runs(tool):
    """The number of runs of the benchmark is written once, in `drbenchmark.protocol`."""
    nb_runs = protocol.NB_RUNS
    usage = run_tool(tool, REPO, "--help", cwd=REPO)
    assert usage.returncode == 0, usage.stderr[-3000:]
    assert f"(default: {nb_runs})" in " ".join(usage.stdout.split())


def similarity_run(runs, name, kept_epoch=None, scores=(0.6, 0.3), **hyperparameters):
    """Write the results of a run of a similarity task: a run of before does not say which epoch it kept."""
    said = {"kept_epoch": kept_epoch} if kept_epoch is not None else {}
    run = {
        "hyperparameters": {
            "task": "clister-regr", "model_name": "../../../models/some_model", "fewshot": 1.0, "epochs": 30, "batch_size": 16, "learning_rate": 2e-05,
            "weight_decay": 0.01, "max_position_embeddings": 512, **said, **hyperparameters,
        },
        "metrics": {"EDRM": scores[0], "spearman_correlation_coef": scores[1]},
    }
    directory = runs.repository / "runs" / "clister-regr"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(json.dumps(run))


BEFORE_THE_LOWEST_RMSE = (" computed before such a run said which epoch it keeps: the model of the epoch whose RMSE is the highest on the validation set "
                          "was kept, and the scores are the ones of this model. Their EDRM also counts a predicted score outside of 0 to 5 as an answer that is missing. "
                          "The command that trains computes these runs again, under other names.")


def test_similarity_runs_of_before_are_said_to_have_kept_another_epoch(runs):
    """The runs of a similarity task kept the epoch of their highest RMSE: they are still averaged, and the tool says what their scores are."""
    similarity_run(runs, "first", scores=(0.5, 0.2), seed=0)
    similarity_run(runs, "second", scores=(0.7, 0.4), seed=1)
    # The run of an encoder on another task, and the one of a decoder on this one, keep the epoch that they kept
    runs.write_run("classification")
    similarity_run(runs, "decoder", scores=(0.1, 0.1), architecture="decoder", method="zero_shot", prompt="default", prompt_digest="0123456789abcdef", shots=None)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "2 runs of a similarity task were" + BEFORE_THE_LOWEST_RMSE in completed.stdout
    assert sorted(runs.results()["some/model"]["clister|regr|1.0"]["edrm"]) == [0.5, 0.7]

    # One run of before is said as one run
    (runs.repository / "runs" / "clister-regr" / "second.json").unlink()
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "1 run of a similarity task was" + BEFORE_THE_LOWEST_RMSE in completed.stdout


def test_similarity_runs_of_before_are_not_averaged_with_the_ones_that_keep_their_best_epoch(runs):
    """A run that keeps the epoch of its highest EDRM says so: its scores are the ones of another model than the ones of a run of before, and they are not averaged together."""
    similarity_run(runs, "before", scores=(0.5, 0.2), seed=0)
    similarity_run(runs, "before_too", scores=(0.6, 0.3), seed=1)
    similarity_run(runs, "now", kept_epoch="highest edrm", scores=(0.7, 0.8), seed=0)
    # A run that chose its epoch on the lowest RMSE of its validation set is neither a run of before nor one of today
    similarity_run(runs, "between", kept_epoch="lowest rmse", scores=(0.65, 0.7), seed=2)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and not (runs.reports / "results.json").exists()
    assert ("some/model | clister-regr | 1.0 of the training set\n"
            "    kept_epoch (the epoch whose model a run keeps, for a similarity, a classification and questions: a run that does not say it kept the one of the highest RMSE "
            "of the validation set for a similarity, and of the highest accuracy for the other ones)\n"
            "        not set: 2 run(s)\n") in completed.stderr
    assert "        highest edrm: 1 run(s)\n            runs/clister-regr/now.json\n" in completed.stderr and "--ignore kept_epoch" in completed.stderr
    assert "        lowest rmse: 1 run(s)\n            runs/clister-regr/between.json\n" in completed.stderr
    # The runs of before are the ones that say nothing: two, and not the one that kept the epoch of its lowest RMSE
    assert "2 runs of a similarity task were" + BEFORE_THE_LOWEST_RMSE in completed.stdout

    # Once the other runs are moved away, the ones of today are averaged, and nothing is said of them
    for name in ("before", "before_too", "between"):
        (runs.repository / "runs" / "clister-regr" / f"{name}.json").unlink()
    similarity_run(runs, "now_too", kept_epoch="highest edrm", scores=(0.9, 0.6), seed=1)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "of a similarity task" not in completed.stdout
    assert sorted(runs.results()["some/model"]["clister|regr|1.0"]["spearman_correlation_coef"]) == [0.6, 0.8]


def test_runs_in_half_precision_are_not_averaged_with_the_ones_in_single_precision(runs):
    """The numbers of a run that is computed with 16 bits are not the ones of single precision: the two are not averaged together unless it is asked."""
    runs.write_run("single", seed=0, scores=(0.5, 0.25))
    runs.write_run("single_too", seed=1, scores=(0.6, 0.35), half_precision=None)
    runs.write_run("half", seed=0, scores=(0.7, 0.45), half_precision=True)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and not (runs.reports / "results.json").exists()
    assert ("    half_precision (the fine-tuning of an encoder with numbers of 16 bits where 32 are not needed: a run that does not say it was computed in single precision)\n"
            "        not set: 2 run(s)\n") in completed.stderr
    assert "        True: 1 run(s)\n            runs/morfitt-cls/half.json\n" in completed.stderr and "--ignore half_precision" in completed.stderr
    completed = runs.collect_and_average_scores("--ignore", "half_precision")
    assert completed.returncode == 0 and sorted(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == [0.5, 0.6, 0.7]


def test_runs_of_another_optimizer_are_gathered_apart(runs):
    """The runs that Muon trained are not the ones that the AdamW of the library trained: they have a name of their own in the scores, and are not averaged with them."""
    runs.write_run("adamw", seed=0, scores=(0.5, 0.25))
    # A run of today that asks for no other optimizer says that it has none: it is gathered with the runs of before, which said nothing
    runs.write_run("adamw_too", seed=1, scores=(0.6, 0.35), optimizer=None)
    runs.write_run("muon", seed=0, scores=(0.7, 0.45), optimizer="muon")
    runs.write_run("muon_too", seed=1, scores=(0.8, 0.55), optimizer="muon")
    # The runs of a decoder that is trained are named with what they trained, then with their optimizer
    lora = {"model": "some/writer", "architecture": "decoder", "method": "lora", "prompt": "default", "prompt_file": "recipes/fr/morfitt/prompts/cls.yaml",
            "prompt_digest": "0123456789abcdef", "epochs": 3, "batch_size": 4, "learning_rate": 2e-4, "weight_decay": 0.0, "max_position_embeddings": None,
            "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
    runs.write_run("lora", seed=0, scores=(0.3, 0.3), **lora)
    runs.write_run("lora_muon", seed=0, scores=(0.4, 0.4), optimizer="muon", **lora)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert {name: sorted(scores["morfitt|cls|1.0"]["macro_f1"]) for name, scores in runs.results().items()} == {
        "some/model": [0.5, 0.6], "some/model [muon]": [0.7, 0.8], "some/writer [lora]": [0.3], "some/writer [lora, muon]": [0.4]}
    averages = read_json(runs.reports / "overall_averaged_metrics.json")
    assert averages["some/model"]["morfitt|cls|1.0"] == pytest.approx({"macro_f1": 0.55, "weighted_f1": 0.3})
    assert averages["some/model [muon]"]["morfitt|cls|1.0"] == pytest.approx({"macro_f1": 0.75, "weighted_f1": 0.5})

    # Among themselves, the runs of an optimizer have to be trained in the same way, as any runs that are averaged
    runs.write_run("muon_faster", seed=2, scores=(0.9, 0.65), optimizer="muon", learning_rate=1e-4)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1
    assert "some/model [muon] | morfitt-cls | 1.0 of the training set\n    learning_rate\n" in completed.stderr and "some/model | morfitt-cls" not in completed.stderr


def run_with_scores(runs, name, task, metrics, **hyperparameters):
    """Write the results of a run with the scores that a run of today computes on its test set."""
    directory = runs.repository / "runs" / task
    directory.mkdir(parents=True, exist_ok=True)
    written = {"task": task, "model": "some/model", "model_name": "models/pretrained/some/model", "train_ratio": 1.0, "epochs": 10, "seed_draws": "order and dropout"}
    (directory / f"{name}.json").write_text(json.dumps({"hyperparameters": {**written, **hyperparameters}, "metrics": metrics}))


def classification_scores(accuracy, macro, weighted):
    return {"0": {"f1-score": 0.5}, "accuracy": accuracy, "macro avg": {"f1-score": macro}, "weighted avg": {"f1-score": weighted}}


def tagging_scores(f1, accuracy, precision, recall):
    return {"DISO": {"f1": 0.5}, "overall_f1": f1, "overall_accuracy": accuracy, "overall_precision": precision, "overall_recall": recall}


def test_main_score_that_a_file_gives_to_a_task_is_collected(runs):
    """`main_metric`, in `config.yaml` or in the YAML file of a task: the tool collects it with the scores that are kept of the runs of the task, and the table shows it."""
    run_with_scores(runs, "first", "cas-cls", classification_scores(0.9, 0.6, 0.7), seed=0)
    run_with_scores(runs, "labels", "morfitt-cls", classification_scores(0.4, 0.3, 0.2), seed=0)
    run_with_scores(runs, "words", "cas-pos", tagging_scores(0.5, 0.75, 0.25, 0.125), seed=0)
    run_with_scores(runs, "questions", "frenchmedmcqa-mcqa", {"hamming_score": 0.5, "exact_match": 0.25}, seed=0)

    def table():
        completed = run_tool("build-excel-table-of-scores", runs.repository, "--nb-run", "1", "--csv", cwd=runs.elsewhere)
        assert completed.returncode == 0, completed.stderr[-3000:]
        return [line for line in completed.stdout.splitlines() if line and not line.endswith(",")]

    # Without it: the scores that are kept of each kind of task, and the ones of the table of the benchmark
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "Main scores" not in completed.stdout, completed.stderr[-3000:]
    of_the_benchmark = runs.results()["some/model"]
    assert {task: list(scores) for task, scores in of_the_benchmark.items()} == {
        "cas|cls|1.0": ["macro_f1", "weighted_f1"], "morfitt|cls|1.0": ["macro_f1", "weighted_f1"], "cas|pos|1.0": ["overall_f1", "overall_accuracy"],
        "frenchmedmcqa|mcqa|1.0": ["hamming_score", "exact_match"]}
    assert table()[1:] == ["CAS,POS,F1,50.0", "MorFITT,Multi-Label CLS,wF1,20.0", 'FrenchMedMCQA,"MCQA, several answers",Hammings,50.0', 'FrenchMedMCQA,"MCQA, several answers",EMR,25.0', "CAS,CLS,wF1,70.0"]

    # `config.yaml` gives it to every task that has this score: the classifications, whatever the number of their labels
    (runs.repository / "config.yaml").write_text("offline: True\nmain_metric: accuracy\n")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "Main scores that the files give: accuracy for cas-cls, accuracy for morfitt-cls.\n" in completed.stdout
    collected = runs.results()["some/model"]
    assert collected["cas|cls|1.0"] == {"accuracy": [0.9], "macro_f1": [0.6], "weighted_f1": [0.7]} and list(collected["cas|cls|1.0"]) == ["accuracy", "macro_f1", "weighted_f1"]
    assert collected["morfitt|cls|1.0"]["accuracy"] == [0.4] and collected["cas|pos|1.0"] == of_the_benchmark["cas|pos|1.0"]
    assert read_json(runs.reports / "overall_averaged_metrics.json")["some/model"]["cas|cls|1.0"]["accuracy"] == pytest.approx(0.9)
    assert table()[1:] == ["CAS,POS,F1,50.0", "MorFITT,Multi-Label CLS,Acc,40.0", 'FrenchMedMCQA,"MCQA, several answers",Hammings,50.0', 'FrenchMedMCQA,"MCQA, several answers",EMR,25.0', "CAS,CLS,Acc,90.0"]

    # The YAML file of a task gives the one of this task, and a task that has two scores in the table then has one
    for recipe, file, score in (("cas", "pos.yaml", "overall_recall"), ("frenchmedmcqa", "mcqa.yaml", "exact_match"), ("cas", "cls.yaml", "macro_f1")):
        (runs.repository / "recipes" / "fr" / recipe / "yaml").mkdir(parents=True, exist_ok=True)
        (runs.repository / "recipes" / "fr" / recipe / "yaml" / file).write_text(f"main_metric: {score}\n")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert ("Main scores that the files give: accuracy for cas-cls, overall_recall for cas-pos, exact_match for frenchmedmcqa-mcqa, accuracy for morfitt-cls.\n"
            in completed.stdout)
    collected = runs.results()["some/model"]
    assert collected["cas|pos|1.0"] == {"overall_recall": [0.125], "overall_f1": [0.5], "overall_accuracy": [0.75]}
    assert collected["frenchmedmcqa|mcqa|1.0"] == {"exact_match": [0.25], "hamming_score": [0.5]} and list(collected["frenchmedmcqa|mcqa|1.0"]) == ["exact_match", "hamming_score"]
    assert table()[1:] == ["CAS,POS,R,12.5", "MorFITT,Multi-Label CLS,Acc,40.0", 'FrenchMedMCQA,"MCQA, several answers",EMR,25.0', "CAS,CLS,Acc,90.0"]
    # Without `config.yaml`, the YAML file of the classification gives its own
    (runs.repository / "config.yaml").unlink()
    assert runs.collect_and_average_scores().returncode == 0
    assert list(runs.results()["some/model"]["cas|cls|1.0"]) == ["macro_f1", "weighted_f1"] and list(runs.results()["some/model"]["morfitt|cls|1.0"]) == ["macro_f1", "weighted_f1"]
    assert table()[1:] == ["CAS,POS,R,12.5", "MorFITT,Multi-Label CLS,wF1,20.0", 'FrenchMedMCQA,"MCQA, several answers",EMR,25.0', "CAS,CLS,mF1,60.0"]

    # A run whose results do not have the main score of its task: a run of the first scripts, for instance
    (runs.repository / "config.yaml").write_text("main_metric: accuracy\n")
    runs.write_run("of_the_first_scripts", task="essai-cls", seed=0)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and completed.stdout.endswith("Reading run results...\n")
    assert completed.stderr.splitlines()[-1] == ("runs/essai-cls/of_the_first_scripts.json: the results of this run do not have `accuracy`, the main score that a file gives to "
                                                 "essai-cls (`main_metric`, in the YAML file of the task or in config.yaml).")
    (runs.repository / "runs" / "essai-cls" / "of_the_first_scripts.json").unlink()
    # A score that the YAML file of a task gives and that the task does not have
    (runs.repository / "recipes" / "fr" / "cas" / "yaml" / "pos.yaml").write_text("main_metric: weighted_f1\n")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr.splitlines()[-1] == (f"`main_metric`: 'weighted_f1' is not a score of cas-pos, in {runs.repository / 'recipes' / 'fr' / 'cas' / 'yaml' / 'pos.yaml'}. "
                                                 "The main score of this task is one of the scores of its test set: overall_f1, overall_accuracy, overall_precision, overall_recall.")


def test_accuracy_of_the_questions_that_have_one_right_answer_is_collected(runs):
    """Their accuracy is what is collected of their runs and what the table shows, read as the exact match ratio in the results of the runs of before: the other questions have their two scores."""
    today = {"accuracy": 0.5, "hamming_score": 0.5, "exact_match": 0.5}
    run_with_scores(runs, "today", "medexpqa-mcqa", today, seed=0)
    # A run of before: its results have no accuracy, which they have as their exact match ratio. It is averaged with the runs of today
    run_with_scores(runs, "before", "medexpqa-mcqa", {"hamming_score": 0.5, "exact_match": 0.5}, seed=1)
    # A decoder that named several answers to some questions, before: they count for a part in its Hamming score, and are wrong answers
    run_with_scores(runs, "writer", "mediqal-mcqa_mcqu", {"hamming_score": 0.375, "exact_match": 0.25}, seed=0)
    run_with_scores(runs, "candidates", "frbmedqa-mcqa", {"accuracy": 0.75, "hamming_score": 0.75, "exact_match": 0.75}, seed=0)
    run_with_scores(runs, "several", "frenchmedmcqa-mcqa", {"hamming_score": 0.5, "exact_match": 0.25}, seed=0)
    run_with_scores(runs, "sets", "mediqal-mcqa_mcqm", {"hamming_score": 0.625, "exact_match": 0.125}, seed=0)
    # The same task in another language of its corpus, and the questions of a corpus of another language
    run_with_scores(runs, "spanish", "medexpqa-mcqa@es", {"accuracy": 0.25, "hamming_score": 0.25, "exact_match": 0.25}, seed=0)
    run_with_scores(runs, "of_another_corpus", "headqa-mcqa", {"accuracy": 0.125, "hamming_score": 0.125, "exact_match": 0.125}, seed=0)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "Main scores" not in completed.stdout, completed.stderr[-3000:]
    assert runs.results()["some/model"] == {
        "medexpqa|mcqa|1.0": {"accuracy": [0.5, 0.5]}, "mediqal|mcqa_mcqu|1.0": {"accuracy": [0.25]}, "frbmedqa|mcqa|1.0": {"accuracy": [0.75]},
        "frenchmedmcqa|mcqa|1.0": {"hamming_score": [0.5], "exact_match": [0.25]}, "mediqal|mcqa_mcqm|1.0": {"hamming_score": [0.625], "exact_match": [0.125]},
        "medexpqa|mcqa@es|1.0": {"accuracy": [0.25]}, "headqa|mcqa|1.0": {"accuracy": [0.125]},
    }
    completed = run_tool("build-excel-table-of-scores", runs.repository, "--nb-run", "1", "--csv", cwd=runs.elsewhere)
    assert completed.returncode == 0 and " has no " not in completed.stderr, completed.stderr[-3000:]
    # The table of the benchmark names the questions by the number of their right answers
    assert [line for line in completed.stdout.splitlines() if line and not line.endswith(",")][1:] == [
        'FrenchMedMCQA,"MCQA, several answers",Hammings,50.0', 'FrenchMedMCQA,"MCQA, several answers",EMR,25.0',
        'MediQAl,"MCQA, one answer",Acc,25.0', 'MediQAl,"MCQA, several answers",Hammings,62.5', 'MediQAl,"MCQA, several answers",EMR,12.5',
        'MedExpQA,"MCQA, one answer",Acc,50.0', 'FrBMedQA,"MCQA, one answer",Acc,75.0']

    # A file gives another main score to one of these tasks: it is collected with the accuracy, and is the row of the task
    (runs.repository / "recipes" / "fr" / "medexpqa" / "yaml").mkdir(parents=True)
    (runs.repository / "recipes" / "fr" / "medexpqa" / "yaml" / "mcqa.yaml").write_text("main_metric: hamming_score\n")
    (runs.repository / "runs" / "medexpqa-mcqa" / "before.json").unlink()
    run_with_scores(runs, "today", "medexpqa-mcqa", {"accuracy": 0.5, "hamming_score": 0.625, "exact_match": 0.5}, seed=0)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "Main scores that the files give: hamming_score for medexpqa-mcqa, hamming_score for medexpqa-mcqa@es.\n" in completed.stdout, completed.stderr[-3000:]
    collected = runs.results()["some/model"]
    assert collected["medexpqa|mcqa|1.0"] == {"hamming_score": [0.625], "accuracy": [0.5]} and list(collected["medexpqa|mcqa|1.0"]) == ["hamming_score", "accuracy"]
    assert collected["frbmedqa|mcqa|1.0"] == {"accuracy": [0.75]}
    completed = run_tool("build-excel-table-of-scores", runs.repository, "--nb-run", "1", "--csv", cwd=runs.elsewhere)
    assert 'MedExpQA,"MCQA, one answer",Hammings,62.5' in completed.stdout.splitlines() and not [line for line in completed.stdout.splitlines() if line.startswith("MedExpQA,") and "Acc" in line]
    # The accuracy is not a score of the questions that have several right answers
    (runs.repository / "recipes" / "fr" / "frenchmedmcqa" / "yaml").mkdir(parents=True)
    (runs.repository / "recipes" / "fr" / "frenchmedmcqa" / "yaml" / "mcqa.yaml").write_text("main_metric: accuracy\n")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and completed.stderr.splitlines()[-1].endswith("The main score of this task is one of the scores of its test set: hamming_score, exact_match.")


def test_evaluations_of_the_models_of_another_task_are_gathered_under_their_own_name(runs):
    """The results of the evaluation of a model on the test set of another task than its own are with the runs of this task, and are not averaged with them."""
    for seed, (accuracy, tested) in enumerate(((0.9, None), (0.7, ["essai-cls"]), (0.5, ["essai-cls", "frenchmedmcqa-cls"]))):
        # The runs of the task, which were given other tasks to test their model on, or none: one run for each seed
        run_with_scores(runs, f"of_the_task_{seed}", "cas-cls", classification_scores(accuracy, 0.6, 0.7), seed=seed, test=tested)
    for seed, weighted in enumerate((0.25, 0.75)):
        run_with_scores(runs, f"tested_{seed}", "cas-cls", classification_scores(0.5, 0.5, weighted), seed=seed, trained_on="essai-cls", test=None)
    run_with_scores(runs, "elsewhere", "cas-cls", classification_scores(0.5, 0.5, 0.125), seed=0, trained_on="diamed-cls")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = runs.results()
    assert sorted(results) == ["some/model", "some/model [trained on diamed-cls]", "some/model [trained on essai-cls]"]
    assert sorted(results["some/model"]["cas|cls|1.0"]["weighted_f1"]) == [0.7, 0.7, 0.7]
    assert sorted(results["some/model [trained on essai-cls]"]["cas|cls|1.0"]["weighted_f1"]) == [0.25, 0.75]
    assert results["some/model [trained on diamed-cls]"]["cas|cls|1.0"]["weighted_f1"] == [0.125]
    averages = read_json(runs.reports / "overall_averaged_metrics.json")
    assert averages["some/model [trained on essai-cls]"]["cas|cls|1.0"]["weighted_f1"] == pytest.approx(0.5)
    assert "trained before" not in completed.stdout
    # A run of before, and the evaluation of its model: what is said of the runs that are to compute again counts the run
    run_with_scores(runs, "of_before", "essai-cls", classification_scores(0.5, 0.5, 0.5), seed=0, seed_draws=None)
    run_with_scores(runs, "tested_before", "cas-cls", classification_scores(0.5, 0.5, 0.375), seed=2, trained_on="pxcorpus-cls", trained_on_subset=None, seed_draws=None)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "1 run was trained before the seed of a run drew" in completed.stdout, completed.stdout + completed.stderr[-2000:]
    assert runs.results()["some/model [trained on pxcorpus-cls]"]["cas|cls|1.0"]["weighted_f1"] == [0.375]
    # The evaluations of the models of before and of today are not averaged together, as their runs are not
    run_with_scores(runs, "tested_today", "cas-cls", classification_scores(0.5, 0.5, 0.625), seed=3, trained_on="pxcorpus-cls", trained_on_subset=None)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and "some/model [trained on pxcorpus-cls] | cas-cls | 1.0 of the training set" in completed.stderr and "    seed_draws (" in completed.stderr


def test_runs_that_were_given_their_scores_are_averaged_by_the_epoch_that_they_keep(runs):
    """The main score of a task changes nothing to a run, and the score that a run is given for its model is compared by the epoch that the run keeps."""
    kept = {"kept_epoch": "highest weighted_f1"}
    run_with_scores(runs, "of_the_task", "cas-cls", classification_scores(0.9, 0.6, 0.7), seed=0, **kept)
    # A run that was given the score of its task, and a main score: the run of the task
    run_with_scores(runs, "given", "cas-cls", classification_scores(0.8, 0.5, 0.6), seed=1, selection_metric="weighted_f1", main_metric="accuracy", **kept)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert sorted(runs.results()["some/model"]["cas|cls|1.0"]["weighted_f1"]) == [0.6, 0.7] and "Main scores" not in completed.stdout
    # A run that chose its model on another score keeps another epoch: it is not averaged with them
    run_with_scores(runs, "on_the_accuracy", "cas-cls", classification_scores(0.7, 0.4, 0.5), seed=2, selection_metric="accuracy", kept_epoch="highest accuracy")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and "    kept_epoch (" in completed.stderr and "selection_metric" not in completed.stderr and "main_metric" not in completed.stderr
    assert "        highest accuracy: 1 run(s)\n            runs/cas-cls/on_the_accuracy.json\n" in completed.stderr


def test_table_of_the_benchmark_says_the_main_score_that_was_not_collected(runs):
    """The scores were collected before a file gave its main score to a task: the row of the task is empty, and the tool says which tool collects it."""
    from drbenchmark.tools.scores import build_excel_table_of_scores as table

    run_with_scores(runs, "first", "cas-cls", classification_scores(0.9, 0.6, 0.7), seed=0)
    run_with_scores(runs, "words", "cas-pos", tagging_scores(0.5, 0.75, 0.25, 0.125), seed=0)
    assert runs.collect_and_average_scores().returncode == 0
    (runs.repository / "config.yaml").write_text("main_metric: accuracy\n")
    completed = run_tool("build-excel-table-of-scores", runs.repository, "--nb-run", "1", "--csv", cwd=runs.elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert "CAS,POS,F1,50.0" in lines and "CAS,CLS,Acc," in lines and not [line for line in lines if line.startswith("CAS,CLS,wF1")]
    said = [line for line in completed.stderr.splitlines() if " has no " in line]
    assert said == [f"WARNING:root:{runs.reports / 'results.json'} has no accuracy for cas-cls, the main score that a file gives to this task: "
                    "`python -m drbenchmark.tools.cli collect-and-average-scores` collects it."]
    # Once they are collected again, nothing is said
    assert runs.collect_and_average_scores().returncode == 0
    completed = run_tool("build-excel-table-of-scores", runs.repository, "--nb-run", "1", "--csv", cwd=runs.elsewhere)
    assert "CAS,CLS,Acc,90.0" in completed.stdout.splitlines() and " has no " not in completed.stderr
    # A task that has no score at all lacks nothing, and neither does one whose main score is among the scores of one of its models
    results = {"a/model": {"cas|cls|1.0": {"macro_f1": [0.5]}, "morfitt|cls|1.0": {"accuracy": [0.5], "macro_f1": [0.5]}},
               "another/model": {"cas|cls|0.5": {"weighted_f1": [0.5]}, "morfitt|cls|1.0": {"macro_f1": [0.4]}}}
    given = "the main score that a file gives to this task"
    assert table.not_collected(results, {"cas-cls": "accuracy", "morfitt-cls": "accuracy", "essai-cls": "accuracy", "cas-pos": "overall_recall"}) == {"cas-cls": ("accuracy", given)}
    assert table.not_collected(results, {}) == {} and table.not_collected({}, {"cas-cls": "accuracy"}) == {} == table.not_collected(results, {}, ["cas-cls", "morfitt-cls"])

    # The questions that have one right answer: their accuracy was collected as their exact match ratio before it was their score
    before = {"a/model": {"medexpqa|mcqa|1.0": {"hamming_score": [0.5], "exact_match": [0.5]}, "frenchmedmcqa|mcqa|1.0": {"hamming_score": [0.5], "exact_match": [0.25]},
                          "mediqal|mcqa_mcqu|1.0": {"accuracy": [0.5]}}}
    of_one = "the score of the questions that have one right answer"
    tasks = ["medexpqa-mcqa", "frenchmedmcqa-mcqa", "mediqal-mcqa_mcqu", "frbmedqa-mcqa", "cas-cls"]
    assert table.not_collected(before, {}, tasks) == {"medexpqa-mcqa": ("accuracy", of_one)} and table.not_collected(before, {}) == {}
    # The main score that a file gives to one of these tasks is the one that its row shows
    assert table.not_collected(before, {"medexpqa-mcqa": "hamming_score"}, tasks) == {}
    assert table.not_collected(before, {"medexpqa-mcqa": "accuracy", "mediqal-mcqa_mcqu": "exact_match"}, tasks) == {"medexpqa-mcqa": ("accuracy", given), "mediqal-mcqa_mcqu": ("exact_match", given)}
    (runs.repository / "config.yaml").unlink()
    (runs.reports / "results.json").write_text(json.dumps({"some/model": before["a/model"]}))
    completed = run_tool("build-excel-table-of-scores", runs.repository, "--nb-run", "1", "--csv", cwd=runs.elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert 'MedExpQA,"MCQA, one answer",Acc,' in lines and 'MediQAl,"MCQA, one answer",Acc,50.0' in lines and 'FrenchMedMCQA,"MCQA, several answers",EMR,25.0' in lines
    assert [line for line in completed.stderr.splitlines() if " has no " in line] == [
        f"WARNING:root:{runs.reports / 'results.json'} has no accuracy for medexpqa-mcqa, {of_one}: `python -m drbenchmark.tools.cli collect-and-average-scores` collects it."]


def test_rows_of_the_table_of_the_benchmark_have_the_main_score_of_their_task():
    """The rows of the table are the ones of the benchmark, but for the tasks that a file gives a main score: one row, for this score."""
    from drbenchmark.tools.scores import build_excel_table_of_scores as table

    assert table.rows_of_the_table({}) == table.order
    rows = table.rows_of_the_table({"cas-cls": "macro_f1", "morfitt-cls": "accuracy", "clister-regr": "spearman_correlation_coef", "quaero-ner_emea": "overall_f1",
                                    "mine-cls": "accuracy", "deft2019-ner": "overall_recall"})
    assert len(rows) == len(table.order) - 1 and [row for row in rows if row not in table.order] == [("morfitt", "mcls", "accuracy"), ("cas", "cls", "macro_f1")]
    assert [row for row in table.order if row not in rows] == [("morfitt", "mcls", "weighted_f1"), ("clister", "regr", "edrm"), ("cas", "cls", "weighted_f1")]
    # In their places, and every score has a name
    assert [row[:2] for row in rows if row[:2] != ("clister", "regr")] == [row[:2] for row in table.order if row[:2] != ("clister", "regr")]
    assert rows[rows.index(("clister", "regr", "spearman_correlation_coef")) + 1] == ("deft2020", "regr", "edrm")
    assert all(score in table.metric2pretty for _, _, score in rows)


BEFORE_THE_SEED_DREW_THE_TRAINING = (
    " trained before the seed of a run drew the order of its examples and what its training drops: these runs all have the order and the dropout of one seed, "
    "and the standard deviation of their scores is the one of the weights that are added to their model alone. "
    "The command that trains computes these runs again, under other names.")


def test_runs_of_before_are_said_to_have_the_order_and_the_dropout_of_one_seed(runs):
    """The runs that were trained before their seed drew the order of their examples and their dropout are still averaged: the tool says what their deviations are the ones of."""
    decoder = {"architecture": "decoder", "prompt": "default", "prompt_digest": "0123456789abcdef", "model": "some/decoder"}
    runs.write_run("first", scores=(0.5, 0.25), seed=0)
    runs.write_run("second", scores=(0.7, 0.45), seed=1)
    # A decoder that was trained is one of them: its small matrices were drawn with its seed, and nothing else
    runs.write_run("trained", task="cas-cls", seed=0, method="lora", **decoder)
    # A run that trains nothing draws nothing while it trains, and a run of today says what its seed draws
    runs.write_run("asked", task="cas-cls", seed=0, method="zero_shot", **decoder)
    runs.write_run("shown", task="cas-cls", seed=0, method="few_shot", shots=5, **decoder)
    runs.write_run("today", task="essai-cls", seed=0, seed_draws="order and dropout")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "3 runs were" + BEFORE_THE_SEED_DREW_THE_TRAINING in completed.stdout
    assert sorted(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == [0.5, 0.7]

    # One run of before is said as one run
    for name in ("second", "trained"):
        (runs.repository / "runs" / ("cas-cls" if name == "trained" else "morfitt-cls") / f"{name}.json").unlink()
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "1 run was" + BEFORE_THE_SEED_DREW_THE_TRAINING in completed.stdout
    # Without a run of before, nothing is said
    (runs.repository / "runs" / "morfitt-cls" / "first.json").unlink()
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "the seed of a run" not in completed.stdout


def test_runs_of_before_are_not_averaged_with_the_ones_whose_seed_draws_their_training(runs):
    """A run whose seed draws the order of its examples and its dropout says so: it is not a run of before, which had the ones of one seed, and they are not averaged together."""
    runs.write_run("before", scores=(0.5, 0.25), seed=0)
    runs.write_run("before_too", scores=(0.6, 0.35), seed=1)
    runs.write_run("now", scores=(0.4, 0.15), seed=0, seed_draws="order and dropout")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and not (runs.reports / "results.json").exists()
    assert ("some/model | morfitt-cls | 1.0 of the training set\n"
            "    seed_draws (what the seed of a run draws while the run trains, the order of its examples and what its training drops: "
            "a run that does not say it was trained with the order and the dropout of one seed, whatever its own)\n"
            "        not set: 2 run(s)\n") in completed.stderr
    assert "        order and dropout: 1 run(s)\n            runs/morfitt-cls/now.json\n" in completed.stderr and "--ignore seed_draws" in completed.stderr
    # The difference can be accepted, as any other one
    completed = runs.collect_and_average_scores("--ignore", "seed_draws")
    assert completed.returncode == 0 and sorted(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == [0.4, 0.5, 0.6]

    # Once the runs of before are moved away, the ones of today are averaged, and nothing is said of them
    for name in ("before", "before_too"):
        (runs.repository / "runs" / "morfitt-cls" / f"{name}.json").unlink()
    runs.write_run("now_too", scores=(0.8, 0.55), seed=1, seed_draws="order and dropout")
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "the seed of a run" not in completed.stdout
    assert sorted(runs.results()["some/model"]["morfitt|cls|1.0"]["macro_f1"]) == [0.4, 0.8]


FLAUBERT = "flaubert/flaubert_base_uncased"


def tagging_run(runs, name, model_name="../../../models/flaubert_flaubert_base_uncased", label_of_a_word=None, scores=(0.6, 0.9), task="cas-pos", **hyperparameters):
    """Write the results of a run of a task that labels words: a run of FlauBERT of before does not say which label it scored for a word."""
    said = {"label_of_a_word": label_of_a_word} if label_of_a_word is not None else {}
    run = {
        "hyperparameters": {
            "task": task, "model_name": model_name, "fewshot": 1.0, "epochs": 10, "batch_size": 16, "learning_rate": 2e-05,
            "weight_decay": 0.01, "max_position_embeddings": 512, **said, **hyperparameters,
        },
        "metrics": {"overall_f1": scores[0], "overall_accuracy": scores[1]},
    }
    directory = runs.repository / "runs" / task
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(json.dumps(run))


BEFORE_ONE_LABEL_PER_WORD = (" computed before such a run scored one label per word: the label of each sub-token of a word was scored, and the scores are not "
                             "the ones of the words. The command that trains computes these runs again, under other names.")


def test_flaubert_runs_of_before_are_said_to_have_scored_the_sub_tokens(runs):
    """The runs of FlauBERT on a task that labels words scored one label per sub-token: they are still averaged, and the tool says what their scores are."""
    tagging_run(runs, "first", scores=(0.5, 0.8), seed=0)
    # A run of the first scripts names its model by where it read it, and a later one by its name, wherever it read it
    tagging_run(runs, "second", scores=(0.7, 0.9), seed=1, model_name="/somewhere/a_copy_of_the_model", model=FLAUBERT)
    # The runs of another model on this task, the ones of FlauBERT on a task that reads a text, and a decoder, scored what they score
    tagging_run(runs, "another_model", model_name="../../../models/some_model")
    tagging_run(runs, "another_model_in_a_directory_of_flaubert", model_name="/models/flaubert/a_copy_of_another_model", model="some/model", seed=1)
    runs.write_run("classification", model_name="../../../models/flaubert_flaubert_base_uncased")
    tagging_run(runs, "decoder", model_name="flaubert/a_decoder", architecture="decoder", method="zero_shot", prompt="default", prompt_digest="0123456789abcdef", shots=None)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "2 runs of FlauBERT on a task that labels words were" + BEFORE_ONE_LABEL_PER_WORD in completed.stdout
    assert sorted(runs.results()[FLAUBERT]["cas|pos|1.0"]["overall_f1"]) == [0.5, 0.7]

    # One run of before is said as one run
    (runs.repository / "runs" / "cas-pos" / "second.json").unlink()
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "1 run of FlauBERT on a task that labels words was" + BEFORE_ONE_LABEL_PER_WORD in completed.stdout
    # Without a run of before, nothing is said
    (runs.repository / "runs" / "cas-pos" / "first.json").unlink()
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0 and "FlauBERT" not in completed.stdout


def test_flaubert_runs_of_before_are_not_averaged_with_the_ones_that_score_one_label_per_word(runs):
    """A run that scores one label per word says so: its scores are not the ones of the sub-tokens of a run of before, and they are not averaged together."""
    tagging_run(runs, "before", scores=(0.5, 0.8), seed=0)
    tagging_run(runs, "before_too", scores=(0.6, 0.9), seed=1)
    tagging_run(runs, "now", label_of_a_word="first sub-token", scores=(0.4, 0.7), seed=0)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 1 and not (runs.reports / "results.json").exists()
    assert (f"{FLAUBERT} | cas-pos | 1.0 of the training set\n"
            "    label_of_a_word (the sub-token whose label is the one of its word, for FlauBERT on a task that labels words: "
            "a run that does not say it scored one label per sub-token)\n"
            "        not set: 2 run(s)\n") in completed.stderr
    assert "        first sub-token: 1 run(s)\n            runs/cas-pos/now.json\n" in completed.stderr and "--ignore label_of_a_word" in completed.stderr

    # Once the runs of before are moved away, the ones of today are averaged, and nothing is said of them
    for name in ("before", "before_too"):
        (runs.repository / "runs" / "cas-pos" / f"{name}.json").unlink()
    tagging_run(runs, "now_too", label_of_a_word="first sub-token", scores=(0.8, 0.5), seed=1)
    completed = runs.collect_and_average_scores()
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "FlauBERT" not in completed.stdout
    assert sorted(runs.results()[FLAUBERT]["cas|pos|1.0"]["overall_accuracy"]) == [0.5, 0.7]
