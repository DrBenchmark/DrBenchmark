"""Tests of the command that trains, `drbenchmark.train.cli`, with fake scripts instead of the ones of the recipes, but for one test."""

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MODELS_FILE, MODELS_OF_THE_FILE, RECIPES, REPO, TASKS, Task, copy_package, python_m, read_json

from drbenchmark import dependencies
from drbenchmark.train import arguments as script_arguments, cli, run as run_module

MODEL = "some org/a model"  # with a space, to check that it is given as one argument

# A run that the command started: its task, then the model, the subset when the script reads several,
# and the options, in the directory that the command is run from
Call = collections.namedtuple("Call", "task arguments directory")

# A script that only records how it is started. It finds what it has to do for its task in a file:
# several tasks of a recipe have the same script, with another YAML file or another subset.
FAKE_SCRIPT = """
import json, os, sys, time

started = time.time()
arguments = sys.argv[1:]
given = {name: arguments[arguments.index(name) + 1] if name in arguments else None for name in ("--config", "--subset")}
# The script is given by its path: the directory of its recipe names its corpus
script = os.path.abspath(sys.argv[0])
recipe = os.path.basename(os.path.dirname(os.path.dirname(script)))
with open(%(tasks)r) as f:
    task = json.load(f)["|".join([recipe, os.path.basename(script), os.path.basename(str(given["--config"])), str(given["--subset"])])]
# One line per call: the task, the program, the script, the current directory, then each argument, all followed by a tab
with open(%(calls)r, "a") as f:
    f.write("\\t".join([task["name"], sys.executable, script, os.path.realpath(os.getcwd()), *arguments]) + "\\t\\n")
if task["already_computed"]:
    # As a recipe does when the results of its run exist
    with open(os.environ["DRBENCHMARK_RUN_STATUS"], "w") as f:
        json.dump({"status": "already computed"}, f)
# A run takes some time, and says something: the GPU that it is given, when it started and when it ended
print("Training", task["name"], "with the seed", arguments[arguments.index("--seed") + 1], flush=True)
time.sleep(float(os.environ.get("FAKE_RUN_SECONDS", "0")))
with open(%(calls)r + ".runs", "a") as f:
    f.write(json.dumps({"task": task["name"], "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "started": started, "ended": time.time()}) + "\\n")
sys.exit(task["exit_code"])
"""


def train(*arguments, cwd=REPO, repository=REPO, **variables):
    """Run the command that trains, the one of the package of `repository`, from the directory `cwd`, with variables of the environment."""
    return python_m("drbenchmark.train.cli", *arguments, repository=repository, cwd=cwd, timeout=120, **variables)


class FakeRepository:
    """A directory with a copy of the package and scripts that only record how they are started.

    The package finds the recipes and `models.yaml` from its own location: its copy uses the fake ones.
    """

    def __init__(self, directory):
        # As the package finds it from its own location
        self.directory = directory.resolve()
        self.calls = directory / "calls.txt"
        self.tasks = directory / "tasks.json"
        directory.mkdir()
        copy_package(directory)

    def scripts_dir(self, task_name, in_its_language=False):
        """The scripts of the recipe of the corpus of a task, in the directory of the language of the corpus: French for a task of the benchmark.

        Or the ones of the recipe that the corpus has in the directory of the language of the task, for a task in another language of its corpus.
        """
        task = Task(task_name)
        return self.directory / "recipes" / (task.language if in_its_language else task.language_of_the_corpus) / task.recipe / "scripts"

    def create_scripts(self, exit_codes, already_computed=(), in_their_language=()):
        """Create the script of each task of `exit_codes`, which ends with the exit code given for the task.

        The scripts of the tasks of `already_computed` say, as a recipe does, that the
        results of their run exist. The scripts of the tasks of `in_their_language`, which are
        tasks in another language of their corpus, are the ones of the recipe of this language.
        """
        tasks = read_json(self.tasks) if self.tasks.exists() else {}
        for task_name, exit_code in exit_codes.items():
            task = Task(task_name)
            scripts_dir = self.scripts_dir(task_name, task_name in in_their_language)
            scripts_dir.mkdir(parents=True, exist_ok=True)
            (scripts_dir / task.script).write_text(FAKE_SCRIPT % {"tasks": str(self.tasks), "calls": str(self.calls)})
            # What the command gives to the script says which task it is
            tasks["|".join([task.recipe, task.script, task.config_path.name, str(task.cli_subset)])] = {
                "name": task_name, "exit_code": exit_code, "already_computed": task_name in already_computed,
            }
        self.tasks.write_text(json.dumps(tasks))

    def run(self, *arguments, cwd=None, **variables):
        """Run the command of the copy of the package, from the root of the fake repository or from `cwd`."""
        return train(*arguments, cwd=self.directory if cwd is None else cwd, repository=self.directory, **variables)

    def timed(self):
        """What each run said of itself, in the order the runs ended: [{"task", "gpu", "started", "ended"}]."""
        return [json.loads(line) for line in Path(str(self.calls) + ".runs").read_text().splitlines()]

    def config_of(self, task_name):
        """The YAML file of a task, as the command gives it to the script: by its path."""
        task = Task(task_name)
        return str(self.directory / "recipes" / task.language_of_the_corpus / task.recipe / "yaml" / task.config_path.name)

    def started(self):
        """How the scripts were started, in the order they were: [(task, program, script, directory, arguments)]."""
        lines = [line.split("\t")[:-1] for line in self.calls.read_text().splitlines()]
        return [(task, program, script, directory, arguments) for task, program, script, directory, *arguments in lines]

    def recorded_calls(self):
        """The runs that were started, in the order they were.

        A script is given its YAML file, the model, then its subset when it reads several:
        a call has the model, the subset and what follows them, the seed and the options.
        """
        calls = []
        for task_name, _, script, directory, arguments in self.started():
            task = Task(task_name)
            subset = ["--subset", task.cli_subset] if task.cli_subset else []
            config, model, rest = arguments[:2], arguments[2:4], arguments[4:]
            assert script == str(self.scripts_dir(task_name) / task.script), script
            assert config == ["--config", self.config_of(task_name)], arguments
            assert model[0] == "--model_name" and rest[:len(subset)] == subset, arguments
            calls.append(Call(task_name, [model[1], *subset[1:], *rest[len(subset):]], directory))
        return calls

    def models(self):
        """The model of each call."""
        return [call.arguments[0] for call in self.recorded_calls()]


@pytest.fixture
def fake_repository(tmp_path):
    return FakeRepository(tmp_path / "repository")


@pytest.fixture
def elsewhere(tmp_path):
    """A directory out of the repository, to run the command from."""
    directory = tmp_path / "elsewhere"
    directory.mkdir()
    return directory


def test_help_lists_every_task():
    usage = train("--help")
    assert usage.returncode == 0
    listed = usage.stdout.replace("\n", "").replace(" ", "")
    assert all(name in listed for name in TASKS)


def test_unknown_task_is_refused():
    unknown = train("--tasks", "unknown-task", "--models", MODEL)
    assert unknown.returncode == 2
    assert "invalid choice" in unknown.stderr


def test_script_of_a_task_is_started_by_python_itself(fake_repository):
    """the command starts the script of a task with the Python that runs it: neither a shell nor a launcher is needed."""
    fake_repository.create_scripts({"cas-pos": 0, "e3c-ner_clinical": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "e3c-ner_clinical", "--models", MODEL, "--epochs", "2")
    assert completed.returncode == 0, completed.stderr

    # The program, the script by its path, the current directory, which stays the one of the command, and the arguments:
    # the YAML file of the task by its path, the model, the subset, the seed and the options
    repository = fake_repository.directory
    assert fake_repository.started() == [
        ("cas-pos", sys.executable, str(repository / "recipes" / "fr" / "cas" / "scripts" / "pos.py"), str(repository),
         ["--config", str(repository / "recipes" / "fr" / "cas" / "yaml" / "pos.yaml"), "--model_name", MODEL, "--seed", "0", "--epochs", "2"]),
        ("e3c-ner_clinical", sys.executable, str(repository / "recipes" / "fr" / "e3c" / "scripts" / "ner.py"), str(repository),
         ["--config", str(repository / "recipes" / "fr" / "e3c" / "yaml" / "ner.yaml"), "--model_name", MODEL, "--subset", "French_clinical", "--seed", "0",
          "--epochs", "2"]),
    ]
    # The fake recipes have nothing but these scripts
    recipes = fake_repository.directory / "recipes" / "fr"
    assert sorted(str(path.relative_to(recipes)) for path in recipes.rglob("*") if path.is_file()) == [
        os.path.join("cas", "scripts", "pos.py"), os.path.join("e3c", "scripts", "ner.py"),
    ]


def test_recipe_that_is_still_where_the_recipes_were_is_started_there(fake_repository):
    """A recipe of one's own that nothing moved to the directory of its language: the command starts its script where it is, with its YAML file."""
    fake_repository.create_scripts({"cas-pos": 0, "e3c-ner_clinical": 0})
    recipes = fake_repository.directory / "recipes"
    shutil.move(recipes / "fr" / "cas", recipes / "cas")
    (recipes / "cas" / "yaml").mkdir()
    (recipes / "cas" / "yaml" / "pos.yaml").write_text("epochs: 1\n")
    # What a recipe of the benchmark left when it moved is not a recipe: the bytecode of its scripts, next to the recipe where it is now
    (recipes / "e3c" / "scripts" / "__pycache__").mkdir(parents=True)
    (recipes / "e3c" / "scripts" / "__pycache__" / "ner.cpython-311.pyc").write_bytes(b"")
    in_their_places = [
        ("cas-pos", str(recipes / "cas" / "scripts" / "pos.py"), ["--config", str(recipes / "cas" / "yaml" / "pos.yaml")]),
        ("e3c-ner_clinical", str(recipes / "fr" / "e3c" / "scripts" / "ner.py"), ["--config", str(recipes / "fr" / "e3c" / "yaml" / "ner.yaml")]),
    ]
    completed = fake_repository.run("--tasks", "cas-pos", "e3c-ner_clinical", "--models", MODEL)
    assert completed.returncode == 0, completed.stderr
    assert [(task, script, arguments[:2]) for task, _, script, _, arguments in fake_repository.started()] == in_their_places

    # A decoder is told where the prompts of such a recipe are looked for: next to its YAML file, where it is
    (fake_repository.directory / "models.yaml").write_text("decoders:\n  Writer: writer/model\n")
    completed = fake_repository.run("--tasks", "cas-pos", "e3c-ner_clinical")
    assert ("WARNING::2 pair(s) of a task and a model are not runs: a decoder has no prompt for cas-pos, e3c-ner_clinical (writer/model). The prompts of a task "
            "are in a file of its recipe that has the name of its YAML file: recipes/cas/prompts/pos.yaml, recipes/fr/e3c/prompts/ner.yaml.\n") in completed.stderr
    # A file that is written where the recipes are, as the prompts of the task, does not hide the recipe: each of its files is read where it is
    for directory in (recipes / "cas" / "prompts", recipes / "fr" / "cas" / "prompts"):
        directory.mkdir(parents=True)
        (directory / "pos.yaml").write_text("default:\n  user: \"{{ tokens | join(' ') }}\"\n")
    fake_repository.calls.unlink()
    completed = fake_repository.run("--tasks", "cas-pos", "e3c-ner_clinical")
    assert completed.returncode == 0, completed.stderr
    assert [(task, script, arguments[:2]) for task, _, script, _, arguments in fake_repository.started()] == in_their_places[:1]


def test_runs_every_task_model_and_iteration(fake_repository):
    """Each run of a task for a model has its seed: 0 for the first one, then 1..."""
    fake_repository.create_scripts({"cas-pos": 0, "e3c-ner_clinical": 0})
    completed = fake_repository.run(
        "--tasks", "cas-pos", "e3c-ner_clinical", "--models", MODEL, "other/model", "--nb-run", "2",
    )
    assert completed.returncode == 0, completed.stderr
    assert "ERROR" not in completed.stderr
    assert "INFO::8 run(s): 8 computed, 0 already computed, 0 failed" in completed.stderr

    assert [(call.task, call.arguments) for call in fake_repository.recorded_calls()] == [
        ("cas-pos", [MODEL, "--seed", "0"]), ("cas-pos", [MODEL, "--seed", "1"]),
        ("cas-pos", ["other/model", "--seed", "0"]), ("cas-pos", ["other/model", "--seed", "1"]),
        ("e3c-ner_clinical", [MODEL, "French_clinical", "--seed", "0"]),
        ("e3c-ner_clinical", [MODEL, "French_clinical", "--seed", "1"]),
        ("e3c-ner_clinical", ["other/model", "French_clinical", "--seed", "0"]),
        ("e3c-ner_clinical", ["other/model", "French_clinical", "--seed", "1"]),
    ]


def test_runs_are_the_same_ones_each_time(fake_repository):
    """the command asks for the same runs when it is started again: the recipes skip the ones they already computed."""
    fake_repository.create_scripts({"cas-pos": 0})
    for _ in range(2):
        assert fake_repository.run("--tasks", "cas-pos", "--models", MODEL, "--nb-run", "2").returncode == 0
    twice = [call.arguments for call in fake_repository.recorded_calls()]
    assert twice[:2] == twice[2:] == [[MODEL, "--seed", "0"], [MODEL, "--seed", "1"]]


def test_seed_of_the_first_run_can_be_chosen(fake_repository):
    fake_repository.create_scripts({"cas-pos": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL, "--nb-run", "3", "--seed", "40")
    assert completed.returncode == 0, completed.stderr
    assert [call.arguments for call in fake_repository.recorded_calls()] == [
        [MODEL, "--seed", "40"], [MODEL, "--seed", "41"], [MODEL, "--seed", "42"],
    ]
    # One message for each run: its rank among the runs that are asked for, its task, its model and its seed
    messages = [line.split("INFO::")[1] for line in completed.stderr.splitlines() if "INFO::" in line]
    assert messages == [*(f"Run {rank} of 3: cas-pos, {MODEL}, seed {seed}" for rank, seed in enumerate((40, 41, 42), start=1)),
                        "3 run(s): 3 computed, 0 already computed, 0 failed"]


def test_job_is_one_of_the_runs(fake_repository):
    """With `--job`, the command only does the run that has this number, among the ones it does without it."""
    fake_repository.create_scripts({"cas-pos": 0, "e3c-ner_clinical": 0})
    asked = ("--tasks", "cas-pos", "e3c-ner_clinical", "--models", MODEL, "other/model", "--nb-run", "2", "--epochs", "3")

    assert fake_repository.run(*asked).returncode == 0
    runs = fake_repository.recorded_calls()
    assert len(runs) == 8

    for job, run in enumerate(runs):
        fake_repository.calls.write_text("")
        completed = fake_repository.run(*asked, "--job", str(job))
        assert completed.returncode == 0, completed.stderr
        assert fake_repository.recorded_calls() == [run], job
        assert "There is no run" not in completed.stderr
        # The run keeps its rank among the eight runs that are asked for
        model, seed = run.arguments[0], run.arguments[run.arguments.index("--seed") + 1]
        assert f"INFO::Run {job + 1} of 8: {run.task}, {model}, seed {seed}\n" in completed.stderr

    # The job of a job array that is larger than the number of runs has nothing to do
    fake_repository.calls.write_text("")
    completed = fake_repository.run(*asked, "--job", "8")
    assert completed.returncode == 0
    assert "There is no run 8: 8 runs are asked for, numbered from 0" in completed.stderr
    assert fake_repository.recorded_calls() == []

    refused = fake_repository.run(*asked, "--job", "-1")
    assert refused.returncode == 2
    assert "the runs are numbered from 0: --job -1" in refused.stderr


def test_failure_of_a_job_is_the_one_of_its_run(fake_repository):
    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 3})
    asked = ("--tasks", "cas-pos", "cas-cls", "--models", MODEL)
    assert fake_repository.run(*asked, "--job", "0").returncode == 0
    assert fake_repository.run(*asked, "--job", "1").returncode == 1


def test_options_of_the_recipes_are_given_to_every_run(fake_repository):
    fake_repository.create_scripts({"cas-pos": 0, "e3c-ner_clinical": 0})
    completed = fake_repository.run(
        "--tasks", "cas-pos", "e3c-ner_clinical", "--models", MODEL, "--nb-run", "2",
        "--offline", "false", "--max_train_samples", "10", "--epochs", "2", "--train_ratio", "0.25", "--learning_rate", "2e-5",
    )
    assert completed.returncode == 0, completed.stderr

    # The seed and the five options, with their values: what the scripts are given after
    # the model and the subset, and give to the script of the recipe
    calls = fake_repository.recorded_calls()
    assert [(call.task, call.arguments[:-12]) for call in calls] == [
        ("cas-pos", [MODEL]), ("cas-pos", [MODEL]),
        ("e3c-ner_clinical", [MODEL, "French_clinical"]), ("e3c-ner_clinical", [MODEL, "French_clinical"]),
    ]
    # The recipes read in them the values that were typed
    parser = argparse.ArgumentParser()
    names = script_arguments.add_arguments(parser, but=("config",))
    for call, seed in zip(calls, (0, 1, 0, 1)):
        # The earlier name of an option, which the parser still reads, is not one of the arguments of a run
        read = script_arguments.renamed(vars(parser.parse_args(call.arguments[-12:])))
        typed = {"seed": seed, "offline": False, "max_train_samples": 10, "epochs": 2, "train_ratio": 0.25, "learning_rate": 2e-5}
        assert read == {name: typed.get(name) for name in names}


def test_each_run_is_given_the_tasks_of_its_kind_that_its_model_is_tested_on(fake_repository):
    """`--test`: the models of a task are tested on the tasks of its kind, but itself. Each run is given the ones of its task, after its other options."""
    from drbenchmark.train import cli

    assert cli.tested_by(["cas-pos", "cas-cls"], None) == {"cas-pos": [], "cas-cls": []} == cli.tested_by(["cas-pos", "cas-cls"], [])
    assert cli.tested_by(["cas-pos", "cas-cls", "essai-pos"], ["essai-pos", "essai-cls", "cas-pos", "essai-pos", "quaero-ner_emea"]) == {
        "cas-pos": ["essai-pos", "quaero-ner_emea"], "cas-cls": ["essai-cls"], "essai-pos": ["cas-pos", "quaero-ner_emea"]}
    # Several labels are not one class
    assert cli.tested_by(["cas-cls", "morfitt-cls"], ["deft2021-cls", "essai-cls"]) == {"cas-cls": ["essai-cls"], "morfitt-cls": ["deft2021-cls"]}

    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 0, "e3c-ner_clinical": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "e3c-ner_clinical", "--models", MODEL, "--epochs", "2", "--test", "essai-pos", "essai-cls", "cas-pos", "--offline", "true")
    assert completed.returncode == 0, completed.stderr
    assert [(call.task, call.arguments) for call in fake_repository.recorded_calls()] == [
        ("cas-pos", [MODEL, "--seed", "0", "--epochs", "2", "--offline", "True", "--test", "essai-pos"]),
        ("cas-cls", [MODEL, "--seed", "0", "--epochs", "2", "--offline", "True", "--test", "essai-cls"]),
        # The task of another run of the command, and the one of its kind: its own task is none of them
        ("e3c-ner_clinical", [MODEL, "French_clinical", "--seed", "0", "--epochs", "2", "--offline", "True", "--test", "essai-pos", "cas-pos"]),
    ]
    # The model of a decoder is what its run asks with: a run that only asks it, `zero_shot`, is not given the tasks, and the command says so once
    fake_repository.calls.unlink()
    (fake_repository.directory / "models.yaml").write_text("encoders:\n  Reader: reader/model\ndecoders:\n  Writer: writer/model\n")
    (fake_repository.directory / "recipes" / "fr" / "cas" / "prompts").mkdir()
    (fake_repository.directory / "recipes" / "fr" / "cas" / "prompts" / "cls.yaml").write_text("default:\n  user: \"{{ tokens | join(' ') }}\"\n")
    completed = fake_repository.run("--tasks", "cas-cls", "--test", "essai-cls", "--nb-run", "2")
    assert completed.returncode == 0, completed.stderr
    assert [(call.task, call.arguments) for call in fake_repository.recorded_calls()] == [
        ("cas-cls", ["reader/model", "--seed", "0", "--test", "essai-cls"]), ("cas-cls", ["reader/model", "--seed", "1", "--test", "essai-cls"]),
        ("cas-cls", ["writer/model", "--seed", "0"]), ("cas-cls", ["writer/model", "--seed", "1"])]
    said = ("WARNING::--test: the runs of writer/model that only ask their model (`zero_shot`) are not tested on essai-cls. Such a run shows no example and trains nothing: "
            "it has nothing of its own to test on another task. A decoder is tested after the examples that its run shows (`--shots`), or once it is trained (`--method`).\n")
    assert completed.stderr.count(said) == 1
    # A run that shows examples to its model, or that trains it, is given the tasks, and nothing is said. The scripts of this
    # repository have no YAML file: what the command line says of the method of a run is all that the command knows of it
    for typed, tested in ((("--shots", "2"), True), (("--method", "one_shot"), True), (("--method", "lora"), True), (("--shots", "0"), False), (("--method", "zero_shot"), False)):
        fake_repository.calls.unlink()
        completed = fake_repository.run("--tasks", "cas-cls", "--test", "essai-cls", *typed)
        assert completed.returncode == 0, completed.stderr
        assert [call.arguments for call in fake_repository.recorded_calls()] == [
            ["reader/model", "--seed", "0", *typed, "--test", "essai-cls"], ["writer/model", "--seed", "0", *typed, *(["--test", "essai-cls"] if tested else [])]], typed
        assert (said in completed.stderr) == (not tested), typed
    fake_repository.calls.unlink()
    for options in (("--test", "essai-cls", "--models", "Reader"), ()):
        completed = fake_repository.run("--tasks", "cas-cls", *options)
        assert completed.returncode == 0 and "--test: the runs of" not in completed.stderr, completed.stderr
    (fake_repository.directory / "models.yaml").unlink()
    # A task that is tested by no run of the command stops it before any run
    for options, said in (
            (("--tasks", "cas-pos", "--test", "essai-cls", "essai-pos"), "--test: no task of --tasks has a model to evaluate on essai-cls. A model is evaluated on the test set of another task than its own, of the same kind."),
            (("--tasks", "cas-pos", "cas-cls", "--test", "cas-pos", "clister-regr"), "--test: no task of --tasks has a model to evaluate on cas-pos, clister-regr. "),
            (("--tasks", "cas-pos", "--test", "essai-pos", "nothing"), "--test: nothing: not a task of the benchmark. " + cli.its_tasks()),
    ):
        fake_repository.calls.unlink(missing_ok=True)
        completed = fake_repository.run(*options, "--models", MODEL)
        assert completed.returncode == 1 and completed.stderr.strip().splitlines()[-1].startswith(said) and not fake_repository.calls.exists(), completed.stderr


def test_task_in_another_language_is_started_with_the_subset_of_its_language(fake_repository):
    """`--tasks e3c-ner_clinical@en`: the script of `e3c-ner_clinical` with the English subset. `all` is the tasks of the benchmark."""
    from drbenchmark.train import cli

    names = ["e3c-ner_clinical", "e3c-ner_clinical@en", "e3c-ner_temporal@it", "mantragsc-ner_medline@de"]
    fake_repository.create_scripts({name: 0 for name in names})
    completed = fake_repository.run("--tasks", "e3c-ner_clinical@en", "e3c-ner_clinical", "mantragsc-ner_medline@de", "--models", MODEL, "--test", "e3c-ner_clinical@en", "e3c-ner_temporal@it")
    assert completed.returncode == 0, completed.stderr
    assert [(call.task, call.arguments) for call in fake_repository.recorded_calls()] == [
        # Its own task is not one that a model is tested on, and the tasks of the kind of its own in other languages are
        ("e3c-ner_clinical@en", [MODEL, "English_clinical", "--seed", "0", "--test", "e3c-ner_temporal@it"]),
        ("e3c-ner_clinical", [MODEL, "French_clinical", "--seed", "0", "--test", "e3c-ner_clinical@en", "e3c-ner_temporal@it"]),
        ("mantragsc-ner_medline@de", [MODEL, "de_medline", "--seed", "0", "--test", "e3c-ner_clinical@en", "e3c-ner_temporal@it"]),
    ]
    assert cli.tested_by(["e3c-ner_clinical", "e3c-ner_clinical@en", "cas-cls"], ["e3c-ner_clinical@it", "e3c-ner_clinical"]) == {
        "e3c-ner_clinical": ["e3c-ner_clinical@it"], "e3c-ner_clinical@en": ["e3c-ner_clinical@it", "e3c-ner_clinical"], "cas-cls": []}

    # The names of the command: a language that the corpus of a task does not have is not one
    usage = train("--help").stdout.replace("\n", "").replace(" ", "")
    assert all(name in usage for name in cli.in_other_languages()) and len([name for name in cli.in_other_languages() if name.split("-")[0] in ("e3c", "mantragsc")]) == 17
    # The tasks of the corpora of the other languages are names of the command too, and so are these tasks in the other languages of their corpus
    assert all(name in usage for name in cli.of_other_corpora()) and "pharmaconer-ner" in cli.of_other_corpora() and "multicardioner-ner_drug@it" in cli.in_other_languages()
    for name in ("e3c-ner_clinical@de", "cas-pos@en", "e3c-ner_clinical@fr", "pharmaconer-ner@es", "pharmaconer-ner@fr", "multicardioner-ner_disease@it"):
        refused = fake_repository.run("--tasks", name, "--models", MODEL)
        assert refused.returncode == 2 and f"invalid choice: '{name}'" in refused.stderr
    refused = fake_repository.run("--tasks", "e3c-ner_clinical", "--models", MODEL, "--test", "e3c-ner_clinical@de")
    assert refused.returncode == 1 and refused.stderr.strip().splitlines()[-1] == "--test: e3c-ner_clinical@de: not a task of the benchmark. " + cli.its_tasks(["e3c-ner_clinical@de"])
    assert refused.stderr.strip().endswith("as e3c-ner_clinical@en: e3c-ner_clinical is in fr, eu, en, it, es")

    # `all`: the 34 tasks of the benchmark, which are in French
    fake_repository.calls.unlink()
    fake_repository.create_scripts({name: 0 for name in TASKS})
    completed = fake_repository.run("--tasks", "all", "--models", MODEL)
    assert completed.returncode == 0, completed.stderr
    assert [call.task for call in fake_repository.recorded_calls()] == sorted(TASKS) and len(TASKS) == 34
    # With other names: the tasks of the benchmark, then the other ones, each once
    fake_repository.calls.unlink()
    completed = fake_repository.run("--tasks", "e3c-ner_temporal@it", "all", "cas-pos", "e3c-ner_clinical@en", "--models", MODEL)
    assert completed.returncode == 0, completed.stderr
    assert [call.task for call in fake_repository.recorded_calls()] == sorted(TASKS) + ["e3c-ner_temporal@it", "e3c-ner_clinical@en"]


def test_task_of_a_corpus_of_another_language_is_started_from_the_recipe_of_its_language(fake_repository):
    """`--tasks pharmaconer-ner`: the script of the recipe of the Spanish corpus, in `recipes/es/`, as the script of a task of the benchmark is started from `recipes/fr/`."""
    fake_repository.create_scripts({"pharmaconer-ner": 0, "multicardioner-ner_drug": 0, "multicardioner-ner_drug@en": 0, "cas-pos": 0})
    # The corpus has a recipe in Italian, whose script is there: its YAML file is not, in this repository
    fake_repository.create_scripts({"multicardioner-ner_drug@it": 0}, in_their_language=["multicardioner-ner_drug@it"])
    completed = fake_repository.run("--tasks", "pharmaconer-ner", "multicardioner-ner_drug", "multicardioner-ner_drug@it", "multicardioner-ner_drug@en", "cas-pos", "--models", MODEL)
    assert completed.returncode == 0, completed.stderr

    recipes = fake_repository.directory / "recipes"
    spanish = ["--config", str(recipes / "es" / "multicardioner" / "yaml" / "ner_drug.yaml"), "--model_name", MODEL]
    assert [(task, script, arguments) for task, _, script, _, arguments in fake_repository.started()] == [
        ("pharmaconer-ner", str(recipes / "es" / "pharmaconer" / "scripts" / "ner.py"),
         ["--config", str(recipes / "es" / "pharmaconer" / "yaml" / "ner.yaml"), "--model_name", MODEL, "--seed", "0"]),
        # The table of the tasks gives its subset to a task whose corpus has other languages
        ("multicardioner-ner_drug", str(recipes / "es" / "multicardioner" / "scripts" / "ner.py"), [*spanish, "--subset", "drug", "--seed", "0"]),
        # In another language of its corpus: the files that the recipe of this language has, and the ones of the recipe of the corpus for what it does not have
        ("multicardioner-ner_drug@it", str(recipes / "it" / "multicardioner" / "scripts" / "ner.py"), [*spanish, "--subset", "drug_it", "--seed", "0"]),
        ("multicardioner-ner_drug@en", str(recipes / "es" / "multicardioner" / "scripts" / "ner.py"), [*spanish, "--subset", "drug_en", "--seed", "0"]),
        ("cas-pos", str(recipes / "fr" / "cas" / "scripts" / "pos.py"), ["--config", str(recipes / "fr" / "cas" / "yaml" / "pos.yaml"), "--model_name", MODEL, "--seed", "0"]),
    ]
    assert sorted(path.name for path in recipes.iterdir()) == ["es", "fr", "it"]

    # A model of a task is tested on the test set of a task of its kind, whatever the languages of the two
    fake_repository.calls.unlink()
    completed = fake_repository.run("--tasks", "cas-pos", "pharmaconer-ner", "--models", MODEL, "--test", "pharmaconer-ner", "multicardioner-ner_drug@it")
    assert completed.returncode == 0, completed.stderr
    assert [(call.task, call.arguments[-3:]) for call in fake_repository.recorded_calls()] == [
        ("cas-pos", ["--test", "pharmaconer-ner", "multicardioner-ner_drug@it"]), ("pharmaconer-ner", ["0", "--test", "multicardioner-ner_drug@it"])]


def test_run_that_only_asks_a_decoder_is_known_from_its_arguments(monkeypatch):
    """What the files give to a run counts: the method that `config.yaml` gives to the runs of a decoder is not on the command line."""
    from drbenchmark.train import cli

    read, of_the_run = [], {}

    def read_arguments(argv):
        read.append(argv)
        return dict(of_the_run)

    monkeypatch.setattr(cli.recipe_arguments, "read_arguments", read_arguments)
    typed = argparse.Namespace(seed=3, method=None, shots=None, architecture=None)
    for architecture, method, asks in (("decoder", "zero_shot", True), ("decoder", "few_shot", False), ("decoder", "lora", False), ("encoder", "full_finetuning", False)):
        of_the_run.update(architecture=architecture, method=method)
        assert cli.only_asks("cas-cls", "some/model", typed, ["--epochs", "2"]) is asks, method
    # The arguments are the ones of the run, as its script reads them: its YAML file, its model, its seed and the options of the command
    assert read[0][:4] == ["--config", cli.config_of("cas-cls"), "--model_name", "some/model"] and read[0][-4:] == ["--seed", "3", "--epochs", "2"]

    # A run whose arguments cannot be read says so itself: the command line alone names its method here
    def refused(argv):
        raise script_arguments.Refused("refused")

    monkeypatch.setattr(cli.recipe_arguments, "read_arguments", refused)
    monkeypatch.setattr(cli, "shown_model", lambda model: model)
    for values, asks in (({"architecture": "decoder"}, True), ({"architecture": "decoder", "shots": 0}, True), ({"architecture": "decoder", "shots": 1}, False),
                         ({"architecture": "decoder", "shots": 4}, False), ({"architecture": "decoder", "method": "dora"}, False), ({"architecture": "decoder", "method": "zero_shot", "shots": 3}, True),
                         ({}, False), ({"method": "full_finetuning"}, False), ({"architecture": "decoder", "method": "nothing"}, False)):
        assert cli.only_asks("cas-cls", "some/model", argparse.Namespace(**{"seed": 0, "method": None, "shots": None, "architecture": None, **values}), []) is asks, values
    monkeypatch.setattr(cli.recipe_arguments, "read_arguments", lambda argv: open("/nowhere/the-file-of-a-task.yaml"))
    assert cli.only_asks("cas-cls", "some/model", argparse.Namespace(seed=0, method=None, shots=None, architecture="decoder"), []) is True


def test_earlier_name_of_an_option_is_given_to_the_runs_under_its_name_of_today(fake_repository):
    """`--fewshot 0.25`, as `--train_ratio` was named: each run is given `--train_ratio 0.25`, and the command says the name of today once."""
    fake_repository.create_scripts({"cas-pos": 0})
    asked = ("--tasks", "cas-pos", "--models", MODEL, "--nb-run", "3")
    completed = fake_repository.run(*asked, "--fewshot", "0.25")
    assert completed.returncode == 0, completed.stderr
    calls = fake_repository.recorded_calls()
    assert [call.arguments[-4:] for call in calls] == [["--seed", str(seed), "--train_ratio", "0.25"] for seed in range(3)]
    assert not any("--fewshot" in call.arguments for call in calls)
    assert completed.stderr.count("`--fewshot` is now named `--train_ratio`: it is still read under its earlier name.\n") == 1
    # The same runs as with the name of today, which says nothing
    fake_repository.calls.write_text("")
    completed = fake_repository.run(*asked, "--train_ratio", "0.25")
    assert completed.returncode == 0 and "is now named" not in completed.stderr
    assert [call.arguments for call in fake_repository.recorded_calls()] == [call.arguments for call in calls]

    # Under both names, nothing says which value is meant: no run is started
    fake_repository.calls.write_text("")
    refused = fake_repository.run(*asked, "--fewshot", "0.25", "--train_ratio", "0.5")
    assert refused.returncode == 2
    assert "`--fewshot` is the earlier name of `--train_ratio`: both are given, keep `--train_ratio`." in refused.stderr
    assert fake_repository.recorded_calls() == []


@pytest.mark.parametrize("options, message", [
    (["--epochz", "1"], "unrecognized arguments: --epochz 1"),
    (["--epochs", "many"], "argument --epochs: invalid int value: 'many'"),
    (["--offline", "maybe"], "argument --offline: expected true or false, got 'maybe'"),
    # the command gives the subset of each task itself, and each recipe has its own directories
    (["--subset", "emea"], "unrecognized arguments: --subset emea"),
    (["--run_dir", "somewhere"], "unrecognized arguments: --run_dir somewhere"),
    (["--seed", "-1"], "the seeds of the runs have to be between 0 and 2**32-1"),
    (["--seed", str(2**32 - 1), "--nb-run", "2"], "the seeds of the runs have to be between 0 and 2**32-1"),
], ids=lambda value: " ".join(value) if isinstance(value, list) else None)
def test_wrong_option_is_refused_before_any_run(options, message, fake_repository):
    """An option that the recipes would refuse is not given to each run, to fail each time."""
    fake_repository.create_scripts({"cas-pos": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL, *options)
    assert completed.returncode == 2
    assert message in completed.stderr
    assert not fake_repository.calls.exists()


def test_command_has_the_options_of_the_recipes():
    """Every option of the recipes is one of the command, but the ones it sets itself and the directories."""
    not_options = cli.NOT_OPTIONS_OF_THE_COMMAND
    options_of_the_recipes = script_arguments.add_arguments(argparse.ArgumentParser())
    assert set(not_options) < set(options_of_the_recipes)

    usage = train("--help")
    assert usage.returncode == 0
    listed = re.findall(r"^  --(\w+)", usage.stdout.split("options of the recipes:")[1], re.M)
    assert listed == [name for name in options_of_the_recipes if name not in not_options]
    assert {"epochs", "offline", "train_ratio"} <= set(listed)
    # The earlier name of an option is read, and not shown as an option: the help of the option says it
    assert "fewshot" not in listed and "It was named --fewshot, which is still read." in " ".join(usage.stdout.split())


def test_command_loads_neither_torch_nor_transformers():
    """The command reads the options of the recipes in `drbenchmark.train.arguments`, which has to stay quick to load."""
    completed = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "drbenchmark.train.cli", "--help"], cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    # import time:       105 |        105 |   drbenchmark.train.arguments
    imported = {name.split(".")[0] for name in re.findall(r"^import time:\s+\d+ \|\s+\d+ \|\s+(\S+)$", completed.stderr, re.M)}
    assert {"drbenchmark", "argparse"} <= imported
    assert not imported & {"torch", "transformers", "datasets"}
    # Nor any other library: the command starts with a Python that has none, and says the one that it needs (see `drbenchmark.dependencies`)
    assert not imported & set(dependencies.LIBRARIES)


def test_failed_runs_are_reported(fake_repository):
    """A failed run does not stop the next ones, but the command lists it and exits with an error."""
    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 3, "clister-regr": 0})
    completed = fake_repository.run(
        "--tasks", "cas-pos", "cas-cls", "clister-regr", "--models", MODEL, "--nb-run", "2",
    )

    assert [call.task for call in fake_repository.recorded_calls()] == [
        "cas-pos", "cas-pos", "cas-cls", "cas-cls", "clister-regr", "clister-regr",
    ]
    assert completed.returncode == 1
    assert "2 run(s) failed" in completed.stderr
    for iteration in (0, 1):
        assert f"cas-cls | {MODEL} | run {iteration} | exit code 3" in completed.stderr
    assert "cas-pos |" not in completed.stderr


def test_runs_are_counted(fake_repository):
    """At its end, the command says how many runs were computed, were already computed and failed."""
    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 0, "deft2020-cls": 0, "clister-regr": 3}, already_computed=["cas-cls"])

    # The runs that follow the ones that were already computed are not taken for such runs
    completed = fake_repository.run(
        "--tasks", "cas-pos", "cas-cls", "deft2020-cls", "clister-regr", "--models", MODEL, "--nb-run", "2",
    )
    assert completed.returncode == 1
    assert "INFO::8 run(s): 4 computed, 2 already computed, 2 failed" in completed.stderr

    # A run that ends well without saying what it did was computed
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL)
    assert completed.returncode == 0
    assert "INFO::1 run(s): 1 computed, 0 already computed, 0 failed" in completed.stderr
    completed = fake_repository.run("--tasks", "cas-cls", "--models", MODEL, "--job", "0")
    assert "INFO::1 run(s): 0 computed, 1 already computed, 0 failed" in completed.stderr


def test_run_says_what_it_did_to_the_command(monkeypatch, tmp_path):
    """A recipe writes what its run did where the command asks for it, and nowhere when nothing asks."""
    monkeypatch.delenv(run_module.STATUS_FILE, raising=False)
    monkeypatch.chdir(tmp_path)
    run_module.report_status(run_module.COMPUTED, "runs/some_run.json")
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setenv(run_module.STATUS_FILE, str(tmp_path / "status.json"))
    run_module.report_status(run_module.ALREADY_COMPUTED, "runs/some_run.json")
    assert read_json(tmp_path / "status.json") == {"status": "already computed", "results": str(tmp_path / "runs" / "some_run.json")}


def test_models_file_is_only_needed_without_models(fake_repository):
    """the command does not warn about a missing `models.yaml` when the models are given, and shows its messages in both cases."""
    fake_repository.create_scripts({"cas-pos": 0})
    assert not (fake_repository.directory / "models.yaml").exists()

    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL)
    assert completed.returncode == 0
    assert "models.yaml" not in completed.stderr
    assert f"INFO::Run 1 of 1: cas-pos, {MODEL}, seed 0\n" in completed.stderr

    completed = fake_repository.run("--tasks", "cas-pos")
    assert completed.returncode == 0
    assert "WARNING::`models.yaml` not found. Please provide models in --models" in completed.stderr
    assert "INFO::0 run(s): 0 computed, 0 already computed, 0 failed" in completed.stderr
    assert len(fake_repository.recorded_calls()) == 1


def test_runs_from_any_directory(fake_repository, elsewhere):
    """Each script is started by its path, with the path of its YAML file, in the directory the command is run from."""
    tasks = ["cas-pos", "e3c-ner_clinical"]
    fake_repository.create_scripts(dict.fromkeys(tasks, 0))

    for cwd in (fake_repository.directory, elsewhere, fake_repository.scripts_dir("cas-pos")):
        fake_repository.calls.write_text("")
        completed = fake_repository.run("--tasks", *tasks, "--models", MODEL, cwd=cwd)
        assert completed.returncode == 0, completed.stderr
        # `recorded_calls` checks the paths of the script and of its YAML file
        assert fake_repository.recorded_calls() == [
            Call("cas-pos", [MODEL, "--seed", "0"], os.path.realpath(cwd)),
            Call("e3c-ner_clinical", [MODEL, "French_clinical", "--seed", "0"], os.path.realpath(cwd)),
        ], cwd


def test_models_file_of_the_repository_is_read(fake_repository, elsewhere):
    """Without `--models`, the models are the ones of the `models.yaml` which is at the root of the repository of the command.

    Neither its empty lines nor its comments are models.
    """
    fake_repository.create_scripts({"cas-pos": 0})
    (fake_repository.directory / "models.yaml").write_text(MODELS_FILE)
    (elsewhere / "models.yaml").write_text("another/model\n")

    for cwd in (None, elsewhere):
        fake_repository.calls.write_text("")
        completed = fake_repository.run("--tasks", "cas-pos", cwd=cwd)
        assert completed.returncode == 0, completed.stderr
        assert fake_repository.models() == MODELS_OF_THE_FILE, cwd


def test_runs_that_were_done_are_the_lines_of_a_table(tmp_path):
    """What each run did, and what it got on its test set, from the file of its results: the scores that are kept of its task."""
    def results(name, written):
        path = tmp_path / f"{name}.json"
        path.write_text(written)
        return str(path)

    questions = {"hamming_score": 0.3227491961414791, "exact_match": 0.13987138263665594, "other": 1.0}
    runs = [("frenchmedmcqa-mcqa", MODEL, 0), ("frenchmedmcqa-mcqa", MODEL, 1), ("cas-pos", "other/model", 0), ("cas-cls", MODEL, 0), ("cas-cls", MODEL, 1)]
    done = [
        (0, True, results("first", json.dumps({"metrics": questions}))),
        (0, False, results("second", json.dumps({"metrics": {"hamming_score": 0.5, "exact_match": 0.25}}))),
        # A run that failed, one that did not say where its results are, and one whose results cannot be read
        (3, False, results("failed", json.dumps({"metrics": {"overall_f1": 0.5, "overall_accuracy": 0.5}}))),
        (0, False, None),
        (0, True, results("empty", "")),
    ]
    assert cli.recap(runs, done, argparse.Namespace(seed=4)) == [
        "task                model             seed  run                   test set",
        "frenchmedmcqa-mcqa  some org/a model  4     already computed      hamming score 0.3227, exact match 0.1399",
        "frenchmedmcqa-mcqa  some org/a model  5     computed              hamming score 0.5000, exact match 0.2500",
        "cas-pos             other/model       4     failed (exit code 3)  -",
        "cas-cls             some org/a model  4     computed              -",
        "cas-cls             some org/a model  5     already computed      -",
    ]
    # The main score that the command is given comes first, for the tasks that have it: the other ones leave it
    with_a_main_score = cli.recap(runs[:3], done[:3], argparse.Namespace(seed=4, main_metric="exact_match"))
    assert with_a_main_score[1:] == [
        "frenchmedmcqa-mcqa  some org/a model  4     already computed      exact match 0.1399, hamming score 0.3227",
        "frenchmedmcqa-mcqa  some org/a model  5     computed              exact match 0.2500, hamming score 0.5000",
        "cas-pos             other/model       4     failed (exit code 3)  -",
    ]
    tagging = results("tagging", json.dumps({"metrics": {"overall_f1": 0.5, "overall_accuracy": 0.75, "overall_precision": 0.25, "overall_recall": 0.125}}))
    assert cli.scores_of("cas-pos", tagging) == cli.scores_of("cas-pos", tagging, None) == "overall f1 0.5000, overall accuracy 0.7500"
    assert cli.scores_of("cas-pos", tagging, "overall_recall") == "overall recall 0.1250, overall f1 0.5000, overall accuracy 0.7500"
    assert cli.recap([("cas-pos", MODEL, 0)], [(0, False, tagging)], argparse.Namespace(seed=0, main_metric="exact_match"))[1].endswith("overall f1 0.5000, overall accuracy 0.7500")
    assert cli.recap([("cas-pos", MODEL, 0)], [(0, False, tagging)], argparse.Namespace(seed=0, main_metric="overall_precision"))[1].endswith(
        "overall precision 0.2500, overall f1 0.5000, overall accuracy 0.7500")
    # Scores that are not the ones of the kind of the task: the numbers that the results have
    assert cli.scores_of("cas-pos", results("other", json.dumps({"metrics": {"accuracy": 0.5, "labels": ["a"]}}))) == "accuracy 0.5000"
    assert cli.scores_of("cas-pos", results("none", json.dumps({"metrics": {}}))) == "-" and cli.scores_of("cas-pos", str(tmp_path / "nothing.json")) == "-"


def test_command_ends_with_a_table_of_its_runs(fake_repository):
    """With several runs, the scores of the first ones are far above: one line for each run, before the last message."""
    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 3})
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", MODEL)
    assert completed.returncode == 1
    # The scripts of the test write no results: the table says what each run did
    assert completed.stdout.splitlines()[-4:] == [
        "",
        "task     model             seed  run                   test set",
        "cas-pos  some org/a model  0     computed              -",
        "cas-cls  some org/a model  0     failed (exit code 3)  -",
    ]
    assert "INFO::2 run(s): 1 computed, 0 already computed, 1 failed" in completed.stderr
    # One run has its scores just above: no table
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL)
    assert completed.returncode == 0 and "test set" not in completed.stdout and completed.stdout == "Training cas-pos with the seed 0\n"
    # Nor has the job of a job array, which does one run
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", MODEL, "--job", "0")
    assert completed.returncode == 0 and "test set" not in completed.stdout


def test_run_is_named_with_the_model_that_its_short_name_stands_for(fake_repository):
    """A message names a run by the model of `models.yaml`, as its results do: the script is still given what is typed."""
    fake_repository.create_scripts({"cas-pos": 0})
    (fake_repository.directory / "models.yaml").write_text(MODELS_FILE)
    completed = fake_repository.run("--tasks", "cas-pos", "--models", "second", "another/model", "--seed", "4")
    assert completed.returncode == 0, completed.stderr
    assert fake_repository.models() == ["second", "another/model"]
    assert "INFO::Run 1 of 2: cas-pos, second/model, seed 4\n" in completed.stderr and "INFO::Run 2 of 2: cas-pos, another/model, seed 4\n" in completed.stderr
    # The messages are the ones of the runs, and nothing else announces them
    assert "Evaluating" not in completed.stderr and "====" not in completed.stderr
    # A file of the models that cannot be read does not stop the messages: the run says it
    (fake_repository.directory / "models.yaml").write_text("not a file of models\n")
    completed = fake_repository.run("--tasks", "cas-pos", "--models", "second")
    assert "INFO::Run 1 of 1: cas-pos, second, seed 0\n" in completed.stderr


def test_decoder_is_only_given_the_tasks_that_have_a_prompt(fake_repository):
    """The models of `models.yaml` are evaluated on the tasks of their architecture: a task without prompts is not a run of a decoder, and the command says so."""
    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 0, "essai-cls": 0})
    (fake_repository.directory / "models.yaml").write_text("encoders:\n  Reader: reader/model\ndecoders:\n  Writer: writer/model\n  Other: other/writer\n")
    for recipe in ("cas", "essai"):
        (fake_repository.directory / "recipes" / "fr" / recipe / "prompts").mkdir()
        (fake_repository.directory / "recipes" / "fr" / recipe / "prompts" / "cls.yaml").write_text("default:\n  user: \"{{ tokens | join(' ') }}\"\n")

    def runs():
        calls = [(call.task, call.arguments[0]) for call in fake_repository.recorded_calls()]
        fake_repository.calls.unlink(missing_ok=True)
        return calls

    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls")
    assert completed.returncode == 0, completed.stderr
    assert runs() == [("cas-pos", "reader/model"), ("cas-cls", "reader/model"), ("cas-cls", "writer/model"), ("cas-cls", "other/writer")]
    assert ("WARNING::2 pair(s) of a task and a model are not runs: a decoder has no prompt for cas-pos (writer/model, other/writer). "
            "The prompts of a task are in a file of its recipe that has the name of its YAML file: recipes/fr/cas/prompts/pos.yaml.\n") in completed.stderr
    # The runs are numbered among the ones that are done
    assert "INFO::Run 4 of 4: cas-cls, other/writer, seed 0\n" in completed.stderr and "INFO::4 run(s): 4 computed, 0 already computed, 0 failed" in completed.stderr

    # Nothing is said when every pair is a run: for encoders, and for a decoder on the tasks that have prompts
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", "Reader")
    assert runs() == [("cas-pos", "Reader"), ("cas-cls", "Reader")] and "are not runs" not in completed.stderr
    completed = fake_repository.run("--tasks", "cas-cls", "essai-cls", "--models", "writer", "--nb-run", "2")
    assert runs() == [("cas-cls", "writer")] * 2 + [("essai-cls", "writer")] * 2 and "are not runs" not in completed.stderr

    # A model that the file does not have is a decoder when it is said: `--architecture` is given to its runs
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", "another/writer", "--architecture", "decoder")
    assert [(call.task, call.arguments) for call in fake_repository.recorded_calls()] == [("cas-cls", ["another/writer", "--seed", "0", "--architecture", "decoder"])]
    assert runs() == [("cas-cls", "another/writer")]
    assert "WARNING::1 pair(s) of a task and a model are not runs: a decoder has no prompt for cas-pos (another/writer)." in completed.stderr
    # Without it, it is an encoder: every task is a run
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", "another/writer")
    assert runs() == [("cas-pos", "another/writer"), ("cas-cls", "another/writer")] and "are not runs" not in completed.stderr

    # A file of prompts that is given to every run: each task has a prompt, and its script says whether a decoder answers it
    prompts = fake_repository.directory / "mine.yaml"
    prompts.write_text("mine:\n  user: \"{{ tokens | join(' ') }}\"\n")
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", "Writer", "--prompt", "mine.yaml")
    # The file is given whole to the runs, which may be started from another directory
    assert [call.arguments for call in fake_repository.recorded_calls()] == [["Writer", "--seed", "0", "--prompt", str(prompts)]] * 2
    assert runs() == [("cas-pos", "Writer"), ("cas-cls", "Writer")] and "are not runs" not in completed.stderr
    # The name of a prompt gives none to a task that has no file of prompts
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", "Writer", "--prompt", "default")
    assert runs() == [("cas-cls", "Writer")] and "a decoder has no prompt for cas-pos (writer/model)" in completed.stderr

    # No run is left: the command says it, and does nothing
    completed = fake_repository.run("--tasks", "cas-pos", "--models", "Writer")
    assert completed.returncode == 0 and not fake_repository.calls.exists()
    assert "INFO::0 run(s): 0 computed, 0 already computed, 0 failed" in completed.stderr


def test_job_array_has_no_job_for_a_decoder_without_a_prompt(fake_repository):
    """The jobs of a job array are the runs: a task without prompts gives none for a decoder."""
    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 0})
    (fake_repository.directory / "models.yaml").write_text("encoders:\n  Reader: reader/model\ndecoders:\n  Writer: writer/model\n")
    (fake_repository.directory / "recipes" / "fr" / "cas" / "prompts").mkdir()
    (fake_repository.directory / "recipes" / "fr" / "cas" / "prompts" / "cls.yaml").write_text("default:\n  user: \"{{ tokens | join(' ') }}\"\n")
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--job", "2")
    assert completed.returncode == 0, completed.stderr
    assert [(call.task, call.arguments[0]) for call in fake_repository.recorded_calls()] == [("cas-cls", "writer/model")]
    assert "INFO::Run 3 of 3: cas-cls, writer/model, seed 0\n" in completed.stderr


@pytest.mark.parametrize("from_the_repository", [True, False])
def test_models_are_given_as_they_are_typed(from_the_repository, fake_repository, elsewhere):
    """A relative path is relative to the current directory: the scripts are started there, and look for the model there."""
    cwd = fake_repository.directory if from_the_repository else elsewhere
    fake_repository.create_scripts({"cas-pos": 0})
    (cwd / "my_model").mkdir()

    typed = ["my_model", "./my_model/", "a_hub/model", str(cwd / "my_model")]
    completed = fake_repository.run("--tasks", "cas-pos", "--models", *typed, cwd=cwd)
    assert completed.returncode == 0, completed.stderr
    assert fake_repository.models() == typed
    assert {call.directory for call in fake_repository.recorded_calls()} == {os.path.realpath(cwd)}


# ---------------------------------------------------------------------------------------------
# What the runs are computed on
# ---------------------------------------------------------------------------------------------

def test_each_run_takes_one_gpu_by_itself(fake_repository):
    """By default the command says nothing of the devices: a run uses one GPU, which it chooses when it starts."""
    fake_repository.create_scripts({"cas-pos": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL, "--nb-run", "2", CUDA_VISIBLE_DEVICES="4,5")
    assert completed.returncode == 0, completed.stderr
    assert [call.arguments for call in fake_repository.recorded_calls()] == [[MODEL, "--seed", "0"], [MODEL, "--seed", "1"]]
    # The runs are done one after the other, with the GPUs that the command sees
    first, second = fake_repository.timed()
    assert first["ended"] <= second["started"] and (first["gpu"], second["gpu"]) == ("4,5", "4,5")
    assert not (fake_repository.directory / "logs").exists()


@pytest.mark.parametrize("options, given", [
    (["--devices", "cpu"], ["--devices", "cpu"]),
    (["--devices", "CPU"], ["--devices", "cpu"]),
    (["--devices", "1"], []),
    (["--devices", "2", "--strategy", "ddp"], ["--devices", "2", "--strategy", "ddp"]),
])
def test_runs_are_told_what_they_are_computed_on(options, given, fake_repository):
    """The CPU, or several GPUs for each run: the runs are done one after the other, and each of them is told."""
    fake_repository.create_scripts({"cas-pos": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL, "--nb-run", "2", "--epochs", "3", *options, FAKE_RUN_SECONDS="0.2")
    assert completed.returncode == 0, completed.stderr
    assert [call.arguments for call in fake_repository.recorded_calls()] == [[MODEL, "--seed", str(seed), "--epochs", "3", *given] for seed in (0, 1)]
    first, second = fake_repository.timed()
    assert first["ended"] <= second["started"]
    assert "INFO::2 run(s): 2 computed, 0 already computed, 0 failed" in completed.stderr


def test_runs_are_done_at_the_same_time_on_several_gpus(fake_repository, elsewhere):
    """`--devices 2`: two runs at a time, each on a GPU of its own, which it has until it ends."""
    tasks = ["cas-pos", "cas-cls", "e3c-ner_clinical"]
    fake_repository.create_scripts(dict.fromkeys(tasks, 0), already_computed=["cas-cls"])
    completed = fake_repository.run(
        "--tasks", *tasks, "--models", MODEL, "--nb-run", "2", "--devices", "2", cwd=elsewhere, CUDA_VISIBLE_DEVICES="3, 5,7", FAKE_RUN_SECONDS="0.6")
    assert completed.returncode == 0, completed.stderr

    # Every run is done, with its seed, and is not told anything of the devices: it uses the GPU that it sees
    assert sorted((call.task, call.arguments) for call in fake_repository.recorded_calls()) == sorted(
        (task, [MODEL, *(["French_clinical"] if task == "e3c-ner_clinical" else []), "--seed", str(seed)]) for task in tasks for seed in (0, 1))
    runs = fake_repository.timed()
    assert len(runs) == 6 and {run["gpu"] for run in runs} == {"3", "5"}
    # Two runs at a time, never more, and never two on the same GPU
    together = [(a, b) for index, a in enumerate(runs) for b in runs[index + 1:] if a["started"] < b["ended"] and b["started"] < a["ended"]]
    assert together and all(a["gpu"] != b["gpu"] for a, b in together)
    assert max(sum(other["started"] <= run["started"] < other["ended"] for other in runs) for run in runs) == 2

    # What each run prints is in a file of its own, in the repository, which the command names
    logs = fake_repository.directory / "logs"
    name = "some_org_a_model"
    assert sorted(path.name for path in logs.iterdir()) == sorted(f"{task}_{name}_seed{seed}.log" for task in tasks for seed in (0, 1))
    assert (logs / f"cas-pos_{name}_seed1.log").read_text() == "Training cas-pos with the seed 1\n"
    messages = completed.stderr
    assert re.search(rf"INFO::Run 2 of 6: cas-pos, {MODEL}, seed 1, on the GPU [35]: {logs}/cas-pos_{name}_seed1.log\n", messages)
    assert f"INFO::Run 2 of 6: cas-pos, {MODEL}, seed 1: computed\n" in messages and f"INFO::Run 3 of 6: cas-cls, {MODEL}, seed 0: already computed\n" in messages
    assert "Training cas-pos" not in completed.stdout + messages
    assert "INFO::6 run(s): 4 computed, 2 already computed, 0 failed" in messages
    assert list(elsewhere.iterdir()) == []


def test_failure_of_a_run_on_a_gpu_is_reported(fake_repository):
    fake_repository.create_scripts({"cas-pos": 0, "cas-cls": 3})
    completed = fake_repository.run("--tasks", "cas-pos", "cas-cls", "--models", MODEL, "--nb-run", "2", "--devices", "2", CUDA_VISIBLE_DEVICES="0,1")
    assert completed.returncode == 1
    logs = fake_repository.directory / "logs"
    assert f"ERROR::Evaluation of {MODEL} on cas-cls (run 1) failed with exit code 3: see {logs}/cas-cls_some_org_a_model_seed1.log" in completed.stderr
    assert "INFO::4 run(s): 2 computed, 0 already computed, 2 failed" in completed.stderr
    # The runs that failed are listed at the end, in the order of the runs
    assert [line.split("ERROR::")[1] for line in completed.stderr.splitlines()[-3:]] == [
        "2 run(s) failed:", "  cas-cls | some org/a model | run 0 | exit code 3", "  cas-cls | some org/a model | run 1 | exit code 3"]


def test_gpus_that_the_machine_does_not_have_are_refused(fake_repository):
    """Before any run: the GPUs are the ones that are visible."""
    fake_repository.create_scripts({"cas-pos": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL, "--devices", "3", CUDA_VISIBLE_DEVICES="0,1")
    assert completed.returncode == 1
    assert completed.stderr.splitlines()[-1] == "--devices 3: 2 GPU(s) are visible on this machine (CUDA_VISIBLE_DEVICES=0,1)"
    assert not fake_repository.calls.exists()
    # No GPU at all, when the machine is told to hide them
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL, "--devices", "2", CUDA_VISIBLE_DEVICES="")
    assert completed.stderr.splitlines()[-1] == "--devices 2: 0 GPU(s) are visible on this machine (CUDA_VISIBLE_DEVICES=)"


@pytest.mark.parametrize("options, message", [
    (["--devices", "0"], "argument --devices: expected cpu or a number of GPUs, got '0'"),
    (["--devices", "gpu"], "argument --devices: expected cpu or a number of GPUs, got 'gpu'"),
    (["--strategy", "ddp"], "--strategy ddp shares each run between several GPUs: give their number, --devices 2 for instance"),
    (["--devices", "cpu", "--strategy", "ddp"], "--strategy ddp shares each run between several GPUs"),
    (["--devices", "2", "--strategy", "dp"], "argument --strategy: invalid choice: 'dp'"),
])
def test_devices_that_cannot_be_asked_for_are_refused(options, message, fake_repository):
    fake_repository.create_scripts({"cas-pos": 0})
    completed = fake_repository.run("--tasks", "cas-pos", "--models", MODEL, *options)
    assert completed.returncode == 2 and message in completed.stderr
    assert not fake_repository.calls.exists()


@pytest.fixture
def small_repository(tmp_path, synthetic_data):
    """What the command needs to run the tasks of CAS for real, on the synthetic data.

    The copy of the command runs the copy of the recipe, which reads its corpus and writes its
    results and its models in the directories of the copy, as in the repository.
    """
    repository = tmp_path / "repository"
    recipe = repository / "recipes" / "fr" / "cas"
    recipe.mkdir(parents=True)
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    for name in ("scripts", "yaml"):
        shutil.copytree(RECIPES / "cas" / name, recipe / name, ignore=shutil.ignore_patterns("__pycache__"))
    # Where the corpora are saved: `corpora/<corpus>/<subset>/`
    os.symlink(synthetic_data, repository / "corpora")
    return repository


@pytest.mark.e2e
def test_run_already_computed_is_not_computed_again(small_repository, tiny_bert, elsewhere):
    """Started again, the command only computes the runs that are missing: here, the third one."""
    def run(*arguments):
        completed = python_m(
            "drbenchmark.train.cli", "--tasks", "cas-pos", "--models", tiny_bert, *arguments, repository=small_repository, cwd=elsewhere,
        )
        assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
        results = {}
        for path in (small_repository / "runs" / "cas-pos").glob("*.json"):
            results[read_json(path)["hyperparameters"]["seed"]] = path
        return completed, results

    options = ("--epochs", "1", "--offline", "true", "--max_train_samples", "8")
    completed, first = run("--nb-run", "2", *options)
    assert sorted(first) == [0, 1]
    assert "already computed" not in completed.stdout
    assert "INFO::2 run(s): 2 computed, 0 already computed, 0 failed" in completed.stderr
    for path in first.values():
        results = read_json(path)
        hyperparameters = results["hyperparameters"]
        # The options of the command were given to the recipe
        assert (hyperparameters["epochs"], hyperparameters["offline"], hyperparameters["max_train_samples"]) == (1, True, 8)
        # The directories of a run are the ones of the repository, which the results name from its root: they do not say where it is
        assert {name: hyperparameters[name] for name in ("config", "run_dir", "output_dir", "data_dir")} == {
            "config": "recipes/fr/cas/yaml/pos.yaml", "run_dir": "runs/cas-pos", "output_dir": "models/fine_tuned/cas-pos", "data_dir": "corpora"}
        # The model that the run kept has the name of the run: the results name it from their directory
        assert results["model_name"] == f"../../models/fine_tuned/cas-pos/{path.stem}"
        assert (small_repository / "models" / "fine_tuned" / "cas-pos" / path.stem / "config.json").is_file()
    # Nothing else is written: neither in the recipe nor in the directory the command is run from
    assert sorted(path.name for path in (small_repository / "recipes" / "fr" / "cas").iterdir()) == ["scripts", "yaml"]
    assert sorted(path.name for path in (small_repository / "models" / "fine_tuned" / "cas-pos").iterdir()) == sorted(path.stem for path in first.values())
    assert list(elsewhere.iterdir()) == []
    written = {seed: path.stat().st_mtime_ns for seed, path in first.items()}

    completed, second = run("--nb-run", "3", *options)
    assert sorted(second) == [0, 1, 2]
    assert completed.stdout.count("This configuration was already computed") == 2
    # The command ends with what each of its runs did and got on its test set, from the results of the run
    table = [re.split(r"  +", line) for line in completed.stdout.splitlines()[-4:]]
    assert table[0] == ["task", "model", "seed", "run", "test set"]
    for row, seed in zip(table[1:], (0, 1, 2)):
        metrics = read_json(second[seed])["metrics"]
        assert row == ["cas-pos", str(tiny_bert), str(seed), "computed" if seed == 2 else "already computed",
                       f"overall f1 {metrics['overall_f1']:.4f}, overall accuracy {metrics['overall_accuracy']:.4f}"]
    assert "INFO::3 run(s): 1 computed, 2 already computed, 0 failed" in completed.stderr
    # The two first runs were left as they were
    assert {seed: second[seed] for seed in (0, 1)} == first
    assert {seed: second[seed].stat().st_mtime_ns for seed in (0, 1)} == written

    # With another value of an option, these are other runs
    completed, _ = run("--nb-run", "1", *options[:-1], "6")
    assert len(list((small_repository / "runs" / "cas-pos").glob("*.json"))) == 4
    assert "already computed" not in completed.stdout
