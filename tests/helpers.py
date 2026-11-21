"""Helpers shared by the tests: paths of the repository and description of the tasks."""

import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
RECIPES = REPO / "recipes"
PACKAGE = REPO / "drbenchmark"

# The package is the one of the repository that has these tests, wherever they are run from
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from drbenchmark import paths  # noqa: E402
from drbenchmark.task import registry  # noqa: E402


def relative_path(path, start):
    """`path` as it is typed from the directory `start`.

    Symbolic links are resolved first: `..` is not the parent of a link, but of its target.
    """
    return os.path.relpath(os.path.realpath(path), os.path.realpath(start))


def load_module(name, path):
    """Import a Python file of the repository without running its `__main__` block."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {task name: what is started in `recipes/<recipe>/scripts/`}: a script, its YAML file and maybe a subset, e.g.
# {"e3c-ner_clinical": Script(name="ner.py", config="ner.yaml", subset="French_clinical")}
TASKS = registry.TASKS

# The recipe that a new task is made from: it is not one of the benchmark
TEMPLATE = RECIPES / "template"

# The recipes of the benchmark: the directories of `recipes/` with scripts, but the template
RECIPE_NAMES = sorted(path.name for path in RECIPES.iterdir() if (path / "scripts").is_dir() and path != TEMPLATE)

# A `models.yaml` with what is not a model: empty lines and comments, some after spaces. Its
# last line does not end with a new line. Whatever reads the file has to find the same models.
MODELS_FILE = "# The models to evaluate\nFirst: first/model\n\n   # Not: not/this-one\n   \n#Nor: nor/this-one\nSecond:   second/model  "
MODELS_OF_THE_FILE = ["first/model", "second/model"]


class Task:
    """Everything the table of the tasks says about a task, and the launcher of its recipe that does the same."""

    def __init__(self, name):
        self.name = name
        self.recipe, detail = name.split("-")
        # pos, cls, ner, regr or mcqa
        self.kind = detail.split("_")[0]
        # Python script that is started for the task, and the subset that is given to a script that reads several
        self.script, config, self.cli_subset = TASKS[name]
        # Path of the YAML file that is given to the script, relative to `scripts/`
        self.config_arg = f"../yaml/{config}"
        self.scripts_dir = RECIPES / self.recipe / "scripts"

    def __repr__(self):
        return f"Task({self.name})"

    @property
    def launcher(self):
        """The launcher of the task: the one of its recipe that starts its script with its YAML file."""
        launchers = [
            path.name for path in sorted(self.scripts_dir.glob("run*.sh"))
            if re.search(rf'^python "\$scripts_dir/{re.escape(self.script)}" --config="\$scripts_dir/{re.escape(self.config_arg)}" ', path.read_text(), re.M)
        ]
        assert len(launchers) == 1, f"{len(launchers)} launchers for {self.name}"
        return launchers[0]

    @property
    def launcher_path(self):
        return self.scripts_dir / self.launcher

    @property
    def config_path(self):
        return (self.scripts_dir / self.config_arg).resolve()

    @property
    def config(self):
        return yaml.safe_load(self.config_path.read_text())

    @property
    def subset(self):
        """Subset of the dataset: given on the command line, or else by the YAML file."""
        return self.cli_subset or self.config["subset"]

    def script_args(self, model, cwd=None):
        """Arguments the launcher gives to the Python script.

        The path of the YAML file is given from `cwd`, the directory the launcher is run
        from: `scripts/` by default.
        """
        config = self.config_arg if cwd is None else relative_path(self.config_path, cwd)
        args = [f"--config={config}", f"--model={model}"]
        if self.cli_subset:
            args.append(f"--subset={self.cli_subset}")
        return args

    def command(self, model):
        """What is started for the task: the program and its arguments, without the seed and the options."""
        return registry.command(self.name, str(model))

    def launcher_command(self, model, cwd=None):
        """The command of the launcher of the task for a shell, typed from `cwd`: `scripts/` by default."""
        launcher = "./" + self.launcher if cwd is None else shlex.quote(os.path.join(relative_path(self.scripts_dir, cwd), self.launcher))
        return " ".join([launcher, shlex.quote(str(model))] + ([shlex.quote(self.cli_subset)] if self.cli_subset else []))


ALL_TASKS = [Task(name) for name in TASKS]


def run_command(command, cwd, timeout=900):
    """Run the command of a recipe from the directory `cwd`: a program and its arguments, or a text for a shell."""
    environ = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    # The launchers call `python`: make it the interpreter running the tests
    environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + environ["PATH"]
    shell = isinstance(command, str)
    if not shell:
        command = [str(argument) for argument in command]
    return subprocess.run(command, shell=shell, cwd=cwd, env=environ, capture_output=True, text=True, timeout=timeout)


def copy_package(repository):
    """Make `repository` a directory where the commands of the package work as in the real one.

    The package finds `recipes/`, `corpora/`, `runs/`, `models/`, `reports/` and `models.yaml` from
    its own location: its copy uses the ones of `repository`.
    """
    shutil.copytree(PACKAGE, repository / "drbenchmark", ignore=shutil.ignore_patterns("__pycache__"))
    (repository / "reports").mkdir()


def environ_of(repository, **variables):
    """The environment of a command of the package of `repository`: Python finds this package, whatever the current directory."""
    environ = dict(os.environ, TOKENIZERS_PARALLELISM="false", **variables)
    environ["PYTHONPATH"] = os.pathsep.join([str(repository)] + ([environ["PYTHONPATH"]] if environ.get("PYTHONPATH") else []))
    return environ


def python_m(module, *arguments, repository=REPO, cwd=None, timeout=900, **variables):
    """Run a command of the package of `repository`, `python -m <module>`, from the directory `cwd`: the repository by default."""
    return subprocess.run(
        [sys.executable, "-m", module, *(str(argument) for argument in arguments)],
        cwd=repository if cwd is None else cwd, env=environ_of(repository, **variables), capture_output=True, text=True, timeout=timeout,
    )


def run_tool(tool, repository, *arguments, cwd):
    """Run a tool of the package of `repository`, by its name for the command, from the directory `cwd`."""
    return python_m("drbenchmark.tools.cli", tool, *arguments, repository=repository, cwd=cwd, timeout=300)


STORES = (("CORPORA_DIR", "corpora"), ("RUNS_DIR", "runs"), ("MODELS_DIR", "models"),
          ("PRETRAINED_DIR", "models/pretrained"), ("FINE_TUNED_DIR", "models/fine_tuned"))


def use_stores(monkeypatch, root):
    """Make the package that is imported here read and write the corpora, the runs and the models in `root`.

    The recipes and `config.yaml` stay the ones of the repository: a test neither reads what
    the repository has of runs and models, nor writes there.
    """
    for name, relative in STORES:
        monkeypatch.setattr(paths, name, os.path.join(str(root), *relative.split("/")))
    return root


def use_repository(monkeypatch, repository):
    """Make the package that is imported here read and write in `repository`, for the time of a test."""
    repository = str(repository)
    monkeypatch.setattr(paths, "REPO_DIR", repository)
    for name, relative in (*STORES, ("RECIPES_DIR", "recipes"), ("REPORTS_DIR", "reports"), ("MODELS_FILE", "models.yaml"), ("CONFIG_FILE", "config.yaml")):
        monkeypatch.setattr(paths, name, os.path.join(repository, *relative.split("/")))


def run_without_slurm(script, cwd, directory, task_id=0, last_task_id=None, run_python=False):
    """Run a script for SLURM with bash, from the directory `cwd`, as the job `task_id` of its array.

    The programs the script calls (`srun`, `conda`, `module` and `python`) are replaced by
    one that only records its command line. They are created in `directory`, as the home
    directory of the script. Returns the process and the commands that were recorded.

    With `run_python`, `srun` runs its command after it recorded it, and `python` is the
    interpreter of the tests: what the script asks Python for is really done.
    `last_task_id` is the number of the last job of the array, which SLURM gives to each job.
    """
    programs = directory / "bin"
    home = directory / "home"
    programs.mkdir(parents=True, exist_ok=True)
    home.mkdir(exist_ok=True)
    for name in (".profile", ".bashrc"):
        (home / name).touch()
    recorded = directory / "commands.txt"
    recorded.write_text("")
    for name in ("srun", "conda", "module", "python"):
        program = programs / name
        commands = [f"echo \"{name} $*\" >> '{recorded}'"]
        if run_python and name == "srun":
            commands.append('exec "$@"')
        if run_python and name == "python":
            commands.append(f"exec {shlex.quote(sys.executable)} \"$@\"")
        program.write_text("#!/bin/sh\n" + "\n".join(commands) + "\n")
        program.chmod(0o755)

    # Nothing of the environment of the tests is given to the script
    environ = {"PATH": f"{programs}{os.pathsep}/usr/bin{os.pathsep}/bin", "HOME": str(home), "SLURM_ARRAY_TASK_ID": str(task_id)}
    if last_task_id is not None:
        environ["SLURM_ARRAY_TASK_MAX"] = str(last_task_id)
    completed = subprocess.run(["bash", str(script)], cwd=cwd, env=environ, capture_output=True, text=True, timeout=60)
    return completed, recorded.read_text().splitlines()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Runs:
    """Results of runs in a directory that is laid out as the repository: `runs/<task>/` and `models/fine_tuned/<task>/`."""

    def __init__(self, repository):
        self.repository = repository
        self.directory = repository / "runs"

    def write(self, task="cas-pos", seed=0, validation=0.5, metric="f1", model="Some-Org/Some-Model", kept=True, fewshot=1.0,
              metrics=None, recent=True, offline=False):
        """Write the results of a run, and the model that it kept.

        `kept`: True when the model is there, False when it was removed since, None when
        the run did not keep it. A run which is not `recent` was computed by the first scripts,
        and moved since: its results do not say which score of the validation set chose its
        checkpoint, and name its model as it was read, by its copy in lower case when it is `offline`.
        """
        name = f"DrBenchmark-{task}-{model.replace('/', '_')}-{seed}-{fewshot}"
        (self.directory / task).mkdir(parents=True, exist_ok=True)
        if kept:
            self.model_dir_of(task, name).mkdir(parents=True)
            (self.model_dir_of(task, name) / "config.json").write_text("{}")
        if recent:
            read = f"models/pretrained/{model}" if offline else model
        else:
            read = f"../../../models/{model.lower().replace('/', '_')}" if offline else model
        results = {
            # A run writes the path from the directory of its results
            "model_name": None if kept is None else f"../../models/fine_tuned/{task}/{name}",
            "metrics": metrics or {"overall_f1": 0.75, "overall_accuracy": 0.875},
            "hyperparameters": {
                "task": task, "seed": seed, "fewshot": fewshot, "max_position_embeddings": 512,
                "model": model, "model_name": read, "hub_model_name": model if recent else None,
            },
            "trainer_state": {"best_metric": validation, "log_history": [{f"eval_{metric}": validation, "epoch": 1.0}]},
        }
        if recent:
            results["validation"] = {"metric": metric, "score": validation}
        path = self.directory / task / f"{name}.json"
        path.write_text(json.dumps(results))
        return path

    def model_dir_of(self, task, name):
        return self.repository / "models" / "fine_tuned" / task / name

    def model_dir(self, path):
        """Directory of the model that the run of some results kept."""
        return self.model_dir_of(path.parent.name, path.stem)


def close(first, second):
    """Whether two predictions, or two sets of scores, are the same: the numbers of a model depend on how it is run."""
    if isinstance(first, dict):
        return set(first) == set(second) and all(close(first[key], second[key]) for key in first)
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(close(a, b) for a, b in zip(first, second))
    if isinstance(first, float) or isinstance(second, float):
        return (math.isnan(first) and math.isnan(second)) or math.isclose(first, second, rel_tol=1e-3, abs_tol=1e-3)
    return first == second


def named(task, predictions, labels):
    """The predictions that a run wrote, in the form of the ones of `drbenchmark.predict`: the classes by their names."""
    if task.kind != "cls":
        return predictions
    if isinstance(predictions[0], list):
        return [[label for label, value in zip(labels, vector) if value] for vector in predictions]
    return [labels[index] for index in predictions]
