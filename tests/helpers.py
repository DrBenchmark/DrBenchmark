"""Helpers shared by the tests: paths of the repository and description of the tasks."""

import hashlib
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
# The recipes are in the directory of the language of their corpus: the ones of the benchmark, which is in French, in `recipes/fr/`
ALL_RECIPES = REPO / "recipes"
RECIPES = ALL_RECIPES / "fr"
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


# {task name: what is started in `recipes/fr/<recipe>/scripts/`}: a script, its YAML file and maybe a subset, e.g.
# {"e3c-ner_clinical": Script(name="ner.py", config="ner.yaml", subset="French_clinical")}
TASKS = registry.TASKS

# The recipe that a new task is made from: it is not one of the benchmark, and is next to its recipes, where its copy is a recipe
TEMPLATE = RECIPES / "template"

# The recipes of the benchmark: the directories of `recipes/fr/` with scripts, but the template
RECIPE_NAMES = sorted(path.name for path in RECIPES.iterdir() if (path / "scripts").is_dir() and path != TEMPLATE)
# The recipes of each language, the ones of the benchmark among them: {language: [recipe]}, for the directories of `recipes/` that have the code of a language
RECIPES_OF = {directory.name: sorted(path.name for path in directory.iterdir() if (path / "scripts").is_dir() and path != TEMPLATE)
              for directory in sorted(ALL_RECIPES.iterdir()) if directory.is_dir() and directory.name.isalpha() and directory.name.islower()}

# A `models.yaml` with what is not a model: empty lines and comments, some after spaces. Its
# last line does not end with a new line. Whatever reads the file has to find the same models.
MODELS_FILE = "# The models to evaluate\nFirst: first/model\n\n   # Not: not/this-one\n   \n#Nor: nor/this-one\nSecond:   second/model  "
MODELS_OF_THE_FILE = ["first/model", "second/model"]


class Task:
    """Everything the table of the tasks says about a task, and the launcher of its recipe that does the same.

    A task of the table, of the benchmark or of a corpus of another language, or the same one in
    another language of its corpus, `e3c-ner_clinical@en`: it has the script and the YAML file of
    the task of the table, unless its corpus has a recipe in the directory of its language, and
    another subset.
    """

    def __init__(self, name):
        self.name = name
        self.recipe, detail = registry.of_the_benchmark(name).split("-")
        # pos, cls, ner, regr or mcqa
        self.kind = detail.split("_")[0]
        # The language of its texts, and the one of its corpus
        self.language, self.language_of_the_corpus = registry.language_of(name), registry.language_of(registry.of_the_benchmark(name))
        # Python script that is started for the task, and the subset that is given to a script that reads several
        self.script, config, self.cli_subset = registry.started_for(name)
        # What the launcher of the task starts, from the directory of the recipe, where the launchers are: the script, and the YAML file that it is given
        self.script_arg, self.config_arg = f"scripts/{self.script}", f"yaml/{config}"
        # Its recipe, in the real repository: the one of its corpus, in the directory of the language of the corpus, or the one that the
        # corpus has in the directory of the language of the task, which has the YAML file of the task
        in_its_language = ALL_RECIPES / self.language / self.recipe
        self.recipe_dir = in_its_language if (in_its_language / "yaml" / config).is_file() else ALL_RECIPES / self.language_of_the_corpus / self.recipe
        self.scripts_dir = self.recipe_dir / "scripts"
        # The subset that the launcher of the task is given: the one of the table, for a launcher that takes a subset, as the one of a YAML file
        # that several tasks share. A launcher that takes none is the one of a task whose YAML file has its subset
        of_the_yaml = (yaml.safe_load((self.recipe_dir / "yaml" / config).read_text()) or {}).get("subset") if (self.recipe_dir / "yaml" / config).is_file() else None
        self.launcher_subset = None if self.cli_subset is not None and of_the_yaml == self.cli_subset and not self.shares_its_yaml_file() else self.cli_subset

    def __repr__(self):
        return f"Task({self.name})"

    def shares_its_yaml_file(self):
        """Whether the YAML file of the task is the one of another task of the table, which reads another subset with it: `ner.yaml` for the two tasks of E3C."""
        return any(other != registry.of_the_benchmark(self.name) and other.split("-")[0] == self.recipe and script.config == self.config_arg.rsplit("/", 1)[1]
                   for tasks in registry.by_language().values() for other, script in tasks.items())

    @property
    def launcher(self):
        """The launcher of the task: the one of its recipe that starts its script with its YAML file. It is in the directory of the recipe."""
        launchers = [
            path.name for path in sorted(self.recipe_dir.glob("run*.sh"))
            if re.search(rf'^python "\$recipe_dir/{re.escape(self.script_arg)}" --config="\$recipe_dir/{re.escape(self.config_arg)}" ', path.read_text(), re.M)
        ]
        assert len(launchers) == 1, f"{len(launchers)} launchers for {self.name}"
        return launchers[0]

    @property
    def launcher_path(self):
        return self.recipe_dir / self.launcher

    @property
    def config_path(self):
        return (self.recipe_dir / self.config_arg).resolve()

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
        from: the one of the recipe by default.
        """
        config = self.config_arg if cwd is None else relative_path(self.config_path, cwd)
        args = [f"--config={config}", f"--model={model}"]
        if self.launcher_subset:
            args.append(f"--subset={self.launcher_subset}")
        return args

    def command(self, model):
        """What is started for the task: the program and its arguments, without the seed and the options."""
        return registry.command(self.name, str(model))

    def launcher_command(self, model, cwd=None):
        """The command of the launcher of the task for a shell, typed from `cwd`: the directory of the recipe by default."""
        launcher = "./" + self.launcher if cwd is None else shlex.quote(os.path.join(relative_path(self.recipe_dir, cwd), self.launcher))
        return " ".join([launcher, shlex.quote(str(model))] + ([shlex.quote(self.launcher_subset)] if self.launcher_subset else []))


ALL_TASKS = [Task(name) for name in TASKS]
# The tasks of the corpora of the other languages, which the table has by language after the ones of the benchmark: `pharmaconer-ner`
OF_OTHER_CORPORA = [Task(name) for name in registry.of_other_corpora()]
# The tasks of the table in the other languages of their corpus, for the corpora that have several: `e3c-ner_clinical@en`
IN_OTHER_LANGUAGES = [Task(name) for name in registry.in_other_languages()]
# The ones of them whose corpus has a recipe in the directory of their language: they are started from it
IN_THEIR_LANGUAGE = [task for task in IN_OTHER_LANGUAGES if task.recipe_dir == ALL_RECIPES / task.language / task.recipe]
# Every task that a recipe is written for: the ones of the table, and the ones of the recipes that a corpus has in its other languages
WITH_A_RECIPE = ALL_TASKS + OF_OTHER_CORPORA + IN_THEIR_LANGUAGE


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


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def files_of(directory, but=()):
    """The files of a directory, by their paths in it with `/`: {path: content}."""
    directory = Path(directory)
    files = {path.relative_to(directory).as_posix(): path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}
    return {name: content for name, content in files.items() if name not in but}


def write_manifest_of_a_copy(directory, name, revision="0123456789abcdef0123456789abcdef01234567", saved="2026-01-31", not_copied=()):
    """Write the manifest of the copy of a model as `drbenchmark.model.cli download` writes it, for the files that the directory has."""
    files = {file: {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()} for file, content in files_of(directory, but=("model.json",)).items()}
    manifest = {"format": 1, "name": name, "revision": revision, "saved": saved, "files": files, "not_copied": list(not_copied)}
    (Path(directory) / "model.json").write_text(json.dumps(manifest, indent=4) + "\n", encoding="utf-8")
    return manifest


class Runs:
    """Results of runs in a directory that is laid out as the repository: `runs/<task>/` and `models/fine_tuned/<task>/`."""

    def __init__(self, repository):
        self.repository = repository
        self.directory = repository / "runs"

    def write(self, task="cas-pos", seed=0, validation=0.5, metric="f1", model="Some-Org/Some-Model", kept=True, train_ratio=1.0,
              metrics=None, recent=True, offline=False, earlier_name=None, **hyperparameters):
        """Write the results of a run, and the model that it kept.

        `kept`: True when the model is there, False when it was removed since, None when
        the run did not keep it. A run which is not `recent` was computed by the first scripts,
        and moved since: its results do not say which score of the validation set chose its
        checkpoint, and name its model as it was read, by its copy in lower case when it is `offline`.
        `hyperparameters` are other arguments of the run, as the numbers of examples of a try.
        `earlier_name`: the run wrote the proportion of the training set as `fewshot`, the name that
        `train_ratio` had before. The runs that are not `recent` did, and the other ones when it is said.
        """
        name = f"DrBenchmark-{task}-{model.replace('/', '_')}-{seed}-{train_ratio}" + "".join(f"-{value}" for value in hyperparameters.values())
        (self.directory / task).mkdir(parents=True, exist_ok=True)
        if kept:
            self.model_dir_of(task, name).mkdir(parents=True)
            (self.model_dir_of(task, name) / "config.json").write_text("{}")
        if recent:
            read = f"models/pretrained/{model}" if offline else model
        else:
            read = f"../../../models/{model.lower().replace('/', '_')}" if offline else model
        ratio_name = "fewshot" if (not recent if earlier_name is None else earlier_name) else "train_ratio"
        results = {
            # A run writes the path from the directory of its results
            "model_name": None if kept is None else f"../../models/fine_tuned/{task}/{name}",
            "metrics": metrics or {"overall_f1": 0.75, "overall_accuracy": 0.875},
            "hyperparameters": {
                "task": task, "seed": seed, ratio_name: train_ratio, "max_position_embeddings": 512,
                "model": model, "model_name": read, "hub_model_name": model if recent else None,
                **hyperparameters,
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


def half_precision_of_the_library(directory):
    """Whether the library that is installed computes in half precision on the GPU of this machine: the earlier versions only do on a GPU of NVIDIA.

    It is asked of the library, with the arguments of a Trainer that writes in `directory`: a
    machine without a GPU does not compute so.
    """
    import torch
    from transformers import TrainingArguments

    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        return False
    try:
        return TrainingArguments(str(directory / "tried"), report_to="none", fp16=True).fp16
    except ValueError:
        return False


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
