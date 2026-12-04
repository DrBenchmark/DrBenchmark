"""Tests of the launchers (`recipes/fr/<recipe>/run*.sh`): they can be run from any directory.

`python` is replaced by a program that records how it is called: nothing is trained.
"""

import os
import subprocess
import sys

import pytest

from helpers import ALL_TASKS, RECIPES, REPO, WITH_A_RECIPE, relative_path, use_stores

from drbenchmark.train import arguments as script_arguments, run as run_module

MODEL = "some org/a model"  # with a space, to check that it is given as one argument
EXTRA_ARGUMENTS = ["--seed", "3", "--epochs", "2"]


def task_ids(task):
    return task.name


@pytest.fixture
def launch(tmp_path):
    """Run the launcher of a task from a directory.

    `launch(task, cwd, launcher)` returns the directory `python` is started in and its
    arguments. `launcher` is the launcher as it is typed from `cwd`, in one or several words.
    """
    programs = tmp_path / "bin"
    programs.mkdir()
    recorded = tmp_path / "recorded.txt"
    python = programs / "python"
    python.write_text(
        "#!/bin/sh\n"
        f"{{ pwd; for argument in \"$@\"; do printf '%s\\n' \"$argument\"; done; }} > '{recorded}'\n"
    )
    python.chmod(0o755)
    environ = dict(os.environ, PATH=f"{programs}{os.pathsep}{os.environ['PATH']}")

    def launch(task, cwd, launcher):
        # The subset follows the model, for a launcher that takes one
        arguments = [MODEL] + ([task.launcher_subset] if task.launcher_subset else []) + EXTRA_ARGUMENTS
        completed = subprocess.run(
            [*launcher, *arguments], cwd=cwd, env=environ, capture_output=True, text=True, timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        directory, *command_line = recorded.read_text().splitlines()
        return directory, command_line

    return launch


def ways_to_launch(task, elsewhere):
    """{description: (directory the launcher is run from, launcher as it is typed there)}"""
    other_recipe = RECIPES / ("essai" if task.recipe != "essai" else "cas")
    return {
        "from the directory of the recipe, where the launchers are": (task.recipe_dir, [f"./{task.launcher}"]),
        "from the directory of the recipe, with bash": (task.recipe_dir, ["bash", task.launcher]),
        "from the root of the repository": (REPO, [relative_path(task.launcher_path, REPO)]),
        "from the root of the repository, with bash": (REPO, ["bash", relative_path(task.launcher_path, REPO)]),
        "from a directory out of the repository": (elsewhere, [str(task.launcher_path)]),
        # Its `scripts/` and `yaml/` directories have files with the same names as the ones of the task
        "from another recipe": (other_recipe, [relative_path(task.launcher_path, other_recipe)]),
        # Where the launchers were, next to the scripts: a directory of the recipe, which has no `scripts/` and no `yaml/`
        "from the scripts of the recipe": (task.scripts_dir, [f"../{task.launcher}"]),
    }


# The launchers of the benchmark, and the ones of the recipes of the other languages
@pytest.mark.parametrize("task", WITH_A_RECIPE, ids=task_ids)
def test_launcher_finds_its_files_from_any_directory(task, launch, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert task.launcher_path.parent == task.recipe_dir != task.scripts_dir

    for description, (cwd, launcher) in ways_to_launch(task, elsewhere).items():
        directory, (script, config, model, *others) = launch(task, cwd, launcher)

        # The launcher does not change the current directory: the paths typed by the user stay valid
        assert os.path.samefile(directory, cwd), description
        assert os.path.samefile(os.path.join(cwd, script), task.scripts_dir / task.script), description
        assert config.startswith("--config="), description
        assert os.path.samefile(os.path.join(cwd, config[len("--config="):]), task.config_path), description
        assert model == f"--model={MODEL}", description
        subset = [f"--subset={task.launcher_subset}"] if task.launcher_subset else []
        assert others == subset + EXTRA_ARGUMENTS, description


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_run_has_the_same_name_from_any_directory(task, launch, tmp_path, monkeypatch):
    """The command line of the launcher gives the same arguments, hence the same name to the run."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # The runs of the repository are not looked at
    use_stores(monkeypatch, tmp_path / "stores")

    def parse(cwd, launcher):
        directory, command_line = launch(task, cwd, launcher)
        monkeypatch.chdir(directory)
        monkeypatch.setattr(sys, "argv", command_line)
        return script_arguments.parse_args()

    def but_the_yaml_file(args):
        """The launcher gives its YAML file from its own location: the path is the only argument that depends on how it is typed."""
        return {name: value for name, value in vars(args).items() if name != "config"}

    (_, (cwd, launcher)), *others = ways_to_launch(task, elsewhere).items()
    reference = parse(cwd, launcher)
    assert os.path.samefile(os.path.join(cwd, reference.config), task.config_path)
    assert (reference.seed, reference.epochs) == (3, 2)

    for description, (cwd, launcher) in others:
        args = parse(cwd, launcher)
        assert os.path.samefile(os.path.join(cwd, args.config), task.config_path), description
        assert but_the_yaml_file(args) == but_the_yaml_file(reference), description
        assert run_module.create_run_name(args) == run_module.create_run_name(reference), description
        assert run_module.get_run_path(args) == run_module.get_run_path(reference), description
