"""Consistency between the table of the tasks, the recipes, the scripts for SLURM and the documentation.

These tests do not train anything: they check that the files that describe the tasks
agree with each other.
"""

import os
import re

import pytest
import yaml

from helpers import ALL_TASKS, PACKAGE, RECIPE_NAMES, RECIPES, REPO, TASKS, load_module

from drbenchmark import protocol


def task_ids(task):
    return task.name


def test_every_recipe_has_a_task():
    assert sorted({task.recipe for task in ALL_TASKS}) == RECIPE_NAMES


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_launcher(task):
    assert task.launcher_path.is_file()
    assert os.access(task.launcher_path, os.X_OK), f"{task.launcher_path} is not executable"
    assert (task.scripts_dir / task.script).is_file()
    assert task.config_path.is_file()


@pytest.mark.parametrize("recipe", RECIPE_NAMES)
def test_no_unused_file(recipe):
    """Every launcher, training script and YAML file of a recipe belongs to a task of the benchmark."""
    tasks = [task for task in ALL_TASKS if task.recipe == recipe]
    scripts_dir = RECIPES / recipe / "scripts"

    assert sorted(path.name for path in scripts_dir.glob("run*.sh")) == sorted({task.launcher for task in tasks})
    training_scripts = sorted(path.name for path in scripts_dir.glob("*.py"))
    assert training_scripts == sorted({task.script for task in tasks})
    assert sorted((RECIPES / recipe / "yaml").glob("*.yaml")) == sorted({task.config_path for task in tasks})


def test_code_of_the_recipes_has_no_symbolic_link():
    """A symbolic link may be lost on Windows, or when the repository is extracted from a zip archive.

    The scripts of the recipes used to import the code they share through a link `scripts/common`.
    """
    directories = [PACKAGE] + [RECIPES / recipe / name for recipe in RECIPE_NAMES for name in ("scripts", "yaml")]
    assert [path for directory in directories for path in directory.rglob("*") if path.is_symlink()] == []
    assert not any((RECIPES / recipe / "scripts" / "common").exists() for recipe in RECIPE_NAMES)


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_training_script_finds_the_shared_code_by_itself(task):
    """A training script adds the root of the repository to the search path, from its own location, before it imports the package."""
    lines = (task.scripts_dir / task.script).read_text().splitlines()
    path = lines.index("sys.path.insert(0, str(Path(__file__).resolve().parents[3]))")
    assert (task.scripts_dir / task.script).resolve().parents[3] == REPO.resolve()
    imports = [number for number, line in enumerate(lines) if line.startswith(("from drbenchmark", "import drbenchmark"))]
    assert imports and path < min(imports)


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_training_script_uses_the_shared_code(task):
    """A training script only states what is specific to its task: the rest is in the package."""
    script = (task.scripts_dir / task.script).read_text()
    assert re.search(r"^from drbenchmark\.task import ", script, re.M)
    for duplicated in ("TrainingArguments(", "Trainer(", "load_dataset(", "parse_args("):
        assert duplicated not in script, f"{duplicated} should be called by the package"


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_yaml_file(task):
    config = task.config
    required = {"epochs", "model_name", "batch_size", "weight_decay", "learning_rate", "subset", "fewshot", "task", "dataset"}
    assert required <= set(config), required - set(config)
    # The directories of a run are the ones of the repository: `runs/<task>/`, `models/fine_tuned/<task>/` and `corpora/`
    assert not {"output_dir", "run_dir", "data_dir"} & set(config)

    assert config["task"].split("-")[0] == task.recipe
    # `arguments.parse_args` appends the subset to the name: e3c-ner -> e3c-ner_clinical
    assert task.name.startswith(config["task"])
    assert config["dataset"].startswith("DrBenchmark/")
    assert config["dataset"].split("/")[1].lower() == task.recipe
    assert config["fewshot"] == 1.0


def test_recipes_only_have_their_scripts_and_their_yaml_files():
    """Neither data, nor results, nor models: they are in the directories of the repository."""
    for recipe in RECIPE_NAMES + ["template"]:
        assert sorted(path.name for path in (RECIPES / recipe).iterdir() if not path.name.startswith(".")) == ["README.md", "scripts", "yaml"], recipe
        assert not [path for path in (RECIPES / recipe / "scripts").iterdir() if path.is_dir() and path.name != "__pycache__"], recipe


@pytest.mark.parametrize("directory", ["corpora", "runs", "models", "reports", "logs"])
def test_what_the_commands_write_is_not_in_the_repository_of_git(directory):
    """The directories of the corpora, of the runs, of the models and of the reports are kept empty: git ignores what is written in them."""
    assert (REPO / directory / ".gitignore").read_text().splitlines()[0] == "*"


def names_of_tasks(text):
    """The names of tasks of the benchmark that are written in a text."""
    return re.findall("|".join(sorted(TASKS, key=len, reverse=True)), text)


@pytest.mark.parametrize("script", ["run_all_slurm.sh", "run_all_jean_zay.sh"])
def test_slurm_script_asks_the_command_for_every_task(script):
    """The tasks are only listed in the table of the tasks: the scripts for SLURM ask the command for a run of all of them."""
    source = (REPO / script).read_text()
    assert 'srun python -m drbenchmark.train.cli --tasks all --nb-run "$NBR_RUNS" --job "$SLURM_ARRAY_TASK_ID"' in source.splitlines()
    # Neither a task nor a launcher is written in the script
    assert names_of_tasks(source) == []
    assert not re.search(r"run_\w+\.sh", source)


@pytest.mark.parametrize("script", ["run_all_slurm.sh", "run_all_jean_zay.sh"])
def test_slurm_script_does_the_runs_of_the_benchmark(script):
    """One job per run of each task for each model: when the job array is too small, runs are silently skipped."""
    source = (REPO / script).read_text()
    runs = int(re.search(r"^NBR_RUNS=(\d+)$", source, re.M).group(1))
    assert runs == protocol.NB_RUNS

    # The models of `models.yaml`: a short name and a model on each line, but the comments
    models = yaml.safe_load((REPO / "models.yaml").read_text())
    assert len(models) == 8 and all(isinstance(short, str) and isinstance(model, str) for short, model in models.items())
    first, last = re.search(r"^#SBATCH --array=(\d+)-(\d+)%\d+", source, re.M).groups()
    assert (int(first), int(last)) == (0, len(ALL_TASKS) * len(models) * runs - 1)


def test_task_of_run_one_jean_zay_is_one_of_the_benchmark():
    """`run_one_jean_zay.sh` does one task, which has a name that the command accepts."""
    script = (REPO / "run_one_jean_zay.sh").read_text()
    (task,) = re.findall(r"^TASK='([^']+)'$", script, re.M)
    assert task in TASKS
    # The other tasks are not listed: their names are the ones of `python -m drbenchmark.train.cli --help`
    assert names_of_tasks(script) == [task]


def test_recipes_readme_lists_every_task():
    """The table of `recipes/README.md` gives the name of each task of the benchmark and the command of its launcher."""
    rows = re.findall(r"\| `([a-z0-9]+-[a-z_]+)`\s*\| `(\./run[^`]*)`\s*\|$", (RECIPES / "README.md").read_text(), re.M)
    assert dict(rows) == {
        task.name: " ".join([f"./{task.launcher}", "<model>"] + ([task.cli_subset] if task.cli_subset else [])) for task in ALL_TASKS
    }


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_recipe_readme_documents_the_task(task):
    readme = (RECIPES / task.recipe / "README.md").read_text()
    assert task.name in readme
    assert f"`{task.launcher}`" in readme
    assert f"`yaml/{task.config_path.name}`" in readme
    if task.subset:
        assert f"`{task.subset}`" in readme


def text_files():
    """The files of the repository that are written by hand: code, scripts, configuration and documentation."""
    patterns = [
        "*.md", "*.py", "*.sh", "*.txt", "*.toml", "*.yml", "*.yaml", "*.ini", ".flake8", ".gitignore", ".github/workflows/*.yml",
        "drbenchmark/**/*.py", "drbenchmark/**/*.md", "recipes/*.md", "recipes/*/*.md",
        "recipes/*/scripts/*.py", "recipes/*/scripts/*.sh", "recipes/*/yaml/*.yaml", "tests/*.py",
    ]
    return sorted({path for pattern in patterns for path in REPO.glob(pattern) if path.is_file()})


def test_text_files_have_unix_line_endings():
    """With a Windows line ending, a script for bash fails, and every line of a file differs when it is compared."""
    files = text_files()
    # The README file of each recipe, among other ones
    assert len(files) > 100
    assert [str(path.relative_to(REPO)) for path in files if b"\r" in path.read_bytes()] == []


@pytest.mark.parametrize("script", ["run_all_slurm.sh", "run_all_jean_zay.sh", "run_one_jean_zay.sh"])
def test_script_for_slurm_is_executable(script):
    assert os.access(REPO / script, os.X_OK), f"{script} is not executable"


def test_conda_environment_installs_the_requirements():
    """`environment.yml` does not list the dependencies a second time: pip installs the ones of `requirements.txt`."""
    dependencies = yaml.safe_load((REPO / "environment.yml").read_text())["dependencies"]
    from_conda = [dependency for dependency in dependencies if isinstance(dependency, str)]
    assert [re.split(r"[<>=!~ ]", dependency)[0] for dependency in from_conda] == ["python", "pip"]
    assert [dependency for dependency in dependencies if not isinstance(dependency, str)] == [{"pip": ["-r requirements.txt"]}]


def test_lowest_versions_of_the_requirements():
    """`tests/minimum_versions.py` gives the lowest versions of `requirements.txt` to a job of the continuous integration."""
    module = load_module("minimum_versions", REPO / "tests" / "minimum_versions.py")
    requirements = "# a comment\n\nfirst>=1.2,<2  # why\nsecond<3\nthird >= 0.4.1 , < 1\nfourth\n"
    assert module.minimum_versions(requirements) == {"first": "1.2", "third": "0.4.1"}
    # The version just above 1.4 is not known
    with pytest.raises(ValueError, match="other>1.4"):
        module.minimum_versions("other>1.4,<2\n")

    lowest = module.minimum_versions((REPO / "requirements.txt").read_text())
    assert {"transformers", "datasets", "scikit-learn"} <= set(lowest)

    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "tests.yml").read_text())["jobs"]["tests"]
    assert {"python-version": "3.12", "dependencies": "minimum"} in workflow["strategy"]["matrix"]["include"]
    (install,) = [step["run"] for step in workflow["steps"] if step.get("name") == "Install the dependencies"]
    assert "minimum) python tests/minimum_versions.py > minimum.txt" in install
