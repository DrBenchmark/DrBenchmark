"""Consistency between the table of the tasks, the recipes, the scripts for SLURM and the documentation.

These tests do not train anything: they check that the files that describe the tasks
agree with each other.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from helpers import ALL_RECIPES, ALL_TASKS, IN_THEIR_LANGUAGE, OF_OTHER_CORPORA, PACKAGE, RECIPE_NAMES, RECIPES, RECIPES_OF, REPO, WITH_A_RECIPE, load_module, use_repository

from drbenchmark.task import registry as tasks_registry


def task_ids(task):
    return task.name


def arguments_of_a_run():
    """The module that reads the arguments of a run: it is imported where it is used, as it loads what reads the models."""
    from drbenchmark.train import arguments

    return arguments


# The recipes of every language, each with the directory of its language: `fr/cas`, `es/pharmaconer`
EVERY_RECIPE = [f"{language}/{recipe}" for language, recipes in RECIPES_OF.items() for recipe in recipes]


def test_every_recipe_has_a_task():
    assert sorted({task.recipe for task in ALL_TASKS}) == RECIPE_NAMES == RECIPES_OF["fr"]
    # The recipe of a corpus is in the directory of the language of the corpus, and the one that it has in another of its languages in the directory of this language
    of_the_tasks = {}
    for task in WITH_A_RECIPE:
        assert task.recipe_dir == ALL_RECIPES / task.language / task.recipe, task.name
        of_the_tasks.setdefault(task.language, set()).add(task.recipe)
    assert {language: sorted(recipes) for language, recipes in of_the_tasks.items()} == RECIPES_OF
    assert all(task.language == task.language_of_the_corpus != "fr" for task in OF_OTHER_CORPORA) and all(task.language != task.language_of_the_corpus for task in IN_THEIR_LANGUAGE)


@pytest.mark.parametrize("task", WITH_A_RECIPE, ids=task_ids)
def test_launcher(task):
    # A launcher is in the directory of its recipe, next to the directories of the scripts and of the YAML files
    assert task.launcher_path.is_file() and task.launcher_path.parent == task.recipe_dir
    assert os.access(task.launcher_path, os.X_OK), f"{task.launcher_path} is not executable"
    assert (task.scripts_dir / task.script).is_file()
    assert task.config_path.is_file()


@pytest.mark.parametrize("recipe", EVERY_RECIPE)
def test_no_unused_file(recipe):
    """Every launcher, training script and YAML file of a recipe belongs to a task: one of the table, or one in the language of the recipe."""
    language, name = recipe.split("/")
    tasks = [task for task in WITH_A_RECIPE if (task.language, task.recipe) == (language, name)]
    scripts_dir = ALL_RECIPES / recipe / "scripts"

    assert sorted(path.name for path in (ALL_RECIPES / recipe).glob("*.sh")) == sorted({task.launcher for task in tasks})
    training_scripts = sorted(path.name for path in scripts_dir.glob("*.py"))
    assert training_scripts == sorted({task.script for task in tasks})
    # The directory of the scripts has nothing but them: a launcher that is still there is one that the recipe has twice, or that nothing reads
    assert sorted(path.name for path in scripts_dir.iterdir() if is_something(path)) == training_scripts
    assert sorted((ALL_RECIPES / recipe / "yaml").glob("*.yaml")) == sorted({task.config_path for task in tasks})


def test_code_of_the_recipes_has_no_symbolic_link():
    """A symbolic link may be lost on Windows, or when the repository is extracted from a zip archive.

    The scripts of the recipes used to import the code they share through a link `scripts/common`.
    """
    directories = [PACKAGE] + [ALL_RECIPES / recipe / name for recipe in EVERY_RECIPE for name in ("scripts", "yaml")]
    assert [path for directory in directories for path in directory.rglob("*") if path.is_symlink()] == []
    assert not any((ALL_RECIPES / recipe / "scripts" / "common").exists() for recipe in EVERY_RECIPE)


@pytest.mark.parametrize("task", WITH_A_RECIPE, ids=task_ids)
def test_training_script_finds_the_shared_code_by_itself(task):
    """A training script adds the root of the repository to the search path, from its own location, before it imports the package."""
    lines = (task.scripts_dir / task.script).read_text().splitlines()
    path = lines.index("sys.path.insert(0, str(Path(__file__).resolve().parents[4]))")
    assert (task.scripts_dir / task.script).resolve().parents[4] == REPO.resolve()
    imports = [number for number, line in enumerate(lines) if line.startswith(("from drbenchmark", "import drbenchmark"))]
    assert imports and path < min(imports)


@pytest.mark.parametrize("task", WITH_A_RECIPE, ids=task_ids)
def test_training_script_uses_the_shared_code(task):
    """A training script only states what is specific to its task: the rest is in the package."""
    script = (task.scripts_dir / task.script).read_text()
    assert re.search(r"^from drbenchmark\.task import ", script, re.M)
    for duplicated in ("TrainingArguments(", "Trainer(", "load_dataset(", "parse_args("):
        assert duplicated not in script, f"{duplicated} should be called by the package"


@pytest.mark.parametrize("task", WITH_A_RECIPE, ids=task_ids)
def test_yaml_file(task):
    config = task.config
    required = {"epochs", "model_name", "batch_size", "weight_decay", "learning_rate", "subset", "train_ratio", "task", "dataset"}
    assert required <= set(config), required - set(config)
    # The directories of a run are the ones of the repository: `runs/<task>/`, `models/fine_tuned/<task>/` and `corpora/`
    assert not {"output_dir", "run_dir", "data_dir"} & set(config)

    assert config["task"].split("-")[0] == task.recipe
    # `arguments.parse_args` appends the subset to the name: e3c-ner -> e3c-ner_clinical
    assert task.name.startswith(config["task"])
    # The run of the task is named with it: by the YAML file and the subset that the launcher gives, and by the YAML file alone when it gives none
    assert arguments_of_a_run().task_of(config["task"], task.subset) == task.name
    if not task.cli_subset:
        assert tasks_registry.named_by(config["task"], config["subset"]) == task.name
    assert config["dataset"].startswith("DrBenchmark/")
    assert config["dataset"].split("/")[1].lower() == task.recipe
    assert config["train_ratio"] == 1.0
    # The name that the proportion of the training set had before is still read: the recipes of the repository have the one of today
    assert "fewshot" not in config


def test_recipes_only_have_their_scripts_and_their_yaml_files():
    """Neither data, nor results, nor models: they are in the directories of the repository. A recipe may have the prompts of its tasks."""
    for recipe in EVERY_RECIPE + ["fr/template"]:
        names = sorted(path.name for path in (ALL_RECIPES / recipe).iterdir() if not path.name.startswith(".") and path.name != "prompts")
        # The launchers of its tasks are files of the recipe itself, next to its README and to its two directories
        launchers = [name for name in names if re.fullmatch(r"run_[a-z_]+\.sh", name) and (ALL_RECIPES / recipe / name).is_file()]
        assert launchers and sorted(set(names) - set(launchers)) == ["README.md", "scripts", "yaml"], recipe
        # A file of prompts has the name of the YAML file of its task
        if (ALL_RECIPES / recipe / "prompts").exists():
            assert {path.name for path in (ALL_RECIPES / recipe / "prompts").iterdir()} <= {path.name for path in (ALL_RECIPES / recipe / "yaml").iterdir()}, recipe
        assert not [path for path in (ALL_RECIPES / recipe / "scripts").iterdir() if path.is_dir() and path.name != "__pycache__"], recipe
    # The recipe of a corpus of another language has the prompts of each of its tasks, in the language of the corpus: a decoder is asked in the language of the texts
    for task in OF_OTHER_CORPORA + IN_THEIR_LANGUAGE:
        assert (task.recipe_dir / "prompts" / task.config_path.name).is_file(), task.name


def is_something(path):
    """Whether a file or a directory is something of the repository: not what Git does not track, the bytecode of scripts and what a file browser writes."""
    if path.is_dir():
        return path.name != "__pycache__" and any(is_something(inside) for inside in path.iterdir())
    return path.name != ".DS_Store"


def test_recipes_are_in_the_directory_of_their_language(tmp_path):
    """The recipes of the benchmark, which is in French, are in `recipes/fr/`, with the template that a recipe is made from: next to this directory, what describes the recipes."""
    # The directory that a recipe left when it moved there may still be in a repository that was updated, with the bytecode of its scripts
    left = tmp_path / "cas"
    (left / "scripts" / "__pycache__").mkdir(parents=True)
    for name in ("scripts/__pycache__/pos.cpython-311.pyc", "scripts/.DS_Store", ".DS_Store"):
        (left / name).write_bytes(b"")
    assert not is_something(left) and is_something(RECIPES / "cas") and is_something(ALL_RECIPES / "README.md")
    (left / "yaml").mkdir()
    assert not is_something(left)
    (left / "yaml" / "pos.yaml").write_text("epochs: 1\n")
    assert is_something(left)

    # The directory of each language that the table has tasks for, the one of the benchmark among them
    assert sorted(path.name for path in ALL_RECIPES.iterdir() if is_something(path)) == ["README.md", *sorted(tasks_registry.by_language())] == ["README.md", *RECIPES_OF]
    assert sorted(path.name for path in RECIPES.iterdir() if is_something(path)) == sorted(RECIPE_NAMES + ["template"]) and len(RECIPE_NAMES) == 19
    for language, recipes in RECIPES_OF.items():
        assert sorted(path.name for path in (ALL_RECIPES / language).iterdir() if is_something(path)) == sorted(recipes + ["template"] * (language == "fr")), language
    # Each recipe is where the table of the tasks looks for it, with the script and the YAML file of each of its tasks
    for task in ALL_TASKS + OF_OTHER_CORPORA:
        assert Path(tasks_registry.recipe_dir(task.name)) == ALL_RECIPES / task.language / task.recipe == task.recipe_dir, task.name
        assert Path(tasks_registry.script_of(task.name)).is_file() and Path(tasks_registry.config_of(task.name)).is_file(), task.name
    assert all(task.recipe_dir == RECIPES / task.recipe for task in ALL_TASKS)


def test_file_that_is_still_where_the_recipes_were_is_read_there(tmp_path, monkeypatch):
    """The recipes were in `recipes/<recipe>/`: a file of one's own that is still there, which Git does not track and nothing moved, is read where it is."""
    use_repository(monkeypatch, tmp_path)
    recipes = tmp_path / "recipes"
    script_of, config_of = tasks_registry.script_of, tasks_registry.config_of

    def written(*names):
        recipes.joinpath(*names).parent.mkdir(parents=True, exist_ok=True)
        recipes.joinpath(*names).write_text("")
        return str(recipes.joinpath(*names))

    # A file that is nowhere is one of the recipe, where the recipes are: what is said of a file that is missing names this place
    assert tasks_registry.recipe_dir("cas-pos") == str(recipes / "fr" / "cas") and tasks_registry.scripts_dir("cas-pos") == str(recipes / "fr" / "cas" / "scripts")
    assert (script_of("cas-pos"), config_of("cas-pos")) == (str(recipes / "fr" / "cas" / "scripts" / "pos.py"), str(recipes / "fr" / "cas" / "yaml" / "pos.yaml"))
    # A recipe that nothing moved: its script and its YAML file are read where the recipes were
    script, config = written("cas", "scripts", "pos.py"), written("cas", "yaml", "pos.yaml")
    assert (script_of("cas-pos"), config_of("cas-pos")) == (script, config)
    assert tasks_registry.command("cas-pos", "some/model")[1:4] == [script, "--config", config]
    # Whatever the directory of the recipe has, as the file of prompts that was written where the recipes are: each file is looked for
    written("fr", "cas", "prompts", "pos.yaml")
    assert (script_of("cas-pos"), config_of("cas-pos")) == (script, config)
    # A file of one's own in a recipe of the benchmark: the script of the recipe is where the recipes are, and the YAML file of a task of one's own where it was
    of_the_recipe = written("fr", "cas", "scripts", "pos.py")
    assert (script_of("cas-pos"), config_of("cas-pos")) == (of_the_recipe, config)
    # The file of the recipe is the one that is read when both are there
    of_the_recipe = written("fr", "cas", "yaml", "pos.yaml")
    assert config_of("cas-pos") == of_the_recipe != config
    # What has the name of a file and is not one is not read: a directory, and the bytecode of a script that moved
    (recipes / "e3c" / "scripts" / "ner.py").mkdir(parents=True)
    written("e3c", "scripts", "__pycache__", "ner.cpython-311.pyc")
    assert script_of("e3c-ner_clinical") == str(recipes / "fr" / "e3c" / "scripts" / "ner.py")
    # A task in another language has the files of the task of the benchmark, where they are
    earlier = written("mantragsc", "yaml", "ner.yaml")
    assert config_of("mantragsc-ner_emea@de") == config_of("mantragsc-ner_emea") == earlier
    assert script_of("mantragsc-ner_emea@de") == str(recipes / "fr" / "mantragsc" / "scripts" / "ner.py")


@pytest.mark.parametrize("directory", ["corpora", "runs", "models", "reports", "logs"])
def test_what_the_commands_write_is_not_in_the_repository_of_git(directory):
    """The directories of the corpora, of the runs, of the models and of the reports are kept empty: git ignores what is written in them."""
    assert (REPO / directory / ".gitignore").read_text().splitlines()[0] == "*"


def test_recipes_readme_lists_every_task():
    """The tables of `recipes/README.md` give the name of each task that has a recipe and the command of its launcher: the tasks of the benchmark, then the ones of each other language."""
    readme = (ALL_RECIPES / "README.md").read_text()
    of_the_benchmark, _, others = readme.partition("\n## Datasets in other languages\n")

    def rows(text):
        found = re.findall(r"\| `([a-z0-9]+-[a-z_]+(?:@[a-z]+)?)`\s*\| `(\./run[^`]*)`\s*\|$", text, re.M)
        assert len(dict(found)) == len(found)
        return dict(found)

    def expected(tasks):
        return {task.name: " ".join([f"./{task.launcher}", "<model>"] + ([task.launcher_subset] if task.launcher_subset else [])) for task in tasks}

    assert rows(of_the_benchmark) == expected(ALL_TASKS)
    assert others and rows(others.partition("\n## ")[0]) == expected(OF_OTHER_CORPORA + IN_THEIR_LANGUAGE)
    # A table for each language, under its code, with a link to the recipe of each of its corpora
    for language, recipes in RECIPES_OF.items():
        if language != "fr":
            table = others.partition(f"\n### `{language}`")[2].partition("\n### ")[0]
            assert set(rows(table)) == {task.name for task in OF_OTHER_CORPORA + IN_THEIR_LANGUAGE if task.language == language}, language
            assert sorted(re.findall(rf"\]\(\./{language}/([a-z0-9]+)/\)", table)) == recipes, language


@pytest.mark.parametrize("task", WITH_A_RECIPE, ids=task_ids)
def test_recipe_readme_documents_the_task(task):
    readme = (task.recipe_dir / "README.md").read_text()
    assert task.name in readme
    assert f"`{task.launcher}`" in readme
    assert f"`yaml/{task.config_path.name}`" in readme
    if task.subset:
        assert f"`{task.subset}`" in readme


@pytest.mark.parametrize("recipe", EVERY_RECIPE + ["fr/template"])
def test_recipe_readme_shows_its_launchers_where_they_are(recipe):
    """The commands of the README of a recipe start its launchers, each one, where they are: from the root of the repository, or from the directory that the commands go to first."""
    directory = ALL_RECIPES / recipe
    # The README of the template is the one of the recipe that is made from it, which the guide names `mycorpus`
    readme = (directory / "README.md").read_text(encoding="utf-8").replace("recipes/fr/mycorpus/", "recipes/fr/template/")
    started = set()
    for block in re.findall(r"^```bash\n(.*?)^```$", readme, re.M | re.S):
        typed_from = REPO
        for words in (shlex.split(line, comments=True) for line in block.splitlines()):
            if words[:1] == ["cd"]:
                typed_from = typed_from / words[1]
            elif words[:1] == ["bash"]:
                assert (typed_from / words[1]).is_file(), words
                started.add((typed_from / words[1]).resolve())
    assert started == {path.resolve() for path in directory.glob("*.sh")} != set(), recipe


def text_files():
    """The files of the repository that are written by hand: code, scripts, configuration and documentation."""
    patterns = [
        "*.md", "*.py", "*.sh", "*.txt", "*.toml", "*.yml", "*.yaml", "*.ini", ".flake8", ".gitignore", ".github/workflows/*.yml",
        "drbenchmark/**/*.py", "drbenchmark/**/*.md", "recipes/*.md", "recipes/**/*.md",
        "recipes/**/scripts/*.py", "recipes/**/*.sh", "recipes/**/yaml/*.yaml", "tests/*.py",
    ]
    return sorted({path for pattern in patterns for path in REPO.glob(pattern) if path.is_file()})


def test_text_files_have_unix_line_endings():
    """With a Windows line ending, a script for bash fails, and every line of a file differs when it is compared."""
    files = text_files()
    # The README file of each recipe, among other ones
    assert len(files) > 100
    assert [str(path.relative_to(REPO)) for path in files if b"\r" in path.read_bytes()] == []


def test_tests_are_laid_out_as_the_package():
    """One directory of tests for each sub-package, with the name of the sub-package: what they share is above them."""
    tests = REPO / "tests"
    packages = sorted(path.name for path in PACKAGE.iterdir() if path.is_dir() and (path / "__init__.py").is_file())
    directories = sorted(path.name for path in tests.iterdir() if path.is_dir() and not path.name.startswith((".", "__")))
    assert directories == sorted(packages + ["docs", "recipes"])
    assert all(list((tests / directory).glob("test_*.py")) for directory in directories)
    # What is not about one sub-package: the functions of the package itself, the files of the dependencies, what stands for the HuggingFace Hub,
    # and the small files that are written as the authors of the corpora distribute theirs
    assert sorted(path.name for path in tests.glob("*.py")) == [
        "conftest.py", "distributed.py", "fake_hub.py", "helpers.py", "minimum_versions.py", "synthetic.py", "test_api.py", "test_dependencies.py"]
    # A test file is imported by its path: the directories are not packages
    assert not list(tests.rglob("__init__.py"))
    assert "--import-mode=importlib" in (REPO / "pytest.ini").read_text() and "pythonpath = . tests" in (REPO / "pytest.ini").read_text()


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
    assert {"python-version": "3.12", "dependencies": "minimum"} in workflow["strategy"]["matrix"]["environment"]
    (install,) = [step["run"] for step in workflow["steps"] if step.get("name") == "Install the dependencies"]
    assert 'case "${{ matrix.environment.dependencies }}" in' in install and "minimum) python tests/minimum_versions.py > minimum.txt" in install


def test_continuous_integration_runs_every_test_in_one_of_its_parts():
    """The jobs of the continuous integration run the suite in parts, each with its options of pytest: every test is in one part, and in one only."""
    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "tests.yml").read_text())["jobs"]["tests"]
    parts = workflow["strategy"]["matrix"]["part"]
    (run,) = [step["run"] for step in workflow["steps"] if step.get("name") == "Run the tests"]
    assert run == "pytest ${{ matrix.part.tests }}" and "${{ matrix.part.name }}" in workflow["name"]
    assert len(parts) > 1 and len({part["name"] for part in parts}) == len(parts)

    def collected(options):
        """The tests that pytest runs with these options, by their names: what a job of the part runs."""
        command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *shlex.split(options)]
        completed = subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=300)
        assert completed.returncode == 0, completed.stdout[-2000:] + completed.stderr[-2000:]
        return [line for line in completed.stdout.splitlines() if "::" in line]

    everything = collected("")
    of_the_parts = {part["name"]: collected(part["tests"]) for part in parts}
    assert all(of_the_parts.values()), {name: len(tests) for name, tests in of_the_parts.items()}
    in_a_part = [test for tests in of_the_parts.values() for test in tests]
    assert len(in_a_part) == len(set(in_a_part)), "a test is in two parts"
    assert sorted(in_a_part) == sorted(everything)
    # What is compared is the suite: this test is in it
    assert "tests/recipes/test_consistency.py::test_continuous_integration_runs_every_test_in_one_of_its_parts" in everything
