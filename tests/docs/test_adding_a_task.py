"""Tests of the guide that adds a task, `docs/adding_a_task.md`, and of the recipe it starts from.

`recipes/fr/template/` is not a recipe of the benchmark: no task of the table of the tasks uses it. The last
test follows the guide in a copy of the repository, and runs the task that it adds.
"""

import os
import re
import shlex
import shutil
import subprocess

import pytest
import yaml

import synthetic
from helpers import ALL_TASKS, PACKAGE, RECIPE_NAMES, REPO, TASKS, TEMPLATE, Task, copy_package, python_m, read_json, run_command, run_tool

from drbenchmark.corpus import cli as corpus_cli, formats as corpus_formats
from drbenchmark.metrics import registry as metrics_registry

GUIDE = REPO / "docs" / "adding_a_task.md"
# The task that the guide adds: its line of the table of the tasks
LINE_OF_THE_TABLE = "    'mycorpus-cls': Script('cls.py', 'cls.yaml'),\n"


def code_blocks(language):
    """The blocks of code of the guide that are in a language."""
    return re.findall(rf"^```{language}\n(.*?)^```$", GUIDE.read_text(encoding="utf-8"), re.M | re.S)


def test_template_is_not_a_recipe_of_the_benchmark():
    assert TEMPLATE.is_dir() and "template" not in RECIPE_NAMES
    assert not any(name.startswith(("template-", "mycorpus-")) for name in TASKS)


def test_template_has_the_files_of_a_recipe():
    # Neither the bytecode of Python, nor what a file browser leaves in a directory that it showed
    files = sorted(str(path.relative_to(TEMPLATE)) for path in TEMPLATE.rglob("*")
                   if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith("."))
    # Nothing else: the corpora, the runs and the models are in the directories of the repository
    written = ["README.md", "scripts/cls.py", "scripts/run_cls.sh", "yaml/cls.yaml"]
    assert files == written
    # The guide lists them
    guide = GUIDE.read_text(encoding="utf-8")
    assert all(f"| `{name}`" in guide for name in written)
    assert all(f"`{directory}/`" in guide for directory in ("corpora", "runs", "models")) and "save_models" not in guide and "local_hf" not in guide


def test_script_of_the_template_starts_as_the_other_ones():
    """What a script does before it states its task: it finds the shared code and reads the arguments of its run."""
    def beginning(path):
        lines = path.read_text(encoding="utf-8").splitlines()
        return lines[lines.index("import sys"):lines.index("from drbenchmark.task import sequence_classification  # noqa: E402") + 1]

    script = TEMPLATE / "scripts" / "cls.py"
    reference = Task("cas-cls")
    assert beginning(script) == beginning(reference.scripts_dir / reference.script)

    lines = script.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("TASK = ") for line in lines) == 1
    assert lines[-2:] == ["if __name__ == '__main__':", "    TASK.train()"]


def test_yaml_file_of_the_template_has_the_keys_of_the_other_ones():
    config = yaml.safe_load((TEMPLATE / "yaml" / "cls.yaml").read_text(encoding="utf-8"))
    reference = Task("cas-cls").config
    assert set(config) == set(reference)
    assert (config["task"], config["dataset"], config["subset"], config["train_ratio"]) == ("mycorpus-cls", "DrBenchmark/MyCorpus", None, 1.0)


def test_launcher_of_the_template_is_the_one_of_a_recipe():
    launcher = TEMPLATE / "scripts" / "run_cls.sh"
    assert os.access(launcher, os.X_OK)
    reference = Task("diamed-cls")
    # A script is named after its task: the one of a classification is `cls.py` in both recipes
    assert reference.script == "cls.py" and launcher.read_text() == reference.launcher_path.read_text()


def test_readme_of_the_template_documents_its_task():
    """As the README of a recipe has to: the task, its launcher and its YAML file."""
    readme = (TEMPLATE / "README.md").read_text(encoding="utf-8")
    assert all(text in readme for text in ("mycorpus-cls", "`run_cls.sh`", "`yaml/cls.yaml`"))


def test_guide_shows_the_template():
    """The task of the template, the line of the table of the tasks and the synthetic dataset: the guide shows what the last test uses."""
    script = (TEMPLATE / "scripts" / "cls.py").read_text(encoding="utf-8").splitlines()
    task, line_of_the_table, dataset = code_blocks("python")
    # The lines of the script that state its task, without its comments
    shown = [line for line in task.splitlines() if line]
    assert shown == [line for line in script[script.index("def build_text(e, tokenizer):"):-3] if line and not line.lstrip().startswith("#")]
    assert line_of_the_table == LINE_OF_THE_TABLE
    assert dataset.startswith('        "mycorpus": {\n')


def test_guide_names_what_exists():
    """The files that the guide links to, and what it names in them."""
    guide = GUIDE.read_text(encoding="utf-8")
    links = re.findall(r"\]\((\.[^)]*)\)", guide)
    assert len(links) > 10 and all((GUIDE.parent / link.partition("#")[0]).exists() for link in links), links

    named = {
        "drbenchmark/task/registry.py": ["TASKS = {", "Script("],
        "drbenchmark/train/arguments.py": ["subset2task_detail = {"],
        "drbenchmark/metrics/registry.py": ["def kind_of("],
        "drbenchmark/corpus/base.py": ["class Corpus:"],
        "drbenchmark/corpus/sources.py": ["class Hub:", "class Zenodo(Web):", "class HubFiles(Web):", "class GitHub(Web):"],
        "tests/synthetic.py": ["def build_all("],
        "drbenchmark/tools/scores/build_excel_table_of_scores.py": ["order = [", "dataset2pretty = {"],
    }
    for path, names in named.items():
        source = (REPO / path).read_text(encoding="utf-8")
        for name in names:
            assert name in source, (path, name)
            assert re.sub(r"\W.*", "", name.removeprefix("def ").removeprefix("class ")) in guide, name
    # The class of a corpus and its sources, as the guide writes them
    assert all(written in guide for written in ("a `Corpus` named `MyCorpus`", '`Hub("DrBenchmark/MyCorpus")`', "`Zenodo(record, files)`", "`HubFiles(repository, commit, files)`",
                                                "`GitHub(repository, commit, files)`"))
    # The kinds of tasks, and the options of their scripts
    for module in ("token_classification", "sequence_classification", "multi_label_classification", "regression"):
        assert f"`{module}`" in guide and (PACKAGE / "task" / f"{module}.py").is_file()
    # The names of tasks that the tools know
    kinds = {word for kind in metrics_registry.KINDS for word in kind.words}
    assert kinds == {"ner", "pos", "cls", "mcqa", "regr"} == {task.kind for task in ALL_TASKS}
    assert all(f"`{kind}`" in guide for kind in kinds)


@pytest.mark.e2e
def test_guide_adds_a_task_that_runs(tiny_bert, tmp_path):
    """The steps of the guide, in a copy of the repository: the task is trained, its scores are collected and its model predicts."""
    repository = tmp_path / "repository"
    repository.mkdir()
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    shutil.copytree(TEMPLATE, repository / "recipes" / "fr" / "template", ignore=shutil.ignore_patterns("__pycache__"))

    # The recipe is a copy of the template, next to it
    copy, = [line for block in code_blocks("bash") for line in block.splitlines() if line.startswith("cp ")]
    assert copy == "cp -r recipes/fr/template recipes/fr/mycorpus" and subprocess.run(copy.split(), cwd=repository).returncode == 0
    recipe = repository / "recipes" / "fr" / "mycorpus"

    # 3. The line of the table of the tasks
    table = repository / "drbenchmark" / "task" / "registry.py"
    tasks = table.read_text(encoding="utf-8")
    assert tasks.count("TASKS = {\n") == 1
    table.write_text(tasks.replace("TASKS = {\n", "TASKS = {\n" + LINE_OF_THE_TABLE), encoding="utf-8")

    # 4. The data: the synthetic dataset of the guide, in the three files that its command imports
    datasets = eval("{" + code_blocks("python")[2] + "}", vars(synthetic))
    (import_corpus,) = [shlex.split(line) for line in code_blocks("bash")[1].splitlines()]
    assert import_corpus[:4] == ["python", "-m", "drbenchmark.corpus.cli", "import"]
    files = dict(zip(("train", "validation", "test"), ("train.csv", "dev.csv", "test.csv")))
    assert all(import_corpus[import_corpus.index(f"--{split}") + 1] == file for split, file in files.items())
    for split, file in files.items():
        corpus_formats.write_table(str(repository / file), corpus_cli.readable(datasets["mycorpus"][None][split]), ["id", "text", "label"], ",")
    completed = python_m(*import_corpus[2:], repository=repository)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.splitlines() == [
        f"mycorpus is saved in {repository}/corpora/mycorpus/default: 12 train, 6 validation, 6 test", "    label: 3 classes (first, second, third)"]

    # 5. The three commands, with a tiny model
    train, collect, predict = [shlex.split(line) for line in code_blocks("bash")[2].splitlines()]
    assert train[:3] == ["python", "-m", "drbenchmark.train.cli"] and predict[:3] == ["python", "-m", "drbenchmark.predict.cli"]
    assert collect == ["python", "-m", "drbenchmark.tools.cli", "collect-and-average-scores"]
    with_the_tiny_model = [str(tiny_bert) if argument == "Dr-BERT/DrBERT-7GB" else argument for argument in train[3:]]
    completed = python_m("drbenchmark.train.cli", *with_the_tiny_model, repository=repository)
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
    assert "INFO::1 run(s): 1 computed, 0 already computed, 0 failed" in completed.stderr
    (results,) = (repository / "runs" / "mycorpus-cls").glob("DrBenchmark-mycorpus-cls-*.json")
    assert (repository / "models" / "fine_tuned" / "mycorpus-cls" / results.stem / "config.json").is_file()
    # The recipe has nothing but its files, and what a file browser left in the template that it is a copy of
    assert sorted(path.name for path in recipe.iterdir() if not path.name.startswith(".")) == ["README.md", "scripts", "yaml"]

    completed = run_tool("collect-and-average-scores", repository, cwd=repository)
    assert completed.returncode == 0, completed.stderr[-3000:]
    collected = read_json(repository / "reports" / "results.json")
    assert {model: list(tasks) for model, tasks in collected.items()} == {str(tiny_bert): ["mycorpus|cls|1.0"]}
    assert set(collected[str(tiny_bert)]["mycorpus|cls|1.0"]) == {"macro_f1", "weighted_f1"}

    # A sentence that the tiny model knows the words of
    assert predict[3:7] == ["--task", "mycorpus-cls", "--model", "Dr-BERT/DrBERT-7GB"] and len(predict) == 8
    completed = python_m(
        "drbenchmark.predict.cli", "--task", "mycorpus-cls", "--model", tiny_bert, "le patient présente une douleur", repository=repository,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.strip() in ("first", "second", "third")

    # The launcher of the recipe does the same run: it is already computed
    completed = run_command(f"bash recipes/fr/mycorpus/scripts/run_cls.sh {tiny_bert} --seed 0 --epochs 1", cwd=repository)
    assert completed.returncode == 0 and "This configuration was already computed" in completed.stdout
    assert [path.name for path in (repository / "runs" / "mycorpus-cls").glob("*.json")] == [results.name]
