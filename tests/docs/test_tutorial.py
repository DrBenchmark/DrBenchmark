"""Tests of the tutorial, `docs/tutorial.md`: its commands, and what it says that they print.

The outputs that the tutorial shows are the ones of two real runs of DrBERT. The last test types
its commands in a copy of the repository, with a tiny model on the synthetic dataset of the task,
and compares what they print with what the tutorial shows.
"""

import json
import re
import shlex
import shutil
import sys

import pytest

import synthetic
from helpers import RECIPES, REPO, TASKS, Task, copy_package, python_m, read_json, run_command, use_stores

from drbenchmark import protocol
from drbenchmark.train import arguments as script_arguments, run as run_module

TUTORIAL = REPO / "docs" / "tutorial.md"
TASK = "quaero-ner_medline"
MODEL = "Dr-BERT/DrBERT-7GB"
# The first command of the tutorial: the next ones do the same runs
TRAINING = ["python", "-m", "drbenchmark.train.cli", "--tasks", TASK, "--models", MODEL, "--offline", "false", "--epochs", "5"]
# What follows the tasks and the model in this command: the options of the runs
OPTIONS = TRAINING[7:]
# The runs of the tutorial, by seed: their names are built from the arguments of this command
RUNS = ["DrBenchmark-quaero-ner_medline-66765a58aa49255c", "DrBenchmark-quaero-ner_medline-349383b8efbd1cfb"]
# What the first run says of where its values come from: the files that it reads, typed at the root of the repository, then its options
CONFIGURATION = "Configuration: recipes/fr/quaero/yaml/ner.yaml, then config.yaml, then the command line (--model_name Dr-BERT/DrBERT-7GB --seed 0 --epochs 5 --subset medline --offline false)"
# Where the tutorial says that the repository is, in the outputs that have its path
REPOSITORY = "/path/to/DrBenchmark"
# What is typed for each output that the tutorial shows: `python -m <module>`, and the tool for the command of the tools
TRAIN, PREDICT, TOOLS, MODELS = "drbenchmark.train.cli", "drbenchmark.predict.cli", "drbenchmark.tools.cli", "drbenchmark.model.cli"
COMMANDS = [
    [TRAIN], [TRAIN], [TRAIN], [TOOLS, "collect-and-average-scores"], [TOOLS, "build-excel-table-of-scores"],
    [PREDICT], [PREDICT], [TOOLS, "show-prediction-errors"], [MODELS, "remove", "--fine-tuned"],
]


def tutorial():
    return TUTORIAL.read_text(encoding="utf-8")


def blocks():
    """The blocks of the tutorial, in their order: (language, text)."""
    return re.findall(r"^```(\w+)\n(.*?)^```$", tutorial(), re.M | re.S)


def steps():
    """The commands that the tutorial shows the output of: [(arguments of the command, lines of the output)]."""
    all_blocks = blocks()
    return [
        (shlex.split(text), output.splitlines())
        for (language, text), (next_language, output) in zip(all_blocks, all_blocks[1:])
        if (language, next_language) == ("bash", "plain")
    ]


def shown(lines):
    """The lines of an output that the tutorial shows whole: `...` is what it cuts."""
    return [line for line in lines if line.strip() and "..." not in line]


def without_date(line):
    """A line without the time that the command which trains writes at the beginning of its messages."""
    return re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d ", "", line)


def shape(line):
    """A line without what depends on the model that is trained: the names of its runs, its numbers and the width of the columns."""
    line = re.sub(r"DrBenchmark-quaero-ner_medline-[0-9a-f]{16}", "RUN", line)
    line = re.sub(r"\d+(\.\d+)?", "N", line)
    return re.sub(r"\s+", " ", re.sub(r"N (bytes|kB|MB|GB)", "SIZE", line)).strip()


def words(labelled):
    """The words of a sentence that the command which predicts printed with its entities: `Une [toux sèche]/DISO`."""
    return re.sub(r"\]?/\S+", "", labelled).replace("[", "").split()


def anchors(path):
    """The anchors of the titles of a Markdown file, as GitHub builds them."""
    titles = re.findall(r"^#+ (.*)$", path.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


def test_tutorial_is_linked_and_its_links_lead_somewhere():
    assert "[docs/tutorial.md](./docs/tutorial.md)" in (REPO / "README.md").read_text(encoding="utf-8")
    links = [link for link in re.findall(r"\]\(([^)]*)\)", tutorial()) if not link.startswith("https://")]
    assert len(links) > 15
    for link in links:
        path, _, anchor = link.partition("#")
        # From the directory of the tutorial: another page of the documentation, or a file of the repository
        assert path == "" or path.startswith(("./", "../")), link
        assert (TUTORIAL.parent / path).exists(), link
        if anchor:
            assert anchor in anchors(TUTORIAL.parent / path if path else TUTORIAL), link


def test_tutorial_shows_the_output_of_its_commands():
    """Each command is followed by what it prints, but the installation and the removal of the runs."""
    languages = [language for language, _ in blocks()]
    assert languages[0] == languages[-1] == "bash" and languages.count("json") == 1
    assert steps()[0][0] == TRAINING
    assert [command[:2 + len(typed)] for (command, _), typed in zip(steps(), COMMANDS, strict=True)] == [["python", "-m", *typed] for typed in COMMANDS]
    # The second command is the first one, and the third one adds a run
    assert [command[len(TRAINING):] for command, _ in steps()[:3]] == [[], [], ["--nb-run", "2"]]
    assert all(command[:len(TRAINING)] == TRAINING for command, _ in steps()[:3])
    # The installation is the one of the README
    assert blocks()[0][1] in (REPO / "README.md").read_text(encoding="utf-8")


def test_tutorial_says_what_the_repository_has():
    """The numbers that the tutorial gives: the tasks, the epochs, the runs and the size of the training set."""
    text = tutorial()
    # The tasks of the paper, with its additional ones, and the ones that were added since
    assert len(TASKS) >= 27 and f"one of the {len(TASKS)} names" in text
    assert Task(TASK).config["epochs"] == 15 and "`--epochs 5`: 5 epochs instead of the 15 of the task" in text
    assert protocol.NB_RUNS == 4
    assert "4 runs in the paper" in text and "The table expects 4 runs for a task" in text and "`python -m drbenchmark.train.cli --tasks all --nb-run 4`" in text
    # The table of the subsets, in the README of the recipe: training, validation and test sets
    sizes = re.search(r"^\| `medline` \|\s*(\d+) \|\s*\d+ \|\s*(\d+) \|$", (RECIPES / "quaero" / "README.md").read_text(encoding="utf-8"), re.M)
    assert f"with {sizes[1]} titles to train on" in text and f"{sizes[2]} examples of the test set" in text
    # The table of the epochs says the number of examples of the validation set, which its scores are computed on
    validation = re.search(r"^\| `medline` \|\s*\d+ \|\s*(\d+) \|\s*\d+ \|$", (RECIPES / "quaero" / "README.md").read_text(encoding="utf-8"), re.M)[1]
    assert f"\n{' ' * 20}validation set ({validation} examples)\n epoch  train loss    loss  overall precision  overall recall  overall f1  overall accuracy  macro f1\n" in text


def test_tutorial_shows_where_the_values_of_its_run_come_from():
    """The line that the first run writes: the YAML file of its task, `config.yaml`, then the options that the command gives it."""
    from drbenchmark.train import display

    task = Task(TASK)
    # What the command starts for the first run: the script of the task, with its seed and the options of the tutorial
    options = script_arguments.typed_options([*task.command(MODEL)[2:], "--seed", "0", *OPTIONS])
    written = []
    display.configuration([str(task.config_path.relative_to(REPO)), "config.yaml"], options, write=written.append)
    assert written == [CONFIGURATION] and tutorial().count(CONFIGURATION + "\n") == 1
    assert "[recipes/fr/quaero/yaml/ner.yaml](../recipes/fr/quaero/yaml/ner.yaml)" in tutorial() and task.config["epochs"] == 15


def test_runs_of_the_tutorial_have_the_names_it_shows(monkeypatch, tmp_path):
    """The name of a run is built from its arguments: the ones of the tutorial name the runs that it shows.

    `max_position_embeddings` is given with the value of `config.yaml` that the tutorial was typed
    with, for the test not to depend on that file, nor on the runs that the repository has.
    """
    task = Task(TASK)
    use_stores(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    # What the command starts for the task, without the seed: with one, a run that exists stops the script
    monkeypatch.setattr(sys, "argv", [*task.command(MODEL)[1:], *OPTIONS, "--max_position_embeddings", "512"])
    arguments = vars(script_arguments.parse_args())
    assert [run_module.create_run_name({**arguments, "seed": seed}) for seed in (0, 1)] == RUNS

    text = tutorial()
    assert set(re.findall(r"DrBenchmark-quaero-ner_medline-[0-9a-f]{16}", text)) == set(RUNS)
    # The results and the model of the first run, then what the tools say of each run
    assert f"`runs/{TASK}/{RUNS[0]}.json`" in text and f"`models/fine_tuned/{TASK}/{RUNS[0]}/`" in text
    assert f"Run: {REPOSITORY}/runs/{TASK}/{RUNS[0]}.json\nTask {TASK}, model {MODEL}, seed 0 (other seeds: 1)\n" in text
    assert f"{REPOSITORY}/models/fine_tuned/{TASK}/{RUNS[1]}  445.3 MB  ({TASK}, {MODEL}, seed 1)\n" in text
    # The same runs with and without the network: the tutorial is typed with it, the benchmark is run without it
    monkeypatch.setattr(sys, "argv", [*task.command(MODEL)[1:], "--offline", "true", *OPTIONS[2:], "--max_position_embeddings", "512"])
    assert [run_module.create_run_name({**vars(script_arguments.parse_args()), "seed": seed}) for seed in (0, 1)] == RUNS
    # The removal of the runs: the models that the tool finds from the results, then the results
    removal = blocks()[-1][1].splitlines()
    assert removal == [
        f"python -m drbenchmark.model.cli remove --fine-tuned --task {TASK} --model {MODEL} --all --yes",
        "rm " + " ".join(f"runs/{TASK}/{run}.json" for run in RUNS),
    ]


@pytest.mark.e2e
def test_commands_of_the_tutorial_print_what_it_shows(tiny_bert, synthetic_data, tmp_path):
    """The tutorial, typed in a copy of the repository with a tiny model: each line that it shows is printed.

    The numbers and the names of the runs are not the ones of DrBERT: the lines are compared
    without them. The lines that depend on what a model predicts, the confusions and the examples
    of `show-prediction-errors`, are not compared.
    """
    repository = tmp_path / "DrBenchmark"
    repository.mkdir()
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    shutil.copytree(RECIPES / "quaero", repository / "recipes" / "fr" / "quaero", ignore=shutil.ignore_patterns("__pycache__"))
    # The corpus of the task, where it is saved: neither the corpora nor the runs of this repository
    shutil.copytree(synthetic.corpus_dir(synthetic_data, "quaero", "medline"), repository / "corpora" / "quaero" / "medline")

    def results():
        return sorted((repository / "runs" / TASK).glob("*.json"), key=lambda path: read_json(path)["hyperparameters"]["seed"])

    def kept_models():
        return sorted(path.name for path in (repository / "models" / "fine_tuned" / TASK).iterdir())

    def type_command(command):
        """Type a command of the tutorial for the tiny model, on the local data and for one epoch: the lines that it prints."""
        assert command[:2] == ["python", "-m"]
        module, *arguments = [str(tiny_bert) if argument == MODEL else argument for argument in command[2:]]
        if module == TRAIN:
            first = arguments.index(OPTIONS[0])
            assert arguments[first:first + 4] == OPTIONS == ["--offline", "false", "--epochs", "5"]
            arguments[first:first + 4] = ["--offline", "true", "--epochs", "1"]
        if arguments[:1] == ["show-prediction-errors"]:
            # The test set is the local one too
            arguments.append("--offline")
        completed = python_m(module, *arguments, repository=repository)
        assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
        # As the tutorial writes them, with its model and its repository. A model that is given by its path is named
        # by it, but when the command says which model predicts: by the name of its directory
        printed = (completed.stdout + completed.stderr).replace(str(tiny_bert), MODEL).replace(f"Model: {tiny_bert.name} ", f"Model: {MODEL} ")
        printed = printed.replace(str(repository), REPOSITORY)
        # The options that a run shows are the ones of the tutorial, which is typed with the network and for five epochs
        printed = printed.replace("--seed 0 --epochs 1 --subset medline --offline true)", "--seed 0 --epochs 5 --subset medline --offline false)")
        return [without_date(line) for line in printed.splitlines()]

    for number, (command, output) in enumerate(steps()):
        printed = type_command(command)
        expected = [without_date(line) for line in shown(output)]
        assert expected, command
        if command[2] == TRAIN or command[3:4] == ["collect-and-average-scores"]:
            # Messages that do not depend on the model: the runs that are computed and the ones that are not
            messages = [line for line in expected if line.startswith(("INFO::", "This configuration", "Reading", "Dumping", "Averaging"))]
            assert messages and [line for line in messages if line not in printed] == [], command
            # What a run shows of its training depends on it: the lines of its epochs and the scores of its test set are
            # compared without their numbers, and without the star of the model that is kept
            shapes = {shape(line).removesuffix(" *") for line in printed}
            shown_of_the_run = [line for line in expected if line not in messages]
            assert [line for line in shown_of_the_run if shape(line).removesuffix(" *") not in shapes] == [], command
            if number == 0:
                # The first run is the one whose training the tutorial shows: its five epochs, and its scores
                # Where the values of the run come from, as the run writes it: the line is the one of the command of the tutorial
                assert shown_of_the_run[0] == CONFIGURATION and CONFIGURATION in printed
                assert [shape(line) for line in shown_of_the_run][1:5] == [
                    "Training: N examples, N epochs, N steps", "validation set (N examples)", "epoch train loss loss overall precision overall recall overall fN overall accuracy macro fN",
                    "N N N N N N N N *"]
                # Its five epochs: the first one is the best one so far, and each of the next ones has a star when it is
                assert len([line for line in shown_of_the_run if shape(line).removesuffix(" *") == "N N N N N N N N"]) == 5
                assert [shape(line) for line in shown_of_the_run][-5:] == [
                    "* The model of epoch N is kept: overall accuracy N on the validation set.", "Test set: N examples", "overall fN N", "overall accuracy N",
                    "Results: runs/quaero-ner_medline/RUN.json"]
        elif command[2] == PREDICT and "--list" not in command:
            # The model that is taken, then the sentence with its entities: the words are the same, not the entities
            model, sentence = expected
            assert shape(model) in map(shape, printed)
            assert words(sentence) == "Une femme de 44 ans était hospitalisée pour une toux sèche .".split()
            assert words(sentence) in map(words, printed)
        else:
            # The lines that do not depend on what the model predicts: the other ones are indented, or start an example
            expected = [line for line in expected if not line.startswith((" ", "["))]
            assert len(expected) >= 2 and [line for line in expected if shape(line) not in map(shape, printed)] == [], command
        # Each run that is computed writes its results and keeps its model: the first command computes one, the third one another
        assert sorted(path.stem for path in results()) == kept_models()
        assert len(kept_models()) == (1 if number < 2 else 2), command

    # The scores that are collected: the two runs of the task, as the tutorial shows them
    collected = read_json(repository / "reports" / "results.json")
    of_the_tutorial, = [json.loads(text) for language, text in blocks() if language == "json"]
    assert list(of_the_tutorial) == [MODEL] and list(collected) == [str(tiny_bert)]
    assert {task: {score: len(runs) for score, runs in scores.items()} for task, scores in collected[str(tiny_bert)].items()} \
        == {task: {score: len(runs) for score, runs in scores.items()} for task, scores in of_the_tutorial[MODEL].items()} \
        == {"quaero|ner_medline|1.0": {"overall_f1": 2, "overall_accuracy": 2}}

    # 6. `--yes` removes the model that is not taken to predict: the results stay
    printed = type_command(["python", "-m", MODELS, "remove", "--fine-tuned", "--yes"])
    assert len(kept_models()) == 1 and len(results()) == 2, printed

    # What next: the two runs are removed. Their names are not the ones of the runs of DrBERT
    first, second = blocks()[-1][1].splitlines()
    type_command(shlex.split(first))
    assert kept_models() == [] and len(results()) == 2
    for shown_name, path in zip(RUNS, results()):
        second = second.replace(shown_name, path.stem)
    assert run_command(shlex.split(second), cwd=repository).returncode == 0
    assert results() == [] and "No run in " in " ".join(type_command(["python", "-m", PREDICT, "--list"]))
