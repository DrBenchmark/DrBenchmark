"""Tests of `drbenchmark.train.arguments` and `drbenchmark.train.run`: command line of a script, and names of the runs."""

import argparse
import json
import os
import re
import subprocess
import sys

import pytest
import yaml

from helpers import ALL_TASKS, IN_OTHER_LANGUAGES, RECIPES, REPO, Task, relative_path, use_stores

from drbenchmark import paths
from drbenchmark.model import methods
from drbenchmark.train import arguments as script_arguments, display, run as run_module

MODEL = "Dr-BERT/DrBERT-7GB"
GLOBAL_CONFIG = yaml.safe_load((REPO / "config.yaml").read_text())


def task_ids(task):
    return task.name


@pytest.fixture
def stores(tmp_path, monkeypatch):
    """Empty directories for the corpora, the runs and the models: a test does not depend on what the repository has."""
    return use_stores(monkeypatch, tmp_path / "stores")


@pytest.fixture
def parse(monkeypatch, stores):
    """Parse the arguments as the script of a task does.

    The script is run with the arguments given by its launcher, followed by `extra_args`.
    It is started from `cwd`: from the directory of its recipe by default, where its launcher is.
    """
    def parse(task, *extra_args, model=MODEL, cwd=None):
        if isinstance(task, str):
            task = Task(task)
        script = task.script_arg if cwd is None else relative_path(task.scripts_dir / task.script, cwd)
        monkeypatch.chdir(task.recipe_dir if cwd is None else cwd)
        monkeypatch.setattr(sys, "argv", [script, *task.script_args(model, cwd), *extra_args])
        return script_arguments.parse_args()

    return parse


@pytest.fixture
def starting_directories(tmp_path):
    """Directories a script can be started from, other than the directory of its recipe."""
    def directories(task):
        other_recipe = "essai" if task.recipe != "essai" else "cas"
        return {
            "the root of the repository": REPO,
            "a directory out of the repository": tmp_path,
            # Its `yaml/` directory has files with the same names as the one of the task
            "another recipe": RECIPES / other_recipe,
            # Where the script is: `../yaml/` is then the directory of its YAML file
            "the scripts of its recipe": task.scripts_dir,
            # Its `../yaml/` directory has files with the same names as the one of the task
            "the scripts of another recipe": RECIPES / other_recipe / "scripts",
        }

    return directories


def but(args, *names):
    """The arguments of a run, without some of them."""
    return {name: value for name, value in vars(args).items() if name not in names}


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_task_name_and_subset(task, parse):
    """The name of a task for the command is the one written in the results of the run."""
    args = parse(task)
    assert args.task == task.name
    assert args.subset == task.subset
    assert args.dataset == task.config["dataset"]


@pytest.mark.parametrize("task", IN_OTHER_LANGUAGES, ids=task_ids)
def test_task_in_another_language_has_the_values_of_the_task_of_the_benchmark(task, parse):
    """A run of `e3c-ner_clinical@en` reads another subset and is written in directories of its own: everything else is a run of `e3c-ner_clinical`."""
    from drbenchmark.task import registry

    french = Task(registry.of_the_benchmark(task.name))
    args, of_the_benchmark = parse(task, "--seed", "0"), parse(french, "--seed", "0")
    assert (args.task, args.subset, args.dataset) == (task.name, task.subset, french.config["dataset"]) and task.subset != french.subset
    assert (of_the_benchmark.task, of_the_benchmark.subset) == (french.name, french.subset)
    assert (os.path.basename(args.run_dir), os.path.basename(args.output_dir)) == (task.name, task.name)
    its_own = ("task", "subset", "run_dir", "output_dir")
    assert but(args, *its_own) == but(of_the_benchmark, *its_own)
    assert run_module.create_run_name(args).startswith(f"DrBenchmark-{task.name}-")
    assert run_module.create_run_name(args).rsplit("-", 1)[1] != run_module.create_run_name(of_the_benchmark).rsplit("-", 1)[1]


def test_task_whose_name_has_nothing_after_its_kind_is_named_with_its_language(parse, monkeypatch):
    """`diamed-cls` in a subset that would be its English one is `diamed-cls@en`: the language follows the name of the task."""
    from drbenchmark.task import registry as tasks

    # The corpus of the task would say this subset for English: the table of the tasks follows from the classes of the corpora
    monkeypatch.setitem(tasks.OTHER_LANGUAGES, "diamed-cls", {"en": "en"})
    args = parse("diamed-cls", "--subset", "en", "--seed", "0")
    assert (args.task, args.subset, os.path.basename(args.run_dir)) == ("diamed-cls@en", "en", "diamed-cls@en")
    # What follows the kind of a task is what its subset adds, after `_`
    assert script_arguments.subset2task_detail["English_clinical"] == "clinical@en" and script_arguments.subset2task_detail["French_clinical"] == "clinical"
    assert parse("e3c-ner_clinical@en", "--seed", "0").task == "e3c-ner_clinical@en" and parse("diamed-cls", "--seed", "0").task == "diamed-cls"


def test_name_of_the_task_of_a_run_is_the_one_of_the_table(monkeypatch):
    """The YAML file of a recipe names its task, or what its tasks share: the table of the tasks says the task that reads a subset."""
    from drbenchmark.task import registry as tasks

    task_of, named_by = script_arguments.task_of, tasks.named_by
    # What the tasks of a script share, and the subset says the rest: in the language of the corpus, and in its other ones
    assert task_of("e3c-ner", "French_clinical") == "e3c-ner_clinical" == named_by("e3c-ner", "French_clinical")
    assert task_of("e3c-ner", "Italian_temporal") == "e3c-ner_temporal@it" and task_of("mantragsc-ner", "de_patents") == "mantragsc-ner_patents@de"
    assert task_of("quaero-ner", "medline") == "quaero-ner_medline" and task_of("mantragsc-ner", "fr_emea") == "mantragsc-ner_emea"
    # The name of a task, whose YAML file gives its subset: the table says nothing of it
    assert task_of("cas-ner_neg", "ner_neg") == "cas-ner_neg" and tasks.subset_of("cas-ner_neg") is tasks.NOT_SAID and named_by("cas-ner_neg", "anything") == "cas-ner_neg"
    assert task_of("medexpqa-mcqa", None) == "medexpqa-mcqa" and task_of("morfitt-cls", None) == "morfitt-cls" and task_of("clister-regr", "source") == "clister-regr"
    assert tasks.subset_of("e3c-ner_clinical") == "French_clinical" and tasks.subset_of("e3c-ner_clinical@en") == "English_clinical" and tasks.subset_of("clister-regr") == "source"
    # The task of a corpus of another language is named as one of the benchmark
    assert task_of("pharmaconer-ner", None) == "pharmaconer-ner" and tasks.subset_of("pharmaconer-ner") is None
    # The name of a task in another language of its corpus is this task for its subset, and so is the name of the task of the table
    assert task_of("e3c-ner_clinical@en", "English_clinical") == "e3c-ner_clinical@en" == task_of("e3c-ner_clinical", "English_clinical")
    monkeypatch.setitem(tasks.OTHER_LANGUAGES, "medexpqa-mcqa", {"es": "es", "it": "it"})
    assert task_of("medexpqa-mcqa", "it") == "medexpqa-mcqa@it" == task_of("medexpqa-mcqa@it", "it") and task_of("medexpqa-mcqa", None) == "medexpqa-mcqa"
    # A subset that two corpora name is the one of the corpus of the recipe: the Spanish questions add nothing to the name of another task
    monkeypatch.setitem(tasks.IN_LANGUAGES, "es", {**tasks.IN_LANGUAGES.get("es", {}), "preguntas-mcqa": tasks.Script("mcqa.py", "mcqa.yaml", "es")})
    assert task_of("preguntas-mcqa", "es") == "preguntas-mcqa" and task_of("medexpqa-mcqa", "es") == "medexpqa-mcqa@es" and task_of("diamed-cls", "es") == "diamed-cls"
    # A task whose name begins as the one of another task is not this task with something more: what is added to a name follows `_` or `@`
    monkeypatch.setitem(tasks.IN_LANGUAGES, "es", {**tasks.IN_LANGUAGES["es"], "preguntas-mcqabierta": tasks.Script("mcqa.py", "mcqabierta.yaml", "abierta")})
    assert task_of("preguntas-mcqa", "abierta") == "preguntas-mcqa" and task_of("preguntas-mcqabierta", "abierta") == "preguntas-mcqabierta"
    # Tasks that read the same subset, named as another one with something more: the name of the YAML file is the one of its own task, wherever the table has it
    monkeypatch.setitem(tasks.IN_LANGUAGES, "es", {"preguntas-mcqa_antes": tasks.Script("antes.py", "antes.yaml", "es"), **tasks.IN_LANGUAGES["es"],
                                                   "preguntas-mcqa_otra": tasks.Script("otra.py", "otra.yaml", "es")})
    assert named_by("preguntas-mcqa", "es") == "preguntas-mcqa" and named_by("preguntas-mcqa_otra", "es") == "preguntas-mcqa_otra" == named_by("preguntas-mcqa_otra", "anything")
    # A subset that two of them read, and not the task of this name: the table does not say which one the YAML file names
    monkeypatch.setitem(tasks.IN_LANGUAGES, "es", {**tasks.IN_LANGUAGES["es"], "preguntas-mcqa_uno": tasks.Script("uno.py", "uno.yaml", "dos"), "preguntas-mcqa_dos": tasks.Script("dos.py", "dos.yaml", "dos")})
    assert named_by("preguntas-mcqa", "dos") is None and task_of("preguntas-mcqa", "dos") == "preguntas-mcqa" and named_by("preguntas-mcqa", "es") == "preguntas-mcqa"

    # A task whose YAML file alone says its subset is this task, whatever the subset: a task that is named after it does not take its runs
    monkeypatch.setitem(tasks.IN_LANGUAGES, "es", {**tasks.IN_LANGUAGES["es"], "preguntas-ner": tasks.Script("ner.py", "ner.yaml"), "preguntas-ner_class": tasks.Script("ner.py", "ner_class.yaml", "a")})
    assert tasks.subset_of("preguntas-ner") is tasks.NOT_SAID and named_by("preguntas-ner", "a") == "preguntas-ner" == task_of("preguntas-ner", "a") and named_by("preguntas-ner_class", "a") == "preguntas-ner_class"

    # A recipe of one's own, which the table does not have, is named as it was: with what the subsets of three corpora of the benchmark add
    assert named_by("mine-ner", "emea") is None and task_of("mine-ner", "emea") == "mine-ner_emea" and task_of("mine-ner", "fr_patents") == "mine-ner_patents"
    assert task_of("mine-ner", "English_clinical") == "mine-ner_clinical@en" and task_of("mine-ner", "nl_medline") == "mine-ner_medline@nl"
    assert task_of("mine-ner", None) == "mine-ner" == task_of("mine-ner", "anything") and task_of("mine-ner", "es") == "mine-ner" and task_of("mine-mcqa", "it") == "mine-mcqa"
    # What they add is what it was before the catalogue had other corpora: the subsets of E3C and of Mantra-GSC
    assert set(script_arguments.subset2task_detail) == {"emea", "medline", "fr_emea", "fr_medline", "fr_patents", "French_clinical", "French_temporal"} | {
        subset for task, languages in tasks.OTHER_LANGUAGES.items() if task.split("-")[0] in ("e3c", "mantragsc") for subset in languages.values()}
    assert len(script_arguments.subset2task_detail) == 7 + 17


def test_yaml_file_gives_the_default_values(parse):
    task = Task("cas-pos")
    args = parse(task)
    for name in ("epochs", "batch_size", "weight_decay", "learning_rate", "train_ratio"):
        assert getattr(args, name) == task.config[name], name


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_directories_of_a_run_are_the_ones_of_the_repository(task, parse, stores):
    """The results of the runs of a task are in `runs/<task>/`, their models in `models/fine_tuned/<task>/`, the corpora in `corpora/`."""
    args = parse(task)
    assert args.run_dir == str(stores / "runs" / task.name)
    assert args.output_dir == str(stores / "models" / "fine_tuned" / task.name)
    assert args.data_dir == str(stores / "corpora")
    # They are the ones of the real repository for a command
    assert (paths.RUNS_DIR, paths.FINE_TUNED_DIR, paths.CORPORA_DIR) == tuple(str(stores / name) for name in ("runs", "models/fine_tuned", "corpora"))


def test_real_directories_are_at_the_root_of_the_repository():
    assert paths.REPO_DIR == str(REPO.resolve())
    expected = {"RECIPES_DIR": "recipes", "CORPORA_DIR": "corpora", "RUNS_DIR": "runs", "MODELS_DIR": "models", "PRETRAINED_DIR": "models/pretrained",
                "FINE_TUNED_DIR": "models/fine_tuned", "REPORTS_DIR": "reports", "CONFIG_FILE": "config.yaml"}
    for name, relative in expected.items():
        assert getattr(paths, name) == str(REPO.resolve().joinpath(*relative.split("/"))), name


def test_global_config_is_applied(parse):
    args = parse("cas-pos")
    assert set(GLOBAL_CONFIG) == {"offline", "max_position_embeddings", "trust_remote_code"}
    for name, value in GLOBAL_CONFIG.items():
        if name != "trust_remote_code":
            assert getattr(args, name) == value, name


def test_models_whose_code_may_be_executed_are_not_an_argument_of_a_run(parse, tmp_path, monkeypatch):
    """`trust_remote_code` of `config.yaml` is about the models: a run has the same arguments, and the same name, whatever the file names there."""
    assert GLOBAL_CONFIG["trust_remote_code"] == ["EuroBERT/EuroBERT-210m", "EuroBERT/EuroBERT-610m"]
    with_the_models = parse("cas-pos", "--seed", "1")
    assert not hasattr(with_the_models, "trust_remote_code")
    names = {run_module.create_run_name(with_the_models)}
    written = (REPO / "config.yaml").read_text()
    for models in ("", "trust_remote_code: [Some-Org/Some-Model]\n", "trust_remote_code:\n"):
        config = tmp_path / "config.yaml"
        config.write_text(written[:written.index("trust_remote_code:")] + models)
        monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
        args = parse("cas-pos", "--seed", "1")
        assert vars(args) == vars(with_the_models), models
        names.add(run_module.create_run_name(args))
    assert len(names) == 1


def test_command_line_overrides_the_yaml_file(parse):
    args = parse(
        "cas-pos",
        "--epochs", "3", "--batch_size", "2", "--learning_rate", "0.5", "--weight_decay", "0.25",
        "--seed", "7", "--train_ratio", "0.5", "--max_position_embeddings", "128", "--run_dir", "/tmp/somewhere/",
    )
    assert (args.epochs, args.batch_size, args.learning_rate, args.weight_decay) == (3, 2, 0.5, 0.25)
    assert (args.seed, args.train_ratio, args.max_position_embeddings) == (7, 0.5, 128)
    assert args.run_dir == "/tmp/somewhere"


def test_run_name_and_paths(parse):
    args = parse("e3c-ner_clinical", "--seed", "1")
    name = run_module.create_run_name(args)
    assert re.fullmatch(r"DrBenchmark-e3c-ner_clinical-[0-9a-f]{16}", name)
    assert run_module.get_run_path(args) == os.path.join(args.run_dir, f"{name}.json")
    assert run_module.get_model_path(args) == os.path.join(args.output_dir, name)


def test_run_name_depends_on_the_arguments(parse):
    reference = run_module.create_run_name(parse("cas-pos", "--seed", "1"))
    assert run_module.create_run_name(parse("cas-pos", "--seed", "1")) == reference
    assert run_module.create_run_name(parse("cas-pos", "--seed", "2")) != reference
    assert run_module.create_run_name(parse("cas-pos", "--seed", "1", "--epochs", "3")) != reference
    assert run_module.create_run_name(parse("cas-pos", "--seed", "1", model="other/model")) != reference
    for option, value in (("--batch_size", "2"), ("--learning_rate", "0.5"), ("--weight_decay", "0.5"), ("--max_position_embeddings", "64"),
                          ("--gradient_accumulation_steps", "2"), ("--train_ratio", "0.5"), ("--max_train_samples", "4"),
                          ("--max_val_samples", "4"), ("--max_test_samples", "4")):
        assert run_module.create_run_name(parse("cas-pos", "--seed", "1", option, value)) != reference, option


def test_seed_is_drawn_when_none_is_given(parse):
    seed = parse("cas-pos").seed
    assert isinstance(seed, int) and 0 <= seed < 2**32


def test_run_already_computed_is_skipped(parse, tmp_path):
    arguments = ("--seed", "1", "--run_dir", f"{tmp_path}/")
    run_path = run_module.get_run_path(parse("cas-pos", *arguments))
    with open(run_path, "w") as f:
        f.write("{}")

    with pytest.raises(SystemExit) as exit_info:
        parse("cas-pos", *arguments)
    assert exit_info.value.code == 0
    # Without a seed, another one is drawn instead of skipping the run
    assert parse("cas-pos", "--run_dir", f"{tmp_path}/").seed is not None


def test_run_of_the_repository_already_computed_is_skipped(parse, stores, capsys):
    """Without `--run_dir`, the results are looked for in `runs/<task>/`."""
    run_path = run_module.get_run_path(parse("cas-pos", "--seed", "1"))
    assert run_path.startswith(str(stores / "runs" / "cas-pos") + os.sep)
    os.makedirs(os.path.dirname(run_path))
    open(run_path, "w").close()
    capsys.readouterr()

    with pytest.raises(SystemExit) as exit_info:
        parse("cas-pos", "--seed", "1")
    assert exit_info.value.code == 0
    # The script first says where the values of its run come from, then that the run is computed: its YAML file is shown from the directory of
    # the recipe, which the run is started from
    configuration, said = capsys.readouterr().out.splitlines()[:2]
    assert configuration == f"Configuration: yaml/pos.yaml, then {REPO / 'config.yaml'}, then the command line (--model_name {MODEL} --seed 1)"
    assert said == f"This configuration was already computed (seed: 1, model: {MODEL})."
    # The run of another task, or with another seed, is not this one
    assert parse("cas-cls", "--seed", "1").seed == 1 and parse("cas-pos", "--seed", "2").seed == 2


def test_run_already_computed_shows_the_scores_of_its_test_set(parse, stores, capsys, tmp_path):
    """What the run wrote when it ended, and not its arguments: the scores that are kept of its task, its test set and where its results are."""
    args = parse("frenchmedmcqa-mcqa", "--seed", "1")
    run_path = run_module.get_run_path(args)
    os.makedirs(os.path.dirname(run_path))
    results = {"metrics": {"hamming_score": 0.3227491961414791, "exact_match": 0.13987138263665594, "other": 1.0},
               "hyperparameters": {"task": "frenchmedmcqa-mcqa", "seed": 1}, "predictions": {"real_labels": [[0, 1]] * 622}}
    said = f"This configuration was already computed (seed: 1, model: {MODEL}).\n"

    def started_again(written):
        with open(run_path, "w") as f:
            f.write(written)
        capsys.readouterr()
        with pytest.raises(SystemExit) as stopped:
            parse("frenchmedmcqa-mcqa", "--seed", "1")
        assert stopped.value.code == 0
        # Where the values of the run come from, which a run that is computed says too, then what follows
        configuration, _, following = capsys.readouterr().out.partition("\n")
        assert configuration == f"Configuration: yaml/mcqa.yaml, then {REPO / 'config.yaml'}, then the command line (--model_name {MODEL} --seed 1)"
        return following

    # The run is started from the directory of its recipe, which its results are not in: their path is whole
    assert started_again(json.dumps(results)) == (
        f"{said}\nTest set: 622 examples\n    hamming score  0.3227\n    exact match    0.1399\nResults: {run_path}\n")
    # Results that are not the ones of a run, or that cannot be read: the run is not computed again, and where they are is said
    for written in ("", "{}", "not JSON", json.dumps({"metrics": {"hamming_score": 0.5}}), json.dumps([1, 2]), json.dumps({"metrics": None, "predictions": None})):
        assert started_again(written) == f"{said}Results: {run_path}\n", written
    # Results whose scores are not the ones of their kind of task show the numbers that they have
    results["metrics"] = {"accuracy": 0.5, "names": ["a"], "macro avg": {"f1-score": 0.25}}
    assert started_again(json.dumps(results)) == f"{said}\nTest set: 622 examples\n    accuracy            0.5000\n    macro avg f1-score  0.2500\nResults: {run_path}\n"


def test_scores_that_a_run_shows_are_the_ones_of_its_kind_of_task():
    from drbenchmark.train import runs

    report = {"macro avg": {"f1-score": 0.25, "precision": 0.5}, "weighted avg": {"f1-score": 0.75}, "accuracy": 0.5, "0": {"f1-score": 1.0}}
    assert runs.shown_scores("cas-cls", report) == {"macro_f1": 0.25, "weighted_f1": 0.75}
    assert runs.shown_scores("cas-pos", {"overall_f1": 0.5, "overall_accuracy": 0.75, "DISO": {"f1": 1.0}}) == {"overall_f1": 0.5, "overall_accuracy": 0.75}
    # A task whose name does not say its kind, or whose scores are not the ones of its kind: the numbers, and the averaged F1 of a classification
    assert runs.shown_scores("mycorpus-other", report) == runs.shown_scores(None, report) == runs.main_scores(report)
    assert runs.main_scores(report) == {"macro avg f1-score": 0.25, "weighted avg f1-score": 0.75, "accuracy": 0.5}
    assert runs.shown_scores("cas-pos", {"accuracy": 0.5, "kept": True}) == {"accuracy": 0.5}


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_run_already_computed_is_skipped_before_the_libraries_are_loaded(task, parse, tmp_path):
    """Loading torch and transformers takes seconds: the script of a run whose results exist stops before."""
    options = ["--seed", "0", "--run_dir", f"{tmp_path}/"]
    # The results of the run, where its script looks for them: the script shows their scores
    with open(run_module.get_run_path(parse(task, *options)), "w") as f:
        json.dump({"metrics": {"accuracy": 0.5}, "predictions": {"real_labels": [0, 1, 0]}}, f)

    # The script, as the command that trains starts it: from any directory
    program, *arguments = task.command(MODEL)
    completed = subprocess.run(
        [program, "-X", "importtime", *arguments, *options], cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    configuration, _, following = completed.stdout.partition("\n")
    assert configuration.startswith(f"Configuration: {task.config_path}, then {REPO / 'config.yaml'}, then the command line (--model_name {MODEL} ")
    assert following.startswith(f"This configuration was already computed (seed: 0, model: {MODEL}).\n\nTest set: 3 examples\n    accuracy  0.5000\nResults: ")
    imported = {line.split("|")[-1].strip().split(".")[0] for line in completed.stderr.splitlines() if line.startswith("import time:")}
    assert "yaml" in imported and not imported & {"torch", "transformers", "datasets", "numpy", "tqdm"}


def test_arguments_of_a_run_are_read_once(parse, monkeypatch):
    """A script reads its arguments before it loads what trains: the training is given them, and does not read others."""
    parse("cas-pos")
    read = []
    parse_args = script_arguments.parse_args
    monkeypatch.setattr(script_arguments, "parse_args", lambda: read.append(parse_args()) or read[-1])

    script_arguments.stop_if_already_computed()
    assert len(read) == 1
    # Without a seed, each reading draws one: the run has to have the first one
    assert script_arguments.arguments_of_the_run() is read[0] and len(read) == 1
    # A script that did not read its arguments first: the training reads them
    assert script_arguments.arguments_of_the_run() is read[1] and len(read) == 2


def test_argument_that_is_refused_stops_a_script_with_its_message(parse):
    """What reads the arguments for a script: the value that is refused is said, and the script stops. A program that reads them is given the error."""
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-pos", "--seed", "1", "--train_ratio", "2")
    message = str(error.value)
    assert message.startswith("`train_ratio` must be a number above 0 and at most 1, got 2.0: ") and isinstance(error.value, ValueError)
    # The command line of the script is still the one that `parse` gave it
    for read in (script_arguments.stop_if_already_computed, script_arguments.arguments_of_the_run):
        with pytest.raises(SystemExit) as stopped:
            read()
        assert stopped.value.code == message


@pytest.mark.parametrize("line, options, message", [
    ('gradient_accumulation_steps: "2"', [], "`gradient_accumulation_steps` must be a number, got '2': a YAML file reads a number as a text when it is written "
                                             "between quotes, or without a dot as 1e-5, which is written 1.0e-5."),
    ("batch_size: 16.0", [], "`batch_size` must be a whole number, got 16.0: a YAML file writes a whole number without a dot."),
    ("", ["--train_ratio", "2"], "`train_ratio` must be a number above 0 and at most 1, got 2.0: it is the proportion of the training set that the run uses, 0.25 for a quarter of it."),
    ("", ["--devices", "2"], "`--devices 2`: a run uses several GPUs with `--strategy ddp`. Without it, the command that trains, `python -m drbenchmark.train.cli`, gives one GPU to each run."),
])
def test_script_of_a_task_says_what_is_refused_without_the_trace_of_an_error(line, options, message, tmp_path):
    """The script, as the command that trains starts it: what it prints is what is wrong with the value, not the lines of Python that found it."""
    task = Task("cas-pos")
    config = tmp_path / "pos.yaml"
    config.write_text(task.config_path.read_text() + f"\n{line}\n")
    program, *arguments = task.command(MODEL)
    arguments[arguments.index("--config") + 1] = str(config)
    completed = subprocess.run(
        [program, *arguments, "--seed", "0", "--run_dir", f"{tmp_path}/", *options], cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert (completed.stdout, completed.stderr.splitlines()) == ("", [message])


# ---------------------------------------------------------------------------------------------
# The model of a run: what names it, where it is read, and its name on the HuggingFace Hub
# ---------------------------------------------------------------------------------------------

def test_model_of_the_hub_is_read_from_the_hub_without_a_copy(parse):
    args = parse("cas-pos", "--offline", "False")
    assert (args.model, args.model_name, args.hub_model_name) == (MODEL, MODEL, MODEL)


def test_copy_of_a_model_of_the_hub_is_read_when_there_is_one(parse, stores):
    """With or without the network: the copy is under the name of the model, `models/pretrained/<organisation>/<model>/`."""
    copy = stores / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    copy.mkdir(parents=True)
    # A directory without a model is not a copy: with the network, the model is read from the Hub
    args = parse("cas-pos", "--offline", "False")
    assert (args.model, args.model_name, args.hub_model_name) == (MODEL, MODEL, MODEL)
    (copy / "config.json").write_text("{}")
    for offline in ("True", "False"):
        args = parse("cas-pos", "--offline", offline)
        assert (args.model, args.model_name, args.hub_model_name) == (MODEL, str(copy), MODEL), offline


def test_hub_model_in_offline_mode(parse, stores):
    """Without the network, the model is read where its copy is saved: a run says so when it is not there."""
    args = parse("cas-pos", "--offline", "True")
    assert args.offline is True
    assert args.model_name == str(stores / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB")
    assert (args.model, args.hub_model_name) == (MODEL, MODEL)
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_model_given_by_a_path_has_no_name_on_the_hub(parse, tmp_path):
    args = parse("cas-pos", model=str(tmp_path))
    assert (args.model, args.model_name, args.hub_model_name) == (str(tmp_path), str(tmp_path), None)
    # A path relative to the root of the repository
    assert parse("cas-pos", model="assets").hub_model_name is None
    # A directory that has the name that the earlier versions gave to the copy of a model
    (tmp_path / "dr-bert_drbert-7gb").mkdir()
    assert parse("cas-pos", model="dr-bert_drbert-7gb", cwd=tmp_path).hub_model_name is None


def test_copy_of_a_model_given_by_its_path_is_this_model(parse, stores):
    """The copy that `drbenchmark.model.cli download` saved says which model it is: its runs are the ones of this model."""
    copy = stores / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    copy.mkdir(parents=True)
    (copy / "model.json").write_text('{"name": "Dr-BERT/DrBERT-7GB", "revision": null}')
    by_its_name = parse("cas-pos", "--seed", "1")
    by_its_path = parse("cas-pos", "--seed", "1", model=str(copy))
    assert (by_its_path.model, by_its_path.model_name, by_its_path.hub_model_name) == (MODEL, str(copy), MODEL)
    assert but(by_its_path, "config") == but(by_its_name, "config")
    # A directory without this file is only a directory
    (copy / "model.json").unlink()
    assert parse("cas-pos", "--seed", "1", model=str(copy)).hub_model_name is None


def test_run_has_the_same_name_with_and_without_the_network(parse, stores):
    """What a run computes does not depend on where its model is read: it is not computed twice."""
    online = parse("cas-pos", "--seed", "1", "--offline", "False")
    offline = parse("cas-pos", "--seed", "1", "--offline", "True")
    assert online.model_name != offline.model_name and online.offline != offline.offline
    assert run_module.create_run_name(online) == run_module.create_run_name(offline)
    assert run_module.get_run_path(online) == run_module.get_run_path(offline)

    # Once it was computed with the network, it is not computed again without it
    os.makedirs(os.path.dirname(run_module.get_run_path(online)))
    open(run_module.get_run_path(online), "w").close()
    with pytest.raises(SystemExit) as exit_info:
        parse("cas-pos", "--seed", "1", "--offline", "True")
    assert exit_info.value.code == 0


def test_where_the_files_are_is_not_part_of_the_name_of_the_run(parse, tmp_path):
    reference = parse("cas-pos", "--seed", "1")
    name = run_module.create_run_name(reference)
    elsewhere = parse("cas-pos", "--seed", "1", "--run_dir", f"{tmp_path}/runs", "--output_dir", f"{tmp_path}/models", "--data_dir", f"{tmp_path}/data")
    assert (elsewhere.run_dir, elsewhere.output_dir, elsewhere.data_dir) != (reference.run_dir, reference.output_dir, reference.data_dir)
    assert run_module.create_run_name(elsewhere) == name
    assert run_module.get_run_path(elsewhere) == str(tmp_path / "runs" / f"{name}.json")


def test_name_of_the_model_is_what_is_part_of_the_name_of_the_run(parse):
    """The model is named by `model`: neither where it is read nor its name on the Hub are in the name of the run."""
    args = parse("cas-pos", "--seed", "1")
    name = run_module.create_run_name(args)
    assert {"model", "model_name", "hub_model_name"} <= set(vars(args))

    args.hub_model_name = "another/name"
    args.model_name = "/somewhere/else"
    assert run_module.create_run_name(args) == name
    del args.hub_model_name
    assert run_module.create_run_name(args) == name
    args.model = "another/name"
    assert run_module.create_run_name(args) != name


def test_only_what_a_run_computes_is_in_its_name(parse):
    """The arguments that are not in the name of a run: the ones that say where files are, whether the network is used and what is kept."""
    args = parse("cas-pos", "--seed", "1")
    assert set(run_module.NOT_IN_RUN_NAME) <= set(vars(args))
    name = run_module.create_run_name(args)
    for argument in vars(args):
        changed = dict(vars(args), **{argument: "something else"})
        assert (run_module.create_run_name(changed) == name) == (argument in run_module.NOT_IN_RUN_NAME), argument
    assert sorted(run_module.NOT_IN_RUN_NAME) == [
        "config", "data_dir", "devices", "hub_model_name", "keep_model", "main_metric", "model_name", "offline", "output_dir", "prompt", "prompt_file", "run_dir",
        "selection_metric", "strategy", "test"]


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_arguments_do_not_depend_on_the_starting_directory(task, parse, starting_directories):
    """The script of a task is started from any directory: its run is the same one, and the current directory stays what it is."""
    reference = parse(task, "--seed", "1")
    assert reference.config == task.config_arg

    for description, directory in starting_directories(task).items():
        args = parse(task, "--seed", "1", cwd=directory)
        # The YAML file is the only argument that is kept as it is typed
        assert but(args, "config") == but(reference, "config"), description
        assert run_module.get_run_path(args) == run_module.get_run_path(reference), description
        assert os.path.samefile(os.getcwd(), directory), description


@pytest.mark.parametrize("spelling", ["./yaml/pos.yaml", "scripts/../yaml/pos.yaml", "yaml/../yaml/pos.yaml", "absolute"])
def test_run_is_the_same_however_the_yaml_file_is_given(spelling, parse, monkeypatch):
    """The launchers give `<their directory>/yaml/<file>.yaml`, the command gives the whole path: the run must keep its name.

    A launcher that is next to the script, where the launchers were, gives `<its directory>/../yaml/<file>.yaml`.
    """
    task = Task("cas-pos")
    reference = parse(task, "--seed", "1")

    config = str(task.config_path) if spelling == "absolute" else spelling
    monkeypatch.setattr(sys, "argv", [f"./{task.script_arg}", f"--config={config}", f"--model={MODEL}", "--seed", "1"])
    args = script_arguments.parse_args()
    assert args.config == config
    assert but(args, "config") == but(reference, "config")
    assert run_module.create_run_name(args) == run_module.create_run_name(reference)


def test_command_line_paths_are_relative_to_the_starting_directory(parse, tmp_path):
    """`--data_dir data/` typed from a directory is the directory `data/` which is there."""
    task = Task("cas-pos")
    typed = ("--data_dir", "data/", "--run_dir", "results", "--output_dir", "models/")
    args = parse(task, "--seed", "1", *typed, cwd=tmp_path)
    assert (args.data_dir, args.run_dir, args.output_dir) == (str(tmp_path / "data"), str(tmp_path / "results"), str(tmp_path / "models"))

    # The same directories, typed from the directory of the recipe, give the same arguments
    from_the_recipe = [relative_path(tmp_path / path, task.recipe_dir) for path in ("data", "results", "models")]
    same = parse(task, "--seed", "1", "--data_dir", from_the_recipe[0] + "/", "--run_dir", from_the_recipe[1],
                 "--output_dir", from_the_recipe[2] + "/")
    assert but(same, "config") == but(args, "config")


def test_absolute_paths_are_kept(parse, tmp_path):
    typed = ("--data_dir", "/somewhere/data/", "--run_dir", "/somewhere/runs/", "--output_dir", "/somewhere/models/")
    args = parse("cas-pos", "--seed", "1", *typed, cwd=tmp_path)
    assert (args.data_dir, args.run_dir, args.output_dir) == ("/somewhere/data", "/somewhere/runs", "/somewhere/models")
    assert but(parse("cas-pos", "--seed", "1", *typed), "config") == but(args, "config")


def test_path_of_a_yaml_file_is_read_from_the_directory_of_this_file(parse, tmp_path, monkeypatch):
    """A recipe of one's own may keep its results somewhere else: a path of a YAML file does not depend on the current directory."""
    task = Task("cas-pos")
    recipe = tmp_path / "mine"
    (recipe / "yaml").mkdir(parents=True)
    config = recipe / "yaml" / "pos.yaml"
    config.write_text(task.config_path.read_text() + '\nrun_dir: "../results/"\noutput_dir: "/somewhere/models/"\n')
    global_config = tmp_path / "global" / "config.yaml"
    global_config.parent.mkdir()
    global_config.write_text((REPO / "config.yaml").read_text() + "\ndata_dir: shared/corpora\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(global_config))

    for cwd in (tmp_path, REPO, recipe / "yaml"):
        monkeypatch.chdir(cwd)
        monkeypatch.setattr(sys, "argv", ["pos.py", f"--config={os.path.relpath(config, cwd)}", f"--model={MODEL}", "--seed", "1"])
        args = script_arguments.parse_args()
        assert args.run_dir == str(recipe / "results")
        assert args.output_dir == "/somewhere/models"
        assert args.data_dir == str(tmp_path / "global" / "shared" / "corpora")

    # The command line comes first
    monkeypatch.setattr(sys, "argv", sys.argv + ["--run_dir", "typed", "--data_dir", "typed_too"])
    args = script_arguments.parse_args()
    assert (args.run_dir, args.data_dir) == (str(recipe / "yaml" / "typed"), str(recipe / "yaml" / "typed_too"))


def test_local_model_relative_to_the_starting_directory(parse, tmp_path):
    (tmp_path / "my_model").mkdir()
    args = parse("cas-pos", "--seed", "1", model="my_model", cwd=tmp_path)
    assert (args.model, args.model_name) == (str(tmp_path / "my_model"), str(tmp_path / "my_model"))


@pytest.mark.parametrize("model", ["assets", "assets/"])
def test_local_model_gets_the_same_name_from_every_directory(model, parse, starting_directories):
    """A model of the repository is named from the root of the repository: its runs do not depend on where the repository is."""
    task = Task("cas-pos")
    reference = parse(task, "--seed", "1", model=model)
    assert (reference.model, reference.model_name, reference.hub_model_name) == ("assets", str(REPO.resolve() / "assets"), None)

    for description, directory in starting_directories(task).items():
        typed = relative_path(REPO / "assets", directory) + ("/" if model.endswith("/") else "")
        assert but(parse(task, "--seed", "1", model=typed, cwd=directory), "config") == but(reference, "config"), description
        # A path that does not exist from the starting directory is looked for from the root of the repository
        if directory != REPO:
            assert but(parse(task, "--seed", "1", model=model, cwd=directory), "config") == but(reference, "config"), description


def test_model_of_the_repository_reached_through_a_link_keeps_its_name(parse, tmp_path):
    """The repository may be reached by another path than its real one: a model of it is still named from its root."""
    link = tmp_path / "link_to_the_repository"
    os.symlink(REPO, link)
    args = parse("cas-pos", "--seed", "1", model=str(link / "assets"))
    assert (args.model, args.hub_model_name) == ("assets", None)
    assert run_module.create_run_name(args) == run_module.create_run_name(parse("cas-pos", "--seed", "1", model="assets"))


# ---------------------------------------------------------------------------------------------
# What a run is computed on
# ---------------------------------------------------------------------------------------------

def test_run_uses_one_gpu_unless_it_is_said_otherwise(parse):
    args = parse("cas-pos", "--seed", "1")
    assert (args.devices, args.strategy) == (1, None)
    assert parse("cas-pos", "--seed", "1", "--devices", "CPU").devices == "cpu"
    shared = parse("cas-pos", "--seed", "1", "--devices", "2", "--strategy", "ddp")
    assert (shared.devices, shared.strategy) == (2, "ddp")
    # The same run on every machine: what it is computed on is not part of its name
    assert run_module.create_run_name(shared) == run_module.create_run_name(args) == run_module.create_run_name(parse("cas-pos", "--seed", "1", "--devices", "cpu"))


@pytest.mark.parametrize("options, expected", [
    (["--devices", "2"], "`--devices 2`: a run uses several GPUs with `--strategy ddp`. Without it, the command that trains, "
                         "`python -m drbenchmark.train.cli`, gives one GPU to each run."),
    (["--strategy", "ddp"], "`--strategy ddp` shares a run between several GPUs: give their number, `--devices 2` for instance."),
    (["--devices", "cpu", "--strategy", "ddp"], "`--strategy ddp` shares a run between several GPUs: give their number, `--devices 2` for instance."),
    (["--devices", "3", "--strategy", "ddp"], "The batch size of the run, 16, cannot be divided between 3 GPUs: each of them reads the same number of examples of a batch."),
])
def test_devices_that_a_run_cannot_use_are_refused(options, expected, parse):
    with pytest.raises(ValueError) as error:
        parse("cas-pos", "--seed", "1", *options)
    assert str(error.value) == expected
    # The batch size that is given is the one that is shared
    assert parse("cas-pos", "--seed", "1", "--devices", "3", "--strategy", "ddp", "--batch_size", "12").devices == 3


@pytest.mark.parametrize("value", ["0", "-1", "gpu", "1.5", "true"])
def test_devices_are_the_cpu_or_a_number_of_gpus(value, parse, capsys):
    with pytest.raises(SystemExit) as stopped:
        parse("cas-pos", "--devices", value)
    assert stopped.value.code == 2 and f"expected cpu or a number of GPUs, got '{value}'" in capsys.readouterr().err


def test_devices_of_a_yaml_file(parse, tmp_path, monkeypatch):
    """`devices: cpu` in `config.yaml`: every run of a machine that must not use its GPU."""
    config = tmp_path / "config.yaml"
    config.write_text((REPO / "config.yaml").read_text() + "\ndevices: cpu\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    assert parse("cas-pos", "--seed", "1").devices == "cpu"
    config.write_text((REPO / "config.yaml").read_text() + "\ndevices: 0\n")
    with pytest.raises(ValueError, match="`devices`: expected cpu or a number of GPUs, got '0'"):
        parse("cas-pos", "--seed", "1")


@pytest.mark.parametrize("visible, devices, expected", [
    # One GPU for a run, the first one that is visible: without this, several GPUs share each batch and make it bigger
    (None, [], "0"), ("0,1,2", [], "0"), ("2, 3", [], "2"), ("GPU-8d3f,GPU-91aa", ["--devices", "1"], "GPU-8d3f"), ("", [], ""),
    # No GPU at all
    (None, ["--devices", "cpu"], ""), ("0,1", ["--devices", "cpu"], ""),
    # A run that is shared between several GPUs evaluates and writes on one of them: its processes get the other ones
    ("4,5", ["--devices", "2", "--strategy", "ddp"], "4"),
])
def test_run_chooses_its_devices_before_the_libraries_look_for_them(visible, devices, expected, parse, monkeypatch):
    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER, raising=False)
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    parse("cas-pos", "--seed", "1", *devices)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == expected
    # What was visible is kept for the processes of a distributed training
    assert script_arguments.visible_devices() == visible


def test_process_of_a_distributed_training_keeps_its_gpus(parse, monkeypatch, tmp_path):
    """It is started with the GPUs of the training, and its run is the one that started it: computed or not."""
    monkeypatch.setenv(script_arguments.DISTRIBUTED_WORKER, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    options = ("--seed", "1", "--devices", "2", "--strategy", "ddp", "--run_dir", str(tmp_path))
    args = parse("cas-pos", *options)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5"
    # The results of an earlier run do not stop it: the run that starts the processes looked for them
    open(run_module.get_run_path(args), "w").close()
    assert parse("cas-pos", *options).seed == 1
    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER)
    with pytest.raises(SystemExit):
        parse("cas-pos", *options)


def test_arguments_of_a_run_are_read_without_doing_anything(parse, monkeypatch, tmp_path):
    """The command that writes the jobs of a cluster reads the arguments of each run: nothing is drawn, set or looked for."""
    task = Task("cas-pos")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    argv = [f"--config={task.config_path}", f"--model={MODEL}", "--offline", "true", "--run_dir", str(tmp_path)]
    args = script_arguments.read_arguments(argv)
    assert isinstance(args, dict) and args["seed"] is None and args["task"] == "cas-pos"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ and "HF_HUB_OFFLINE" not in os.environ

    # The results of a run that is computed are where the script of the run looks for them
    with_seed = script_arguments.read_arguments(argv + ["--seed", "1"])
    open(run_module.get_run_path(with_seed), "w").close()
    assert script_arguments.read_arguments(argv + ["--seed", "1"]) == with_seed
    monkeypatch.setattr(sys, "argv", [task.script, *argv, "--seed", "1"])
    with pytest.raises(SystemExit):
        script_arguments.parse_args()


def test_train_ratio_and_max_train_samples_are_exclusive(parse):
    with pytest.raises(ValueError):
        parse("cas-pos", "--train_ratio", "0.5", "--max_train_samples", "10")
    assert parse("cas-pos", "--max_train_samples", "10").max_train_samples == 10


@pytest.mark.parametrize("option, value, message", [
    ("--max_train_samples", "0", "`max_train_samples` must be a whole number, at least 1, got 0: it is the number of examples that the run keeps of a split. Every example is used without it."),
    ("--max_train_samples", "-1", "`max_train_samples` must be a whole number, at least 1, got -1: "),
    ("--max_val_samples", "0", "`max_val_samples` must be a whole number, at least 1, got 0: "),
    ("--max_val_samples", "-1", "`max_val_samples` must be a whole number, at least 1, got -1: "),
    ("--max_test_samples", "0", "`max_test_samples` must be a whole number, at least 1, got 0: "),
    ("--max_test_samples", "-1", "`max_test_samples` must be a whole number, at least 1, got -1: "),
    ("--train_ratio", "0", "`train_ratio` must be a number above 0 and at most 1, got 0.0: it is the proportion of the training set that the run uses, 0.25 for a quarter of it."),
    ("--train_ratio", "1.5", "`train_ratio` must be a number above 0 and at most 1, got 1.5: "),
    # A percentage, as the help of the option said for a long time
    ("--train_ratio", "50", "`train_ratio` must be a number above 0 and at most 1, got 50.0: "),
    ("--train_ratio", "-0.5", "`train_ratio` must be a number above 0 and at most 1, got -0.5: "),
    ("--train_ratio", "nan", "`train_ratio` must be a number above 0 and at most 1, got nan: "),
])
def test_examples_that_no_run_can_use_are_refused(option, value, message, parse):
    """When the arguments are read: before the libraries are loaded, a model is trained or a job is submitted.

    A number of examples below 1 gave an empty split, or the whole one for 0: the run failed after its
    training, or computed under another name what the run without the option computes.
    """
    with pytest.raises(ValueError) as error:
        parse("cas-pos", "--seed", "1", option, value)
    assert str(error.value).startswith(message)


def test_examples_that_a_run_can_use_are_accepted(parse):
    """One example, or more examples than any split has: the size of a split is not known when the arguments are read."""
    args = parse("cas-pos", "--seed", "1", "--max_train_samples", "1", "--max_val_samples", "1", "--max_test_samples", "1000000")
    assert (args.max_train_samples, args.max_val_samples, args.max_test_samples, args.train_ratio) == (1, 1, 1000000, 1.0)
    assert parse("cas-pos", "--seed", "1", "--train_ratio", "1").train_ratio == 1.0
    assert parse("cas-pos", "--seed", "1", "--train_ratio", "0.001").train_ratio == 0.001
    # Without the options, the arguments of a run are what they were: its name does not change
    args = parse("cas-pos", "--seed", "1")
    assert (args.max_train_samples, args.max_val_samples, args.max_test_samples, args.train_ratio) == (None, None, None, 1.0)


@pytest.mark.parametrize("line, message", [
    ("max_test_samples: 0", "`max_test_samples` must be a whole number, at least 1, got 0: "),
    ("train_ratio: 25", "`train_ratio` must be a number above 0 and at most 1, got 25: "),
    # What is not a number: a text, which `1e3` and `5e-1` are for YAML, and true, which Python takes for 1
    ('train_ratio: "0.5"', "`train_ratio` must be a number above 0 and at most 1, got '0.5': "),
    ("train_ratio: 5e-1", "`train_ratio` must be a number above 0 and at most 1, got '5e-1': "),
    ("train_ratio: true", "`train_ratio` must be a number above 0 and at most 1, got True: "),
    ('max_train_samples: "10"', "`max_train_samples` must be a whole number, at least 1, got '10': "),
    ("max_train_samples: 1e3", "`max_train_samples` must be a whole number, at least 1, got '1e3': "),
    ("max_val_samples: true", "`max_val_samples` must be a whole number, at least 1, got True: "),
    # A number of examples that is not a whole one: it stopped the run once its model was loaded, on the corpora that have more examples
    ("max_train_samples: 10.0", "`max_train_samples` must be a whole number, at least 1, got 10.0: "),
    ("max_test_samples: 100000.5", "`max_test_samples` must be a whole number, at least 1, got 100000.5: "),
])
def test_examples_of_a_yaml_file_are_checked_too(line, message, parse, tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text((REPO / "config.yaml").read_text() + f"\n{line}\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    with pytest.raises(ValueError) as error:
        parse("cas-pos", "--seed", "1")
    assert str(error.value).startswith(message)


@pytest.mark.parametrize("line", ["", "train_ratio:\n", "train_ratio: null\n"])
def test_run_of_a_yaml_file_without_a_proportion_uses_the_whole_training_set(line, stores, tmp_path):
    """The YAML file of a recipe of one's own, without `train_ratio` or with an empty one: the run of `train_ratio: 1.0`, and not an error of Python once its corpus is read."""
    task = Task("cas-pos")
    written = task.config_path.read_text()
    assert written.count("train_ratio: 1.0\n") == 1
    config = tmp_path / "pos.yaml"
    config.write_text(written.replace("train_ratio: 1.0\n", line))
    assert yaml.safe_load(config.read_text()).get("train_ratio") is None

    def read(path, *options):
        return script_arguments.read_arguments([f"--config={path}", "--model_name", MODEL, "--seed", "1", *options])

    args, expected = read(config), read(task.config_path)
    assert args["train_ratio"] == 1.0 and but(argparse.Namespace(**args), "config") == but(argparse.Namespace(**expected), "config")
    assert run_module.create_run_name(args) == run_module.create_run_name(expected)
    # A proportion of the command line is the one of the run, and a number of examples is not refused for a proportion that is not there
    assert read(config, "--train_ratio", "0.5")["train_ratio"] == 0.5
    assert read(config, "--max_train_samples", "4")["max_train_samples"] == 4


# ---------------------------------------------------------------------------------------------
# The earlier name of the proportion of the training set: `fewshot`, for `train_ratio`
# ---------------------------------------------------------------------------------------------

OPTION_SAID = "`--fewshot` is now named `--train_ratio`: it is still read under its earlier name."


@pytest.fixture
def said(monkeypatch, capsys):
    """The lines that were written about the earlier name of an option since the last call: a command writes each of them once."""
    monkeypatch.setattr(script_arguments, "_SAID", set())

    def lines():
        return capsys.readouterr().err.splitlines()

    return lines


def test_name_of_a_run_does_not_change_with_the_name_of_the_proportion():
    """A run is named with the name that the option had: the runs that were computed before are found, and not computed again.

    The two names are the ones that the code gave before the option was renamed.
    """
    arguments = {"task": "cas-pos", "seed": 0, "epochs": 3}
    for ratio, name in ((1.0, "DrBenchmark-cas-pos-261a37e7dc0e846f"), (0.25, "DrBenchmark-cas-pos-f97482199e3d9dba")):
        assert run_module.create_run_name({**arguments, "train_ratio": ratio}) == name
        # The arguments that the results of an earlier run have: the tool that moves the earlier layout names a run from them
        assert run_module.create_run_name({**arguments, "fewshot": ratio}) == name
        assert run_module.create_run_name(argparse.Namespace(**arguments, train_ratio=ratio)) == name
    assert run_module.EARLIER_NAMES == {"train_ratio": "fewshot"} and script_arguments.RENAMED == {"fewshot": "train_ratio"}
    # What the results of a run have, under one name or the other
    assert run_module.written({"train_ratio": 0.5}, "train_ratio") == run_module.written({"fewshot": 0.5}, "train_ratio") == 0.5
    assert run_module.written({"train_ratio": 0.5, "fewshot": None}, "train_ratio") == 0.5
    assert run_module.written({"epochs": 3}, "train_ratio") is None and run_module.written({"epochs": 3}, "epochs") == 3


def test_proportion_is_still_read_under_its_earlier_name(parse, said):
    """`--fewshot 0.5` is `--train_ratio 0.5`: the same arguments, and so the same run, with a line that says the name of today."""
    expected = parse("cas-pos", "--seed", "1", "--train_ratio", "0.5")
    assert said() == []
    args = parse("cas-pos", "--seed", "1", "--fewshot", "0.5")
    assert said() == [OPTION_SAID]
    assert vars(args) == vars(expected) and args.train_ratio == 0.5 and not hasattr(args, "fewshot")
    assert run_module.create_run_name(args) == run_module.create_run_name(expected)
    assert run_module.create_run_name(args) != run_module.create_run_name(parse("cas-pos", "--seed", "1"))
    # The line is written once by a command, whatever the number of runs whose arguments it reads
    assert parse("cas-pos", "--seed", "2", "--fewshot", "0.5").train_ratio == 0.5
    assert said() == []
    # What the option refuses is refused under its earlier name, with the name of today
    with pytest.raises(ValueError, match="`train_ratio` must be a number above 0 and at most 1, got 2.0: "):
        parse("cas-pos", "--seed", "1", "--fewshot", "2")
    with pytest.raises(ValueError, match="Cannot use `max_train_samples` and `train_ratio` at the same time"):
        parse("cas-pos", "--seed", "1", "--fewshot", "0.5", "--max_train_samples", "10")


def test_processes_of_a_distributed_training_do_not_say_the_earlier_name_again(parse, said, monkeypatch):
    """They are started with the command line of their run, which said it: one line, and not one for each GPU."""
    monkeypatch.setenv(script_arguments.DISTRIBUTED_WORKER, "1")
    assert parse("cas-pos", "--seed", "1", "--fewshot", "0.5").train_ratio == 0.5
    assert said() == []
    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER)
    assert parse("cas-pos", "--seed", "1", "--fewshot", "0.5").train_ratio == 0.5
    assert said() == [OPTION_SAID]


def test_earlier_name_of_the_proportion_is_read_in_a_yaml_file(stores, tmp_path, monkeypatch, said):
    """In the YAML file of a recipe of one's own, and in `config.yaml`: the line names the file."""
    task = Task("cas-pos")
    config = tmp_path / "pos.yaml"
    config.write_text(task.config_path.read_text().replace("train_ratio: 1.0\n", "fewshot: 0.5\n"))
    assert yaml.safe_load(config.read_text())["fewshot"] == 0.5 and "train_ratio" not in yaml.safe_load(config.read_text())

    def read(path, *options):
        return script_arguments.read_arguments([f"--config={path}", "--model_name", MODEL, "--seed", "1", *options])

    expected = read(task.config_path, "--train_ratio", "0.5")
    assert said() == []
    args = read(config)
    assert said() == [f"`fewshot`, in {config}, is now named `train_ratio`: it is still read under its earlier name."]
    assert args["train_ratio"] == 0.5 and "fewshot" not in args
    assert but(argparse.Namespace(**args), "config") == but(argparse.Namespace(**expected), "config")
    assert run_module.create_run_name(args) == run_module.create_run_name(expected)
    # The command line takes the place of the value of a file, under one name or the other
    assert read(config, "--train_ratio", "0.25")["train_ratio"] == 0.25
    assert read(config, "--fewshot", "0.25")["train_ratio"] == 0.25
    assert read(task.config_path, "--fewshot", "0.25")["train_ratio"] == 0.25
    assert said() == [OPTION_SAID]
    # An earlier name without a value gives none: the run of the whole training set, as before
    config.write_text(task.config_path.read_text().replace("train_ratio: 1.0\n", "fewshot:\n"))
    args, whole = read(config), read(task.config_path)
    assert args["train_ratio"] == 1.0 and "fewshot" not in args and said() == []
    assert run_module.create_run_name(args) == run_module.create_run_name(whole)

    # `config.yaml` gives its values to every task: the earlier name is read there too
    of_the_repository = tmp_path / "config.yaml"
    of_the_repository.write_text((REPO / "config.yaml").read_text() + "\nfewshot: 0.75\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(of_the_repository))
    assert read(task.config_path)["train_ratio"] == 0.75
    assert said() == [f"`fewshot`, in {of_the_repository}, is now named `train_ratio`: it is still read under its earlier name."]
    assert read(task.config_path, "--train_ratio", "0.25")["train_ratio"] == 0.25


def test_proportion_that_is_given_under_both_names_is_refused(parse, stores, tmp_path, said):
    """In one place, nothing says which value is meant: the earlier name and the name of today are two places only when a file and the command line give them."""
    with pytest.raises(ValueError) as error:
        parse("cas-pos", "--seed", "1", "--fewshot", "0.5", "--train_ratio", "0.25")
    assert str(error.value) == "`--fewshot` is the earlier name of `--train_ratio`: both are given, keep `--train_ratio`."
    assert isinstance(error.value, script_arguments.Refused)
    # The same value twice is refused too: one of the two lines is to remove
    task = Task("cas-pos")
    config = tmp_path / "pos.yaml"
    config.write_text(task.config_path.read_text().rstrip("\n") + "\nfewshot: 1.0\n")
    with pytest.raises(ValueError) as error:
        script_arguments.read_arguments([f"--config={config}", "--model_name", MODEL, "--seed", "1"])
    assert str(error.value) == f"`fewshot`, in {config}, is the earlier name of `train_ratio`: both are given, keep `train_ratio`."
    # Nothing is said of a name that is refused
    assert said() == []


# ---------------------------------------------------------------------------------------------
# The method of a run: what it does with its model
# ---------------------------------------------------------------------------------------------

def test_run_has_a_method_of_the_architecture_of_its_model(parse, tmp_path, monkeypatch):
    """An encoder is fine-tuned with all its weights: it is the method of a run that names none, and the only one of an encoder."""
    args = parse("cas-pos", "--seed", "1")
    assert args.method == "full_finetuning"
    named = parse("cas-pos", "--seed", "1", "--method", "full_finetuning")
    assert vars(named) == vars(args) and run_module.create_run_name(named) == run_module.create_run_name(args)
    # What is not a method of the architecture of the model is refused when the arguments are read, before anything is loaded
    with pytest.raises(ValueError) as error:
        parse("cas-pos", "--seed", "1", "--method", "zero_shot")
    assert str(error.value) == f"`zero_shot` is not a method of {MODEL}, which is an encoder: the methods of an encoder are full_finetuning."
    assert isinstance(error.value, script_arguments.Refused)
    # An encoder is asked nothing: it has no prompt
    assert (args.architecture, args.prompt, args.prompt_file, args.prompt_digest) == ("encoder", None, None, None)
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--prompt", "default")
    assert str(error.value) == f"`--prompt default`: a prompt is what a decoder is asked, and {MODEL} is an encoder."


@pytest.fixture
def models_file(tmp_path, monkeypatch):
    """A file of the models that has an encoder and a decoder."""
    models = tmp_path / "models.yaml"
    models.write_text(f"encoders:\n  Reader: {MODEL}\ndecoders:\n  Writer: writer/model\n")
    monkeypatch.setattr(paths, "MODELS_FILE", str(models))
    return models


def test_run_of_a_decoder_answers_without_training(parse, models_file):
    """The architecture of a model is the one of its part of the file of the models: a decoder is not trained, unless another method is named."""
    assert parse("cas-cls", "--seed", "1", model="reader").method == "full_finetuning"
    args = parse("cas-cls", "--seed", "1", model="Writer")
    assert (args.model, args.architecture, args.method) == ("writer/model", "decoder", "zero_shot")
    named = parse("cas-cls", "--seed", "1", "--method", "zero_shot", "--architecture", "decoder", "--prompt", "default", model="writer")
    assert vars(named) == vars(args) and run_module.create_run_name(named) == run_module.create_run_name(args)
    # It has the prompt of its task, the first one of its file, which is named with what it has
    assert (args.prompt, args.prompt_file, len(args.prompt_digest)) == ("default", str(RECIPES / "cas" / "prompts" / "cls.yaml"), 16)
    # Nothing of a training: neither its hyper-parameters, nor the examples that it reads
    for name in script_arguments.NOT_USED_WITHOUT_TRAINING:
        assert getattr(args, name) is None, name
    assert script_arguments.NOT_USED_WITHOUT_TRAINING == (
        "epochs", "batch_size", "learning_rate", "weight_decay", "gradient_accumulation_steps", "max_position_embeddings", "train_ratio",
        "max_train_samples", "max_val_samples")
    given = parse("cas-cls", "--seed", "1", "--epochs", "3", "--batch_size", "2", "--learning_rate", "0.1", "--max_train_samples", "4", model="Writer")
    assert vars(given) == vars(args)
    # The examples of the test set are the ones that it answers
    assert parse("cas-cls", "--seed", "1", "--max_test_samples", "4", model="Writer").max_test_samples == 4

    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--method", "distillation", model="Writer")
    assert str(error.value) == (
        "`distillation` is not a method of writer/model, which is a decoder: the methods of a decoder are zero_shot, one_shot, few_shot, full_finetuning, lora, qlora, dora.")
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--devices", "2", "--strategy", "ddp", model="Writer")
    assert str(error.value) == "`--strategy ddp` shares a training between several GPUs: a `zero_shot` run trains nothing."
    with pytest.raises(script_arguments.Refused, match="^`--devices 2`: a run uses several GPUs with `--strategy ddp`."):
        parse("cas-cls", "--seed", "1", "--devices", "2", model="Writer")


def test_decoder_is_shown_examples_of_the_training_set(parse, models_file, tmp_path):
    """`one_shot` shows one example to the model before each example of the test set, and `few_shot` the number of `--shots`: this number names the method of a run that names none."""
    zero = parse("cas-cls", "--seed", "1", model="Writer")
    assert (zero.method, zero.shots) == ("zero_shot", None)
    assert vars(parse("cas-cls", "--seed", "1", "--shots", "0", model="Writer")) == vars(zero)
    one = parse("cas-cls", "--seed", "1", "--method", "one_shot", model="Writer")
    assert (one.method, one.shots) == ("one_shot", 1)
    assert vars(parse("cas-cls", "--seed", "1", "--shots", "1", model="Writer")) == vars(one) == vars(parse("cas-cls", "--seed", "1", "--method", "one_shot", "--shots", "1", model="Writer"))
    few = parse("cas-cls", "--seed", "1", "--method", "few_shot", model="Writer")
    assert (few.method, few.shots) == ("few_shot", 5)
    assert vars(parse("cas-cls", "--seed", "1", "--shots", "5", model="Writer")) == vars(few)
    three = parse("cas-cls", "--seed", "1", "--shots", "3", model="Writer")
    assert (three.method, three.shots) == ("few_shot", 3) and vars(parse("cas-cls", "--seed", "1", "--method", "few_shot", "--shots", "3", model="Writer")) == vars(three)
    # Each of them is another run, which has no value of a training either
    names = [run_module.create_run_name(args) for args in (zero, one, three, few)]
    assert len(set(names)) == 4
    assert all(getattr(args, name) is None for args in (one, three, few) for name in script_arguments.NOT_USED_WITHOUT_TRAINING)
    # Another seed shows other examples: it is another run
    assert run_module.create_run_name(parse("cas-cls", "--seed", "2", "--shots", "3", model="Writer")) != run_module.create_run_name(three)
    # The same prompt as the run that shows no example
    assert {args.prompt_digest for args in (zero, one, three, few)} == {zero.prompt_digest}

    for options, said in (
        (("--method", "few_shot", "--shots", "1"), "`--shots 1`: a `few_shot` run shows at least 2 examples. `one_shot` shows one, and `zero_shot` none."),
        (("--method", "one_shot", "--shots", "3"), "`--shots 3`: a `one_shot` run shows one example. `few_shot` shows several, and `zero_shot` none."),
        (("--method", "zero_shot", "--shots", "3"), "`--shots 3`: a `zero_shot` run shows no example of the training set to its model: `one_shot` shows one, and `few_shot` several."),
        (("--shots", "-1"), "`--shots -1`: a `few_shot` run shows at least 2 examples. `one_shot` shows one, and `zero_shot` none."),
    ):
        with pytest.raises(script_arguments.Refused) as error:
            parse("cas-cls", "--seed", "1", *options, model="Writer")
        assert str(error.value) == said
    # An encoder is trained with the examples of the training set: it is not shown some
    assert parse("cas-cls", "--seed", "1").shots is None
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--shots", "3")
    assert str(error.value) == "`--shots 3`: a `full_finetuning` run shows no example of the training set to its model: a decoder is shown some by `one_shot` and `few_shot`."
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--method", "few_shot")
    assert str(error.value) == f"`few_shot` is not a method of {MODEL}, which is an encoder: the methods of an encoder are full_finetuning."

    # A YAML file gives a number as it reads one
    config = tmp_path / "yaml" / "cls.yaml"
    config.parent.mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "cls.yaml").write_text("only:\n  user: '{{ text }}'\n")
    config.write_text("task: mine-cls\ndataset: Some/Dataset\nmodel_name: writer/model\nshots: 4\n")
    assert [script_arguments.read_arguments([f"--config={config}", "--seed", "1"])[name] for name in ("method", "shots")] == ["few_shot", 4]
    config.write_text("task: mine-cls\ndataset: Some/Dataset\nmodel_name: writer/model\nshots: '4'\n")
    with pytest.raises(script_arguments.Refused, match="^`shots` must be a number, got '4': "):
        script_arguments.read_arguments([f"--config={config}", "--seed", "1"])
    config.write_text("task: mine-cls\ndataset: Some/Dataset\nmodel_name: writer/model\nshots: 4.0\n")
    with pytest.raises(script_arguments.Refused, match="^`shots` must be a whole number, got 4.0: "):
        script_arguments.read_arguments([f"--config={config}", "--seed", "1"])


def test_examples_that_a_decoder_is_shown_are_chosen_as_the_run_says(parse, models_file, tmp_path):
    """`--shot_selection`: with the seed of the run, so that the classes are balanced, or the closest ones for an encoder. The run that draws them is the run that it was."""
    def few(*options):
        return parse("cas-cls", "--seed", "1", "--shots", "3", *options, model="Writer")

    drawn = few()
    assert (drawn.shot_selection, drawn.shot_encoder) == (None, None)
    # The run that says how its examples are drawn is the run that says nothing: the name of no run changes
    assert vars(few("--shot_selection", "random")) == vars(drawn)
    balanced = few("--shot_selection", "balanced")
    assert (balanced.shot_selection, balanced.shot_encoder) == ("balanced", None) and but(balanced, "shot_selection") == but(drawn, "shot_selection")
    semantic = few("--shot_selection", "semantic")
    assert (semantic.shot_selection, semantic.shot_encoder) == ("semantic", "Dr-BERT/DrBERT-7GB")
    assert but(semantic, "shot_selection", "shot_encoder") == but(drawn, "shot_selection", "shot_encoder")
    # The encoder is named as the model of a run is: by its short name of the file of the models, whatever its case, or by its own name
    assert vars(few("--shot_selection", "semantic", "--shot_encoder", "reader")) == vars(semantic)
    other = few("--shot_selection", "semantic", "--shot_encoder", "almanach/camembert-base")
    assert other.shot_encoder == "almanach/camembert-base"
    # Each choice is another run, and so is another encoder
    assert len({run_module.create_run_name(args) for args in (drawn, balanced, semantic, other)}) == 4
    # One example is the closest one for an encoder, and balances nothing
    one = parse("cas-cls", "--seed", "1", "--method", "one_shot", "--shot_selection", "semantic", model="Writer")
    assert (one.shots, one.shot_selection, one.shot_encoder) == (1, "semantic", MODEL)

    for options, said in (
        (("--shots", "3", "--shot_selection", "nearest"), "`nearest` is not a way to choose the examples that a run shows: random, balanced or semantic."),
        (("--shot_selection", "balanced"),
         "`--shot_selection balanced`: a `zero_shot` run shows no example of the training set to its model. `one_shot` shows one, and `few_shot` several."),
        (("--shot_selection", "random"),
         "`--shot_selection random`: a `zero_shot` run shows no example of the training set to its model. `one_shot` shows one, and `few_shot` several."),
        (("--method", "lora", "--shot_selection", "semantic"),
         "`--shot_selection semantic`: a `lora` run shows no example of the training set to its model. `one_shot` shows one, and `few_shot` several."),
        (("--method", "one_shot", "--shot_selection", "balanced"),
         "`--shot_selection balanced`: a `one_shot` run shows one example, which balances nothing. `few_shot` shows several."),
        (("--shots", "3", "--shot_encoder", "reader"),
         "`--shot_encoder reader`: an encoder says which examples are the closest to an example, for `--shot_selection semantic`. This run does not choose its examples in this way."),
        (("--shots", "3", "--shot_selection", "balanced", "--shot_encoder", "reader"),
         "`--shot_encoder reader`: an encoder says which examples are the closest to an example, for `--shot_selection semantic`. This run does not choose its examples in this way."),
        (("--shots", "3", "--shot_selection", "semantic", "--shot_encoder", "writer"),
         "`shot_encoder`: writer/model is a decoder, in the part `decoders:` of models.yaml. The examples that are the closest to an example are the ones of an encoder."),
    ):
        with pytest.raises(script_arguments.Refused) as error:
            parse("cas-cls", "--seed", "1", *options, model="Writer")
        assert str(error.value) == said
    # An encoder is shown no example
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--shot_selection", "balanced")
    assert str(error.value) == "`--shot_selection balanced`: a `full_finetuning` run shows no example of the training set to its model. `one_shot` shows one, and `few_shot` several."

    # What a YAML file gives to every run is for the runs that can use it: the ones that show several examples, or one for an encoder
    config = tmp_path / "yaml" / "cls.yaml"
    config.parent.mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "cls.yaml").write_text("only:\n  user: '{{ text }}'\n")

    def read(lines, *options):
        config.write_text("task: mine-cls\ndataset: Some/Dataset\nmodel_name: writer/model\n" + lines)
        args = script_arguments.read_arguments([f"--config={config}", "--seed", "1", *options])
        return [args[name] for name in ("method", "shots", "shot_selection", "shot_encoder")]

    assert read("shots: 4\nshot_selection: balanced\n") == ["few_shot", 4, "balanced", None]
    assert read("shots: 4\nshot_selection: random\n") == ["few_shot", 4, None, None]
    assert read("shots: 4\nshot_selection: semantic\n") == ["few_shot", 4, "semantic", MODEL]
    assert read("shots: 4\nshot_selection: semantic\nshot_encoder: Reader\n") == ["few_shot", 4, "semantic", MODEL]
    assert read("shots: 4\nshot_selection: balanced\nshot_encoder: Reader\n") == ["few_shot", 4, "balanced", None]
    assert read("shot_selection: balanced\nshot_encoder: Reader\n") == ["zero_shot", None, None, None]
    assert read("shot_selection: balanced\n", "--method", "one_shot") == ["one_shot", 1, None, None]
    assert read("shot_selection: semantic\n", "--method", "one_shot") == ["one_shot", 1, "semantic", MODEL]
    assert read("shot_selection: semantic\n", "--method", "lora")[2:] == [None, None]
    # The command line takes the place of the file
    assert read("shots: 4\nshot_selection: balanced\n", "--shot_selection", "random") == ["few_shot", 4, None, None]
    # What is no way to choose examples is refused wherever it is written
    with pytest.raises(script_arguments.Refused, match="^`nearest` is not a way to choose the examples that a run shows: "):
        read("shot_selection: nearest\n")


def test_decoder_that_is_trained_has_the_values_of_its_method(parse, models_file, tmp_path, monkeypatch):
    """The YAML file of a task has the hyper-parameters of the fine-tuning of an encoder: a decoder has the ones of its method, unless the command line or `config.yaml` gives others."""
    encoder = parse("cas-cls", "--seed", "1")
    assert (encoder.epochs, encoder.batch_size, encoder.learning_rate, encoder.gradient_accumulation_steps) == (10, 16, 2e-5, 1)
    assert (encoder.lora_r, encoder.lora_alpha, encoder.lora_dropout) == (None, None, None)

    lora = parse("cas-cls", "--seed", "1", "--method", "lora", model="Writer")
    assert (lora.architecture, lora.method, lora.shots) == ("decoder", "lora", None)
    assert (lora.epochs, lora.batch_size, lora.gradient_accumulation_steps, lora.learning_rate, lora.weight_decay) == (3, 4, 4, 2e-4, 0.0)
    assert (lora.lora_r, lora.lora_alpha, lora.lora_dropout) == (16, 32, 0.05)
    # A prompt is read whole, and the training set is the one of the run: a part of it when it is asked
    assert (lora.max_position_embeddings, lora.train_ratio, lora.prompt, len(lora.prompt_digest)) == (None, 1.0, "default", 16)
    assert parse("cas-cls", "--seed", "1", "--method", "lora", "--train_ratio", "0.5", "--max_val_samples", "4", model="Writer").train_ratio == 0.5
    full = parse("cas-cls", "--seed", "1", "--method", "full_finetuning", model="Writer")
    assert (full.epochs, full.batch_size, full.gradient_accumulation_steps, full.learning_rate, full.weight_decay) == (3, 4, 4, 2e-5, 0.0)
    assert (full.lora_r, full.lora_alpha, full.lora_dropout) == (None, None, None)
    qlora = parse("cas-cls", "--seed", "1", "--method", "qlora", model="Writer")
    assert but(qlora, "method") == but(lora, "method")
    # The matrices of `dora` are the ones of `lora`, with the magnitudes that are trained with them: the same values, and another run
    dora = parse("cas-cls", "--seed", "1", "--method", "dora", model="Writer")
    assert dora.method == "dora" and but(dora, "method") == but(lora, "method")
    assert parse("cas-cls", "--seed", "1", "--method", "dora", "--lora_r", "4", "--lora_alpha", "8", "--lora_dropout", "0", model="Writer").lora_r == 4

    # The command line gives other values, to the training and to the small matrices
    given = parse("cas-cls", "--seed", "1", "--method", "lora", "--epochs", "1", "--learning_rate", "0.001", "--batch_size", "2", "--gradient_accumulation_steps", "1",
                  "--weight_decay", "0.1", "--lora_r", "4", "--lora_alpha", "8", "--lora_dropout", "0", model="Writer")
    assert (given.epochs, given.batch_size, given.gradient_accumulation_steps, given.learning_rate, given.weight_decay) == (1, 2, 1, 0.001, 0.1)
    assert (given.lora_r, given.lora_alpha, given.lora_dropout) == (4, 8.0, 0.0)
    # Each of these runs is another run, and none is the run that trains nothing
    names = {run_module.create_run_name(args) for args in (lora, full, qlora, dora, given, parse("cas-cls", "--seed", "1", model="Writer"))}
    assert len(names) == 6 and run_module.create_run_name(parse("cas-cls", "--seed", "1", "--method", "lora", "--lora_r", "8", model="Writer")) not in names

    # `config.yaml` gives values to every run: the ones of a decoder too
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nepochs: 7\nlora_r: 2\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    of_the_file = parse("cas-cls", "--seed", "1", "--method", "lora", model="Writer")
    assert (of_the_file.epochs, of_the_file.lora_r, of_the_file.batch_size, of_the_file.learning_rate) == (7, 2, 4, 2e-4)
    assert parse("cas-cls", "--seed", "1", "--method", "lora", "--epochs", "2", model="Writer").epochs == 2
    # A YAML file gives a number as it reads one: a rank that is written as a text is refused, as the other numbers of a run
    for written, said in (("lora_r: '2'", "`lora_r` must be a number, got '2': "), ("lora_alpha: twice", "`lora_alpha` must be a number, got 'twice': "),
                          ("lora_dropout: '0.1'", "`lora_dropout` must be a number, got '0.1': ")):
        config.write_text(f"offline: True\n{written}\n")
        with pytest.raises(script_arguments.Refused) as error:
            parse("cas-cls", "--seed", "1", "--method", "lora", model="Writer")
        assert str(error.value).startswith(said)


def test_training_of_a_decoder_is_shared_between_gpus(parse, models_file):
    """`--devices N --strategy ddp` shares the training of all the weights of a decoder, or of its small matrices, as the one of an encoder: each GPU reads its part of a batch."""
    alone = parse("cas-cls", "--seed", "1", "--method", "lora", model="Writer")
    for method in ("lora", "full_finetuning", "dora"):
        shared = parse("cas-cls", "--seed", "1", "--method", method, "--devices", "2", "--strategy", "ddp", model="Writer")
        assert (shared.method, shared.devices, shared.strategy, shared.batch_size, shared.gradient_accumulation_steps) == (method, 2, "ddp", 4, 4)
    # It is the same run as on one GPU: what a run is computed on is not part of its name
    shared = parse("cas-cls", "--seed", "1", "--method", "lora", "--devices", "4", "--strategy", "ddp", model="Writer")
    assert run_module.create_run_name(shared) == run_module.create_run_name(alone) and but(shared, "devices", "strategy") == but(alone, "devices", "strategy")

    # The batch of a decoder has 4 examples, unless the run gives another number: each GPU reads the same number of them
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--method", "lora", "--devices", "3", "--strategy", "ddp", model="Writer")
    assert str(error.value) == "The batch size of the run, 4, cannot be divided between 3 GPUs: each of them reads the same number of examples of a batch."
    with pytest.raises(script_arguments.Refused, match="^The batch size of the run, 4, cannot be divided between 8 GPUs: "):
        parse("cas-cls", "--seed", "1", "--method", "full_finetuning", "--devices", "8", "--strategy", "ddp", model="Writer")
    assert parse("cas-cls", "--seed", "1", "--method", "lora", "--devices", "8", "--strategy", "ddp", "--batch_size", "8", model="Writer").devices == 8

    # The weights of 4 bits are loaded on one GPU, where they stay
    assert methods.ON_ONE_GPU == ("qlora",)
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--method", "qlora", "--devices", "2", "--strategy", "ddp", model="Writer")
    assert str(error.value) == ("`--strategy ddp` shares a training between several GPUs: a `qlora` run loads the weights of its model in 4 bits on one GPU, "
                                "and trains it there. `lora` trains the same matrices on several GPUs.")
    assert parse("cas-cls", "--seed", "1", "--method", "qlora", model="Writer").devices == 1
    # As any run, the one of a decoder is not given several GPUs without what shares its training
    with pytest.raises(script_arguments.Refused, match="^`--devices 2`: a run uses several GPUs with `--strategy ddp`."):
        parse("cas-cls", "--seed", "1", "--method", "lora", "--devices", "2", model="Writer")


def test_small_matrices_are_the_ones_of_the_methods_that_train_some(parse, models_file):
    """`--lora_r`, `--lora_alpha` and `--lora_dropout` are values of `lora`, `qlora` and `dora`: another method refuses them, and they refuse what is not a rank or a proportion."""
    for options, said in (
        (("--lora_r", "8"), "`--lora_r 8`: `lora_r` is a value of the small matrices that `lora`, `qlora` and `dora` train, and `zero_shot` trains none."),
        (("--method", "full_finetuning", "--lora_alpha", "8"), "`--lora_alpha 8.0`: `lora_alpha` is a value of the small matrices that `lora`, `qlora` and `dora` train, and `full_finetuning` trains none."),
        (("--method", "few_shot", "--lora_dropout", "0.1"), "`--lora_dropout 0.1`: `lora_dropout` is a value of the small matrices that `lora`, `qlora` and `dora` train, and `few_shot` trains none."),
        (("--method", "lora", "--lora_r", "0"), "`lora_r` must be a whole number, at least 1, got 0: it is the rank of the small matrices that the run trains."),
        (("--method", "qlora", "--lora_alpha", "0"), "`lora_alpha` must be above 0, got 0.0: the small matrices are multiplied by it, divided by their rank."),
        (("--method", "lora", "--lora_dropout", "1"), "`lora_dropout` must be at least 0 and below 1, got 1.0: it is the proportion of the inputs that the training drops."),
        (("--method", "lora", "--shots", "2"), "`--shots 2`: a `lora` run shows no example of the training set to its model: a decoder is shown some by `one_shot` and `few_shot`."),
        (("--method", "dora", "--shots", "2"), "`--shots 2`: a `dora` run shows no example of the training set to its model: a decoder is shown some by `one_shot` and `few_shot`."),
        (("--method", "dora", "--lora_r", "0"), "`lora_r` must be a whole number, at least 1, got 0: it is the rank of the small matrices that the run trains."),
    ):
        with pytest.raises(script_arguments.Refused) as error:
            parse("cas-cls", "--seed", "1", *options, model="Writer")
        assert str(error.value) == said
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--lora_r", "8")
    assert str(error.value) == "`--lora_r 8`: `lora_r` is a value of the small matrices that `lora`, `qlora` and `dora` train, and `full_finetuning` trains none."
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--method", "lora")
    assert str(error.value) == f"`lora` is not a method of {MODEL}, which is an encoder: the methods of an encoder are full_finetuning."


def test_values_of_a_file_are_for_the_runs_that_use_them(parse, models_file, tmp_path, monkeypatch):
    """`config.yaml` gives values to every run: a method, a number of examples, a prompt or the values of small matrices are left by the runs that do not use them.

    With an encoder and a decoder among the models of a command, the file says what the decoders do, and the encoders are fine-tuned as they are.
    """
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nmax_position_embeddings: 512\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    reference = parse("cas-cls", "--seed", "1")

    def given(written, *options, model=MODEL):
        config.write_text("offline: True\nmax_position_embeddings: 512\n" + written)
        return parse("cas-cls", "--seed", "1", *options, model=model)

    file = "architecture: decoder\nmethod: lora\nshots: 3\nprompt: default\nlora_r: 2\nlora_alpha: 4\nlora_dropout: 0.0\n"
    # An encoder of the file of the models is what it was: its run has the same name
    encoder = given(file, model="Reader")
    assert vars(encoder) == vars(reference) and run_module.create_run_name(encoder) == run_module.create_run_name(reference)
    assert (encoder.architecture, encoder.method, encoder.shots, encoder.prompt, encoder.prompt_file, encoder.lora_r) == ("encoder", "full_finetuning", None, None, None, None)
    # A decoder has the method of the file, with its matrices: this method shows no example
    decoder = given(file, model="Writer")
    assert (decoder.architecture, decoder.method, decoder.shots, decoder.prompt) == ("decoder", "lora", None, "default")
    assert (decoder.lora_r, decoder.lora_alpha, decoder.lora_dropout) == (2, 4, 0.0)
    # A model that the file of the models does not have is what `config.yaml` says
    assert (given(file, model="another/model").architecture, given(file, model="another/model").method) == ("decoder", "lora")
    # The method that the command line gives takes the place of the one of the file, and has what it uses of it
    few = given(file, "--method", "few_shot", model="Writer")
    assert (few.method, few.shots, few.lora_r, few.lora_alpha, few.lora_dropout) == ("few_shot", 3, None, None, None)
    assert [given(file, "--method", method, model="Writer").shots for method in ("zero_shot", "one_shot", "full_finetuning", "qlora")] == [None, 1, None, None]

    # Without a method, the number of examples of the file names the one of a decoder, and an encoder leaves it
    assert (given("shots: 3\n", model="Writer").method, given("shots: 3\n", model="Writer").shots) == ("few_shot", 3)
    assert (given("shots: 1\n", model="Writer").method, given("shots: 0\n", model="Writer").method) == ("one_shot", "zero_shot")
    assert vars(given("shots: 3\nmethod: zero_shot\n", model="Reader")) == vars(reference)
    # A method of the encoders is left by a decoder, which has the first one of its own
    assert given("method: zero_shot\n", model="Reader").method == "full_finetuning"

    # What is wrong is refused, wherever it is written: a method or an architecture that is none, a number that the method of the run cannot show
    for written, options, said in (
        ("method: loar\n", (), "`loar` is not a method of writer/model, which is a decoder: the methods of a decoder are zero_shot, one_shot, few_shot, full_finetuning, lora, qlora, dora."),
        ("architecture: seq2seq\n", (), "`seq2seq` is not an architecture: a model is an encoder or a decoder."),
        ("shots: 1\n", ("--method", "few_shot"), "`--shots 1`: a `few_shot` run shows at least 2 examples. `one_shot` shows one, and `zero_shot` none."),
        ("prompt: another\n", (), f"`another` is neither a prompt of {RECIPES / 'cas' / 'prompts' / 'cls.yaml'}, which has `default`, nor a file of prompts."),
        ("method: lora\nlora_r: 0\n", (), "`lora_r` must be a whole number, at least 1, got 0: it is the rank of the small matrices that the run trains."),
    ):
        with pytest.raises(script_arguments.Refused) as error:
            given(written, *options, model="Writer")
        assert str(error.value) == said
    with pytest.raises(script_arguments.Refused) as error:
        given("method: loar\n", model="Reader")
    assert str(error.value) == f"`loar` is not a method of {MODEL}, which is an encoder: the methods of an encoder are full_finetuning."
    # And a run is still refused what its own command line asks for and it cannot use
    for options, said in (
        (("--shots", "3"), "`--shots 3`: a `full_finetuning` run shows no example of the training set to its model: a decoder is shown some by `one_shot` and `few_shot`."),
        (("--prompt", "default"), f"`--prompt default`: a prompt is what a decoder is asked, and {MODEL} is an encoder."),
        (("--lora_r", "8"), "`--lora_r 8`: `lora_r` is a value of the small matrices that `lora`, `qlora` and `dora` train, and `full_finetuning` trains none."),
        (("--method", "lora"), f"`lora` is not a method of {MODEL}, which is an encoder: the methods of an encoder are full_finetuning."),
        (("--architecture", "decoder"), f"{MODEL} is an encoder: it is in the part `encoders:` of models.yaml, and cannot be a decoder."),
    ):
        with pytest.raises(script_arguments.Refused) as error:
            given(file, *options, model="Reader")
        assert str(error.value) == said


def test_architecture_of_a_model_that_the_file_does_not_have_is_given(parse, models_file):
    """A model that the file of the models does not have is an encoder, unless the run says that it is a decoder."""
    assert parse("cas-cls", "--seed", "1", model="another/model").architecture == "encoder"
    assert parse("cas-cls", "--seed", "1", "--architecture", "encoder", model="another/model").method == "full_finetuning"
    args = parse("cas-cls", "--seed", "1", "--architecture", "decoder", model="another/model")
    assert (args.model, args.architecture, args.method, args.prompt) == ("another/model", "decoder", "zero_shot", "default")
    # The two runs of the model are two runs
    assert run_module.create_run_name(args) != run_module.create_run_name(parse("cas-cls", "--seed", "1", model="another/model"))
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--architecture", "decoder", model="Reader")
    assert str(error.value) == f"{MODEL} is an encoder: it is in the part `encoders:` of models.yaml, and cannot be a decoder."
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--architecture", "encoder", model="writer/model")
    assert str(error.value) == "writer/model is a decoder: it is in the part `decoders:` of models.yaml, and cannot be an encoder."
    with pytest.raises(SystemExit):
        parse("cas-cls", "--seed", "1", "--architecture", "seq2seq", model="another/model")


def test_decoder_is_refused_a_task_that_has_no_prompt(parse, models_file, stores, tmp_path):
    """A decoder is asked something for each example: a task without prompts, as one of a recipe of one's own, is refused when the arguments are read, before anything is loaded."""
    (tmp_path / "yaml").mkdir()
    config = tmp_path / "yaml" / "pos.yaml"
    config.write_text(Task("cas-pos").config_path.read_text())
    for options in ((), ("--prompt", "default"), ("--method", "zero_shot"), ("--method", "lora")):
        with pytest.raises(script_arguments.Refused) as error:
            script_arguments.read_arguments([f"--config={config}", "--seed", "1", "--model_name", "Writer", *options])
        assert str(error.value) == (
            f"A decoder has no prompt for this task: {tmp_path / 'prompts' / 'pos.yaml'} is not there. The prompts of a task are written in this "
            "file, which gives each of them a name, then its texts, `user` and `system`.")
    # An encoder needs none
    assert script_arguments.read_arguments([f"--config={config}", "--seed", "1", "--model_name", "Reader"])["method"] == "full_finetuning"
    with pytest.raises(script_arguments.Refused) as error:
        parse("cas-cls", "--seed", "1", "--prompt", "another", model="Writer")
    assert str(error.value) == f"`another` is neither a prompt of {RECIPES / 'cas' / 'prompts' / 'cls.yaml'}, which has `default`, nor a file of prompts."


def test_run_of_a_decoder_is_named_with_what_its_prompt_has(parse, models_file, tmp_path):
    """Another prompt is another run, under any name: a prompt that is given under another name, or from another file, is the same run."""
    args = parse("cas-cls", "--seed", "1", model="Writer")
    name = run_module.create_run_name(args)
    written = (RECIPES / "cas" / "prompts" / "cls.yaml").read_text(encoding="utf-8")
    same, other = tmp_path / "same.yaml", tmp_path / "other.yaml"
    same.write_text(written.replace("default:", "mine:"), encoding="utf-8")
    other.write_text(written.replace("Phrase :", "Texte :"), encoding="utf-8")
    renamed = parse("cas-cls", "--seed", "1", "--prompt", str(same), model="Writer")
    assert (renamed.prompt, renamed.prompt_file, renamed.prompt_digest) == ("mine", str(same), args.prompt_digest) and run_module.create_run_name(renamed) == name
    changed = parse("cas-cls", "--seed", "1", "--prompt", str(other), model="Writer")
    assert changed.prompt == "default" and changed.prompt_digest != args.prompt_digest and run_module.create_run_name(changed) != name
    # The same prompt for the same sentences of another corpus
    assert parse("essai-cls", "--seed", "1", model="Writer").prompt_digest == args.prompt_digest
    # Neither the hyper-parameters of a training nor the seed of another run name it
    assert run_module.create_run_name(parse("cas-cls", "--seed", "1", "--epochs", "7", "--learning_rate", "0.5", model="Writer")) == name
    assert run_module.create_run_name(parse("cas-cls", "--seed", "2", model="Writer")) != name


def test_decoder_needs_no_value_of_a_training(models_file, stores, tmp_path):
    """The YAML file of a task that only decoders answer has no hyper-parameter of a training: an encoder asks for them."""
    (tmp_path / "yaml").mkdir()
    (tmp_path / "prompts").mkdir()
    config = tmp_path / "yaml" / "cls.yaml"
    config.write_text("task: mine-cls\ndataset: Some/Dataset\nmodel_name: writer/model\n")
    (tmp_path / "prompts" / "cls.yaml").write_text("only:\n  user: '{{ text }}'\n")
    args = script_arguments.read_arguments([f"--config={config}", "--seed", "1"])
    assert (args["method"], args["prompt"], args["epochs"], args["batch_size"]) == ("zero_shot", "only", None, None)
    with pytest.raises(script_arguments.Refused) as error:
        script_arguments.read_arguments([f"--config={config}", "--seed", "1", "--model_name", MODEL])
    assert str(error.value) == f"`epochs` is not given, and a run needs it: the YAML file of the task, {config}, gives it, or the command line with `--epochs`."


def test_name_of_a_run_does_not_have_the_method_of_the_earlier_runs():
    """The runs that were computed before a run had a method fine-tuned all the weights of an encoder: they keep their names.

    The first name is the one that the code gave before the options existed.
    """
    arguments = {"task": "cas-pos", "seed": 0, "epochs": 3, "train_ratio": 1.0}
    earlier = "DrBenchmark-cas-pos-261a37e7dc0e846f"
    assert run_module.create_run_name({**arguments, "method": "full_finetuning"}) == run_module.create_run_name(arguments) == earlier
    assert run_module.create_run_name({**arguments, "method": "full_finetuning", "architecture": "encoder", "prompt": None, "prompt_digest": None}) == earlier
    assert run_module.create_run_name({**arguments, "method": "full_finetuning", "architecture": "encoder", "prompt_digest": None, "shots": None}) == earlier
    assert run_module.create_run_name({**arguments, "method": "full_finetuning", "architecture": "encoder", "lora_r": None, "lora_alpha": None, "lora_dropout": None}) == earlier
    # A run that draws its examples with its seed, as every run did before there was another way to choose them, has the name that it had
    shown = {**arguments, "method": "few_shot", "architecture": "decoder", "shots": 5}
    assert run_module.create_run_name({**shown, "shot_selection": None, "shot_encoder": None}) == run_module.create_run_name(shown)
    chosen = {run_module.create_run_name({**shown, **how}) for how in (
        {}, {"shot_selection": "balanced"}, {"shot_selection": "semantic", "shot_encoder": "Dr-BERT/DrBERT-7GB"},
        {"shot_selection": "semantic", "shot_encoder": "almanach/camembert-base"})}
    assert len(chosen) == 4
    # Another method is another run, and so are another architecture and another prompt
    others = {run_module.create_run_name({**arguments, "method": method}) for method in ("lora", "zero_shot", None)}
    others |= {run_module.create_run_name({**arguments, "architecture": "decoder"}), run_module.create_run_name({**arguments, "prompt_digest": "0123456789abcdef"})}
    others |= {run_module.create_run_name({**arguments, "shots": shots}) for shots in (1, 5)}
    others |= {run_module.create_run_name({**arguments, name: value}) for name, value in (("lora_r", 16), ("lora_alpha", 32), ("lora_dropout", 0.05))}
    assert len(others) == 10 and earlier not in others
    assert run_module.UNNAMED_VALUES == {
        "method": "full_finetuning", "architecture": "encoder", "prompt_digest": None, "shots": None, "lora_r": None, "lora_alpha": None, "lora_dropout": None,
        "kept_epoch": None, "label_of_a_word": None, "half_precision": None, "shot_selection": None, "shot_encoder": None, "seed_draws": None, "thinking": None,
        "trained_on": None, "trained_on_subset": None, "optimizer": None}


def origins_of(task, *options, model=MODEL):
    """The arguments of a run as a command line gives them, from the root of the repository, and where the value of each comes from."""
    origins = {}
    args = script_arguments.read_arguments([*Task(task).script_args(model, REPO), *options], origins=origins)
    return args, origins


def test_every_argument_of_a_run_says_where_its_value_comes_from(models_file, tmp_path, monkeypatch):
    """The command line, the file that gives it, or the run itself, with why it has this value: an argument that has a value has an origin, and the other ones have none."""
    task = Task("cas-pos")
    monkeypatch.chdir(REPO)
    args, origins = origins_of("cas-pos", "--seed", "1", "--epochs", "2")
    assert set(origins) == {name for name, value in args.items() if value is not None}
    # A file is named whole, however the script is given it: a run shows it from the directory that it is started in
    yaml_file, config_file = str(task.config_path), str(REPO / "config.yaml")
    assert (origins["task"], origins["dataset"], origins["batch_size"], origins["learning_rate"]) == (yaml_file,) * 4
    # An option takes the place of the value of a file, and `config.yaml` the one of the YAML file of the task
    assert (origins["epochs"], origins["seed"], origins["model"]) == ("command line",) * 3 and (origins["offline"], origins["max_position_embeddings"]) == (config_file,) * 2
    # What nothing gives: the run says why it has it
    # A model of `models.yaml` has the architecture of its part of the file, and another one is an encoder unless the run says otherwise
    assert origins["method"] == "implicit: the first method of an encoder" and origins["architecture"] == str(models_file)
    assert origins_of("cas-pos", "--seed", "1", model="another/model")[1]["architecture"] == "implicit: a model that models.yaml does not have is an encoder"
    assert origins_of("cas-cls", "--seed", "1", "--architecture", "decoder", model="another/model")[1]["architecture"] == "command line"
    assert origins["keep_model"] == "implicit: a run keeps its best model" and origins["devices"] == "implicit: one GPU, the first one that is visible, or the CPU"
    assert origins["gradient_accumulation_steps"] == "implicit: the weights are updated after each batch"
    assert (origins["run_dir"], origins["output_dir"], origins["data_dir"]) == ("implicit: the directory of the repository",) * 3
    assert (origins["model_name"], origins["hub_model_name"]) == ("implicit: where the model is read", "implicit: the name of the model on the HuggingFace Hub")
    assert script_arguments.COMMAND_LINE == "command line" and script_arguments.IMPLICIT == "implicit"
    # A directory, a number of GPUs and a number of batches that are given are not the ones of the run itself
    args, origins = origins_of("cas-pos", "--seed", "1", "--run_dir", str(tmp_path), "--devices", "cpu", "--gradient_accumulation_steps", "2", "--keep_model", "false")
    assert (origins["run_dir"], origins["devices"], origins["gradient_accumulation_steps"], origins["keep_model"]) == ("command line",) * 4
    assert origins["output_dir"] == "implicit: the directory of the repository"

    # A model of the file has the architecture of its part
    args, origins = origins_of("cas-cls", "--seed", "1", model="Writer")
    assert set(origins) == {name for name, value in args.items() if value is not None}
    assert origins["architecture"] == str(models_file) and origins["method"] == "implicit: the first method of a decoder" and "epochs" not in origins
    assert (origins["prompt"], origins["prompt_file"], origins["prompt_digest"]) == (
        "implicit: the first prompt of the file", "implicit: the file that has the prompt", "implicit: what the prompt has")
    # Whatever is given of it: a run that trains nothing has no model to keep
    assert origins["keep_model"] == "not used: a run that trains nothing has no model of its own"
    assert origins_of("cas-cls", "--seed", "1", "--keep_model", "true", model="Writer")[1]["keep_model"] == "not used: a run that trains nothing has no model of its own"
    assert origins_of("cas-cls", "--seed", "1", "--shots", "3", "--keep_model", "false", model="Writer")[1]["keep_model"] == "not used: a run that trains nothing has no model of its own"
    # A number of examples names the method, and a method the number of examples that it shows
    args, origins = origins_of("cas-cls", "--seed", "1", "--shots", "3", model="Writer")
    assert (origins["method"], origins["shots"]) == ("implicit: the number of examples that the run shows", "command line")
    args, origins = origins_of("cas-cls", "--seed", "1", "--method", "few_shot", model="Writer")
    assert (origins["method"], origins["shots"], args["shots"]) == ("command line", "implicit: what `few_shot` shows of the training set", 5)
    args, origins = origins_of("cas-cls", "--seed", "1", "--prompt", "default", model="Writer")
    assert origins["prompt"] == "command line"

    # A decoder that is trained has the values of its method, unless the command line or `config.yaml` gives others
    args, origins = origins_of("cas-cls", "--seed", "1", "--method", "lora", "--lora_r", "8", "--epochs", "1", model="Writer")
    assert set(origins) == {name for name, value in args.items() if value is not None}
    assert (origins["batch_size"], origins["learning_rate"], origins["lora_alpha"]) == ("implicit: the value of `lora` for a decoder",) * 3
    assert (origins["lora_r"], origins["epochs"], origins["method"]) == ("command line",) * 3 and "max_position_embeddings" not in origins

    # What a decoder keeps of its training: the small matrices of a method that trains some, and all its weights when it is asked
    for method in ("lora", "qlora", "dora"):
        args, origins = origins_of("cas-cls", "--seed", "1", "--method", method, model="Writer")
        assert (args["keep_model"], origins["keep_model"]) == (True, "implicit: a run keeps the small matrices that it trained")
        args, origins = origins_of("cas-cls", "--seed", "1", "--method", method, "--keep_model", "false", model="Writer")
        assert (args["keep_model"], origins["keep_model"]) == (False, "command line")
    args, origins = origins_of("cas-cls", "--seed", "1", "--method", "full_finetuning", model="Writer")
    assert (args["keep_model"], origins["keep_model"]) == (False, "implicit: all the weights of a decoder are as large as the model: `--keep_model true` keeps them")
    args, origins = origins_of("cas-cls", "--seed", "1", "--method", "full_finetuning", "--keep_model", "true", model="Writer")
    assert (args["keep_model"], origins["keep_model"]) == (True, "command line")
    # An encoder keeps its best model, as it did
    args, origins = origins_of("cas-cls", "--seed", "1")
    assert (args["keep_model"], origins["keep_model"]) == (True, "implicit: a run keeps its best model")
    assert origins_of("cas-cls", "--seed", "1", "--keep_model", "false")[0]["keep_model"] is False

    # A similarity run says which epoch it keeps
    args, origins = origins_of("clister-regr", "--seed", "1")
    assert origins["kept_epoch"] == "implicit: the score of the validation set that chooses the model of the task" and "kept_epoch" not in origins_of("cas-pos", "--seed", "1")[1]
    # A run of FlauBERT on a task that labels words says which label it scores for a word
    args, origins = origins_of("cas-pos", "--seed", "1", model="flaubert/flaubert_base_uncased")
    assert origins["label_of_a_word"] == "implicit: every sub-token of a word has a label for this model"
    assert "label_of_a_word" not in origins_of("cas-pos", "--seed", "1")[1] and set(origins) == {name for name, value in args.items() if value is not None}
    # Every argument of a run has its place among the ones that it shows: none is left for the end of the list
    assert set(args) - set(display.NOT_PARAMETERS) == set(display.PARAMETERS)

    # The file of every task takes the place of the YAML file of a task, and the command line the place of both
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nepochs: 7\nmax_position_embeddings: 256\nrun_dir: my_runs\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    args, origins = origins_of("cas-pos", "--seed", "1", "--max_position_embeddings", "128")
    assert (args["epochs"], origins["epochs"]) == (7, str(config)) and (args["max_position_embeddings"], origins["max_position_embeddings"]) == (128, "command line")
    # A directory that a file gives is read from the directory of this file, and comes from it
    assert (args["run_dir"], origins["run_dir"]) == (str(tmp_path / "my_runs"), str(config)) and origins["data_dir"] == "implicit: the directory of the repository"


def test_run_that_starts_shows_every_argument(parse, stores, capsys):
    """After the line of its configuration, and before it loads what trains: a run that is already computed shows its scores instead, and a seed that is drawn says so."""
    args = parse("cas-pos", "--seed", "1")
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("Configuration: ") and printed[1] == "Parameters: every argument of the run, and where its value comes from"
    shown = {line.split()[0]: line for line in printed[2:-1]}
    assert shown["seed"].split()[1:] == ["1", "command", "line"] and shown["task"].split()[1] == "cas-pos" and printed[-1].startswith("    without a value: shots, shot_selection, shot_encoder, prompt, ")
    assert set(shown) == {name for name, value in vars(args).items() if value is not None} - {"config"}

    # A run that is given no seed draws one, which is not a value of the command line
    parse("cas-pos")
    printed = capsys.readouterr().out.splitlines()
    assert [line.split()[2:] for line in printed if line.startswith("    seed ")] == [["implicit:", "drawn,", "for", "a", "run", "that", "is", "given", "none"]]

    # A run whose results exist is not started: it shows what it got, and not its arguments
    run_path = run_module.get_run_path(args)
    os.makedirs(os.path.dirname(run_path))
    open(run_path, "w").close()
    with pytest.raises(SystemExit):
        parse("cas-pos", "--seed", "1")
    assert "Parameters: " not in capsys.readouterr().out


def test_processes_of_a_shared_training_do_not_show_the_arguments_again(parse, stores, capsys, monkeypatch):
    """The run that starts them showed its arguments: they are this script too, and say nothing."""
    monkeypatch.setenv(script_arguments.DISTRIBUTED_WORKER, "1")
    parse("cas-pos", "--seed", "1", "--devices", "2", "--strategy", "ddp")
    assert capsys.readouterr().out == ""


def test_run_of_a_similarity_that_keeps_its_best_epoch_is_not_a_run_of_before():
    """A similarity run kept the epoch of its highest error until it said which one it keeps: the runs of before keep their names, and a run of today has another one."""
    arguments = {"task": "clister-regr", "seed": 0, "epochs": 30, "train_ratio": 1.0}
    earlier = "DrBenchmark-clister-regr-61694c8ff253148d"
    assert run_module.create_run_name(arguments) == run_module.create_run_name({**arguments, "kept_epoch": None}) == earlier
    # The epoch of the lowest error, then the one of the highest score of the task: each choice has its runs, and its names
    assert run_module.create_run_name({**arguments, "kept_epoch": "lowest rmse"}) == "DrBenchmark-clister-regr-3497c55e2b616ede"
    assert run_module.create_run_name({**arguments, "kept_epoch": "highest edrm"}) == "DrBenchmark-clister-regr-4216549fddce0770"


def test_run_of_a_similarity_says_that_it_keeps_the_epoch_of_its_highest_score(parse, models_file):
    """The checkpoint of a similarity is chosen on the EDRM of its validation set, after it was on an error: the run that fine-tunes an encoder for it says which epoch it keeps, and is named with it."""
    for task in ("clister-regr", "deft2020-regr"):
        args = parse(task, "--seed", "1")
        assert args.kept_epoch == "highest edrm"
        assert run_module.create_run_name(args) != run_module.create_run_name({**vars(args), "kept_epoch": "lowest rmse"})
        # The name of before is the one of the same arguments, without what the run says of its epoch
        earlier = run_module.create_run_name({**vars(args), "kept_epoch": None})
        assert run_module.create_run_name(args) != earlier and earlier == run_module.create_run_name(but(args, "kept_epoch"))
    # The tasks that keep the epoch that they kept: their runs say nothing, and keep their names
    for task in ("cas-pos", "morfitt-cls", "frbmedqa-mcqa", "quaero-ner_emea"):
        args = parse(task, "--seed", "1")
        assert args.kept_epoch is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "kept_epoch"))
    # A decoder is not fine-tuned on this error: it is asked as it is, or trained on its loss, whose lowest value the library takes
    for options in ((), ("--shots", "3"), ("--method", "lora")):
        args = parse("clister-regr", "--seed", "1", *options, model="Writer")
        assert args.kept_epoch is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "kept_epoch"))


def test_run_of_a_classification_says_that_it_keeps_the_epoch_of_its_highest_weighted_f1(parse, models_file):
    """The checkpoint of a classification is chosen on the weighted F1 of its validation set, after it was on its accuracy: the run that fine-tunes an encoder for it says so, and is named with it."""
    arguments = {"task": "cas-cls", "seed": 0, "epochs": 10, "train_ratio": 1.0}
    assert run_module.create_run_name(arguments) == run_module.create_run_name({**arguments, "kept_epoch": None}) == "DrBenchmark-cas-cls-8707ebcee531e214"
    assert run_module.create_run_name({**arguments, "kept_epoch": "highest weighted_f1"}) == "DrBenchmark-cas-cls-0a56c5c53410507c"
    for task in ("cas-cls", "essai-cls", "diamed-cls", "frenchmedmcqa-cls", "deft2020-cls", "pxcorpus-cls", "parhaf-cls"):
        args = parse(task, "--seed", "1")
        assert args.kept_epoch == "highest weighted_f1"
        # The name of before is the one of the same arguments, without what the run says of its epoch
        earlier = run_module.create_run_name({**vars(args), "kept_epoch": None})
        assert run_module.create_run_name(args) != earlier and earlier == run_module.create_run_name(but(args, "kept_epoch"))
    # The tasks that give several labels to an example always kept the epoch of the highest weighted F1 of their labels: their runs
    # say nothing, and keep their names
    for task in ("morfitt-cls", "deft2021-cls"):
        args = parse(task, "--seed", "1")
        assert args.kept_epoch is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "kept_epoch"))
    # A decoder is not fine-tuned for its classes: it is asked as it is, or trained on its loss
    for options in ((), ("--shots", "3"), ("--method", "lora")):
        args = parse("cas-cls", "--seed", "1", *options, model="Writer")
        assert args.kept_epoch is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "kept_epoch"))


def test_run_of_questions_says_that_it_keeps_the_epoch_of_its_highest_hamming_score(parse, models_file):
    """The checkpoint of the questions is chosen on the Hamming score of their validation set, after it was on their accuracy: the runs whose epoch may be another one say so, and are named with it."""
    arguments = {"task": "frenchmedmcqa-mcqa", "seed": 0, "epochs": 10, "train_ratio": 1.0}
    assert run_module.create_run_name(arguments) != run_module.create_run_name({**arguments, "kept_epoch": "highest hamming_score"})
    # Several right answers: a question that is half right counts for the Hamming score, and not for the accuracy
    for task in ("frenchmedmcqa-mcqa", "mediqal-mcqa_mcqm"):
        args = parse(task, "--seed", "1")
        assert args.kept_epoch == "highest hamming_score"
        earlier = run_module.create_run_name({**vars(args), "kept_epoch": None})
        assert run_module.create_run_name(args) != earlier and earlier == run_module.create_run_name(but(args, "kept_epoch"))
    # One right answer: the run is chosen on the accuracy of its questions, their score. An encoder gives one answer to a question, and this accuracy is its
    # Hamming score: the run keeps the epoch that it kept, under the name that it had. The questions of the corpora of the other languages have one too
    for task in ("mediqal-mcqa_mcqu", "medexpqa-mcqa", "frbmedqa-mcqa", "headqa-mcqa", "medqadutch-mcqa"):
        args = parse(task, "--seed", "1")
        assert args.kept_epoch is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "kept_epoch"))
    # A decoder is asked its answers, or trained on its loss
    for options in ((), ("--shots", "3"), ("--method", "lora")):
        args = parse("frenchmedmcqa-mcqa", "--seed", "1", *options, model="Writer")
        assert args.kept_epoch is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "kept_epoch"))


def test_half_precision_is_another_run_of_an_encoder(parse, models_file, monkeypatch):
    """`--half_precision true`: the fine-tuning of an encoder with numbers of 16 bits, whose numbers are not the ones of single precision. A run that does not ask for it keeps its name."""
    plain = parse("cas-pos", "--seed", "1")
    half = parse("cas-pos", "--seed", "1", "--half_precision", "true")
    assert (plain.half_precision, half.half_precision) == (None, True)
    assert run_module.create_run_name(half) != run_module.create_run_name(plain) == run_module.create_run_name(but(plain, "half_precision"))
    # Asked not to: the run in single precision, which has no value for it
    said_not = parse("cas-pos", "--seed", "1", "--half_precision", "false")
    assert said_not.half_precision is None and run_module.create_run_name(said_not) == run_module.create_run_name(plain)
    # A decoder has no value for it
    for options in ((), ("--method", "lora"), ("--shots", "3")):
        assert parse("cas-cls", "--seed", "1", *options, model="Writer").half_precision is None

    # Where its value comes from: the command line, and nothing for a run that does not ask for it
    monkeypatch.chdir(REPO)
    origins = origins_of("cas-pos", "--seed", "1", "--half_precision", "true")[1]
    assert origins["half_precision"] == "command line" and "half_precision" not in origins_of("cas-pos", "--seed", "1", "--half_precision", "false")[1]
    # A decoder is computed in the precision of its weights: the option is refused on its command line
    for options in ((), ("--method", "lora"), ("--shots", "3")):
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of("cas-cls", "--seed", "1", *options, "--half_precision", "true", model="Writer")
        assert str(refused.value) == ("`--half_precision true`: half precision is an option of the fine-tuning of an encoder, and writer/model is a decoder, "
                                      "which is computed in the precision of its weights on a GPU.")


def test_half_precision_of_a_file_is_the_one_of_the_encoders(models_file, tmp_path, monkeypatch):
    """A value that `config.yaml` gives to every run: the fine-tunings of the encoders are computed with it, and a decoder leaves it."""
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nmax_position_embeddings: 512\nhalf_precision: true\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    monkeypatch.chdir(REPO)
    args, origins = origins_of("cas-pos", "--seed", "1")
    assert (args["half_precision"], origins["half_precision"]) == (True, str(config))
    args, origins = origins_of("cas-cls", "--seed", "1", "--method", "lora", model="Writer")
    assert args["half_precision"] is None and "half_precision" not in origins


def test_another_optimizer_is_another_run(parse, models_file, monkeypatch):
    """`--optimizer muon`: the weights of the run are not updated by the AdamW of the library alone, and its numbers are not the ones of the run that is. A run that asks for nothing, or for AdamW by its name, keeps its name."""
    plain = parse("cas-pos", "--seed", "1")
    muon = parse("cas-pos", "--seed", "1", "--optimizer", "muon")
    assert (plain.optimizer, muon.optimizer) == (None, "muon") == (None, run_module.MUON)
    assert run_module.create_run_name(muon) != run_module.create_run_name(plain) == run_module.create_run_name(but(plain, "optimizer"))
    # Nothing else differs: the learning rate and the weight decay of the run are the ones of its task
    assert but(muon, "optimizer") == but(plain, "optimizer")
    # The AdamW of the library by its name: the run that asks for nothing, which has no value for it
    named = parse("cas-pos", "--seed", "1", "--optimizer", "adamw")
    assert named.optimizer is None and vars(named) == vars(plain) and run_module.ADAMW == "adamw"
    # A decoder that is trained has it too, whatever its method trains
    assert set(methods.METHODS["decoder"]) - set(methods.WITHOUT_TRAINING) == {"lora", "qlora", "dora", "full_finetuning"}
    for method in ("lora", "qlora", "dora", "full_finetuning"):
        without = parse("cas-cls", "--seed", "1", "--method", method, model="Writer")
        trained = parse("cas-cls", "--seed", "1", "--method", method, "--optimizer", "muon", model="Writer")
        assert (trained.optimizer, without.optimizer) == ("muon", None) and but(trained, "optimizer") == but(without, "optimizer")
        assert run_module.create_run_name(trained) != run_module.create_run_name(without) == run_module.create_run_name(but(without, "optimizer"))
        assert vars(parse("cas-cls", "--seed", "1", "--method", method, "--optimizer", "adamw", model="Writer")) == vars(without)

    # Where its value comes from: the command line, and nothing for the run that AdamW trains
    monkeypatch.chdir(REPO)
    assert origins_of("cas-pos", "--seed", "1", "--optimizer", "muon")[1]["optimizer"] == "command line"
    assert "optimizer" not in origins_of("cas-pos", "--seed", "1", "--optimizer", "adamw")[1] and "optimizer" not in origins_of("cas-pos", "--seed", "1")[1]
    # A run that trains nothing has no weights to update: the option is refused on its command line, and the run has no value for it
    assert methods.WITHOUT_TRAINING == ("zero_shot", "one_shot", "few_shot")
    for options, method in (((), "zero_shot"), (("--shots", "1"), "one_shot"), (("--shots", "3"), "few_shot")):
        args, origins = origins_of("cas-cls", "--seed", "1", *options, model="Writer")
        assert args["method"] == method and args["optimizer"] is None and "optimizer" not in origins
        for optimizer in ("muon", "adamw"):
            with pytest.raises(script_arguments.Refused) as refused:
                origins_of("cas-cls", "--seed", "1", *options, "--optimizer", optimizer, model="Writer")
            assert str(refused.value) == f"`--optimizer {optimizer}` is what updates the weights of a model that is trained: a `{method}` run trains nothing."


def test_optimizer_of_a_file_is_the_one_of_the_runs_that_train(models_file, tmp_path, monkeypatch):
    """A value that `config.yaml` gives to every run: the runs that train their model are trained with it, and a run that trains nothing leaves it."""
    config = tmp_path / "config.yaml"
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    monkeypatch.chdir(REPO)

    def given(optimizer):
        config.write_text(f"offline: True\nmax_position_embeddings: 512\noptimizer: {optimizer}\n")

    given("muon")
    for task, options in (("cas-pos", {}), ("cas-cls", {"model": "Writer"})):
        more = ("--method", "lora") if options else ()
        args, origins = origins_of(task, "--seed", "1", *more, **options)
        assert (args["optimizer"], origins["optimizer"]) == ("muon", str(config))
        # The command line takes the place of the file: the AdamW of the library, for this run
        args, origins = origins_of(task, "--seed", "1", *more, "--optimizer", "adamw", **options)
        assert args["optimizer"] is None and "optimizer" not in origins
    # A run that trains nothing leaves it
    args, origins = origins_of("cas-cls", "--seed", "1", model="Writer")
    assert (args["method"], args["optimizer"]) == ("zero_shot", None) and "optimizer" not in origins

    # A file may name the AdamW of the library, which is no value for a run
    given("adamw")
    args, origins = origins_of("cas-pos", "--seed", "1")
    assert args["optimizer"] is None and "optimizer" not in origins
    assert run_module.create_run_name(args) == run_module.create_run_name(but(argparse.Namespace(**args), "optimizer"))
    # Another name is not one of an optimizer: the runs that train stop on it, as the command line refuses it
    given("sgd")
    for task, more, options in (("cas-pos", (), {}), ("cas-cls", ("--method", "lora"), {"model": "Writer"})):
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of(task, "--seed", "1", *more, **options)
        assert str(refused.value) == "`optimizer` must be one of adamw, muon, got 'sgd': it is what updates the weights of a run that trains its model."
    assert origins_of("cas-cls", "--seed", "1", model="Writer")[0]["optimizer"] is None
    # What YAML does not read as a text is refused in the same way, and a name in other letters too
    for written, read in (("true", "True"), ("1", "1"), ("Muon", "'Muon'"), ("[muon]", "['muon']")):
        given(written)
        with pytest.raises(script_arguments.Refused, match=f"^`optimizer` must be one of adamw, muon, got {re.escape(read)}: "):
            origins_of("cas-pos", "--seed", "1")


def test_run_that_draws_its_training_with_its_seed_is_not_a_run_of_before():
    """A run was trained with the order of the examples and the dropout of one seed, whatever its own, until it said what its seed draws: the runs of before keep their names."""
    arguments = {"task": "cas-pos", "model": MODEL, "seed": 0, "epochs": 10, "train_ratio": 1.0}
    earlier = "DrBenchmark-cas-pos-18a79828a6db8664"
    assert run_module.create_run_name(arguments) == run_module.create_run_name({**arguments, "seed_draws": None}) == earlier
    assert run_module.ORDER_AND_DROPOUT == "order and dropout"
    assert run_module.create_run_name({**arguments, "seed_draws": run_module.ORDER_AND_DROPOUT}) == "DrBenchmark-cas-pos-5106d00e44d4f153"


def test_run_that_trains_its_model_says_what_its_seed_draws(models_file, monkeypatch):
    """The seed of a run draws the order of its examples and what its training drops: every run that trains its model says so, and is named with it."""
    monkeypatch.chdir(REPO)
    trained = [(task, (), MODEL) for task in ("cas-pos", "cas-cls", "morfitt-cls", "frenchmedmcqa-mcqa", "clister-regr", "quaero-ner_emea")]
    trained += [("cas-cls", ("--method", method), "Writer") for method in ("full_finetuning", "lora", "dora")]
    for task, options, model in trained:
        args, origins = origins_of(task, "--seed", "1", *options, model=model)
        assert args["seed_draws"] == "order and dropout" and origins["seed_draws"] == "implicit: what the seed of the run draws while the run trains", (task, options)
        # The name of before is the one of the same arguments, without what the run says of its seed
        earlier = run_module.create_run_name({**args, "seed_draws": None})
        assert run_module.create_run_name(args) != earlier and earlier == run_module.create_run_name({name: value for name, value in args.items() if name != "seed_draws"})
    # `qlora` loads its weights on a GPU of NVIDIA, which is looked for when the run starts: its arguments are read as the ones of the other methods
    args, _ = origins_of("cas-cls", "--seed", "1", "--method", "qlora", model="Writer")
    assert args["seed_draws"] == "order and dropout"
    # A run that trains nothing draws nothing while it trains: the examples that it shows are chosen by a digest of its seed. It keeps its name
    for options in ((), ("--shots", "1"), ("--shots", "3"), ("--shots", "4", "--shot_selection", "balanced")):
        args, origins = origins_of("cas-cls", "--seed", "1", *options, model="Writer")
        assert args["seed_draws"] is None and "seed_draws" not in origins, options
        assert run_module.create_run_name(args) == run_module.create_run_name({name: value for name, value in args.items() if name != "seed_draws"})


def test_decoder_is_given_tokens_to_think_with(parse, models_file, tmp_path, monkeypatch):
    """`--thinking`: the number of tokens that a decoder which is asked as it is may write as its thoughts before each answer. The run that gives none is the run that it was."""
    def asked(*options):
        return parse("cas-cls", "--seed", "1", *options, model="Writer")

    alone = asked()
    assert alone.thinking is None and run_module.create_run_name(alone) == run_module.create_run_name(but(alone, "thinking"))
    thinking = asked("--thinking", "512")
    assert thinking.thinking == 512 and but(thinking, "thinking") == but(alone, "thinking")
    # Another run, and another one for another number of tokens: with examples too
    names = {run_module.create_run_name(args) for args in (alone, thinking, asked("--thinking", "1024"), asked("--shots", "3"), asked("--shots", "3", "--thinking", "512"),
                                                           asked("--method", "one_shot", "--thinking", "1"))}
    assert len(names) == 6
    monkeypatch.chdir(REPO)
    _, origins = origins_of("cas-cls", "--seed", "1", "--thinking", "512", model="Writer")
    assert origins["thinking"] == "command line" and "thinking" not in origins_of("cas-cls", "--seed", "1", model="Writer")[1]

    for options, model, said in (
        (("--thinking", "0"), "Writer",
         "`thinking` must be a whole number, at least 1, got 0: it is the number of tokens that the model may write as its thoughts before an answer. "
         "Without it, the model is asked for its answer alone."),
        (("--thinking", "-5"), "Writer",
         "`thinking` must be a whole number, at least 1, got -5: it is the number of tokens that the model may write as its thoughts before an answer. "
         "Without it, the model is asked for its answer alone."),
        (("--thinking", "512"), MODEL, f"`--thinking 512`: a decoder writes its thoughts before its answer, and {MODEL} is an encoder."),
        (("--method", "lora", "--thinking", "512"), "Writer",
         "`--thinking 512`: a `lora` run teaches its model to write its answer after its prompt, without thoughts. A model is given tokens to think with by a run "
         "that asks it as it is: `zero_shot`, `one_shot` or `few_shot`."),
        (("--method", "full_finetuning", "--thinking", "512"), "Writer",
         "`--thinking 512`: a `full_finetuning` run teaches its model to write its answer after its prompt, without thoughts. A model is given tokens to think with by a run "
         "that asks it as it is: `zero_shot`, `one_shot` or `few_shot`."),
    ):
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of("cas-cls", "--seed", "1", *options, model=model)
        assert str(refused.value) == said, options

    # A value that `config.yaml` gives to every run: the decoders that are asked as they are think, and the other runs leave it
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nmax_position_embeddings: 512\nthinking: 256\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    args, origins = origins_of("cas-cls", "--seed", "1", "--shots", "3", model="Writer")
    assert (args["thinking"], origins["thinking"]) == (256, str(config))
    for options, model in ((("--method", "lora"), "Writer"), ((), MODEL)):
        args, origins = origins_of("cas-cls", "--seed", "1", *options, model=model)
        assert args["thinking"] is None and "thinking" not in origins
    # What a YAML file reads as a text, or writes with a dot, is not a number of tokens
    for written, kind in (("'256'", "a number"), ("256.0", "a whole number")):
        config.write_text(f"offline: True\nmax_position_embeddings: 512\nthinking: {written}\n")
        with pytest.raises(script_arguments.Refused, match=f"`thinking` must be {kind}, got "):
            origins_of("cas-cls", "--seed", "1", model="Writer")


# ---------------------------------------------------------------------------------------------
# The score that chooses the model of a run, and the main score of its task
# ---------------------------------------------------------------------------------------------

def file_of_a_task(tmp_path, copied="cas-cls", **values):
    """A copy of the YAML file of a task with other values, and what a command line gives of it: the file of a task that was edited, or of a task of one's own."""
    of_the_task = Task(copied)
    file = tmp_path / f"{copied}_{len(list(tmp_path.glob('*.yaml')))}.yaml"
    file.write_text(yaml.safe_dump({**of_the_task.config, **values}), encoding="utf-8")
    return file, [f"--config={file}", f"--model_name={MODEL}"] + ([f"--subset={of_the_task.cli_subset}"] if of_the_task.cli_subset else [])


def arguments_of(*command_line):
    origins = {}
    return script_arguments.read_arguments(list(command_line), origins=origins), origins


def name_with(args, **values):
    return run_module.create_run_name({**args, **values})


def test_run_is_given_the_score_that_chooses_its_model(models_file, monkeypatch):
    """`--selection_metric`: a run that chooses its model on another score than the one of its task says the epoch that it keeps, and is another run. Given the score of its task, it is the run of the task."""
    monkeypatch.chdir(REPO)
    of_the_task, _ = origins_of("cas-cls", "--seed", "1")
    assert of_the_task["selection_metric"] is None and of_the_task["kept_epoch"] == "highest weighted_f1"
    args, origins = origins_of("cas-cls", "--seed", "1", "--selection_metric", "accuracy")
    assert (args["selection_metric"], origins["selection_metric"]) == ("accuracy", "command line")
    assert (args["kept_epoch"], origins["kept_epoch"]) == ("highest accuracy", "implicit: the score of the validation set that chooses the model of the run")
    # Another run than the one of the task, and than the runs of before, which did not say that they kept the epoch of their highest accuracy
    names = {name_with(args), name_with(of_the_task), name_with(of_the_task, kept_epoch=None)}
    assert len(names) == 3 and name_with(args) == name_with(of_the_task, kept_epoch="highest accuracy")
    # The score is in the name of the run by the epoch that the run keeps, and not by itself
    assert name_with(args) == name_with(args, selection_metric=None) == name_with({name: value for name, value in args.items() if name != "selection_metric"})

    # The score of the task: the run of the task, which says what it said
    args, origins = origins_of("cas-cls", "--seed", "1", "--selection_metric", "weighted_f1")
    assert (args["selection_metric"], args["kept_epoch"]) == ("weighted_f1", "highest weighted_f1") and name_with(args) == name_with(of_the_task)
    assert origins["kept_epoch"] == "implicit: the score of the validation set that chooses the model of the task"

    # Every kind of task, with the score of the task, which a script may name, then another one: (task, score, what the run says of its epoch)
    said = {
        ("cas-pos", "overall_f1"): None, ("cas-pos", "overall_accuracy"): "highest overall_accuracy", ("cas-pos", "macro_f1"): "highest macro_f1",
        ("cas-pos", "loss"): "lowest loss", ("quaero-ner_emea", "overall_accuracy"): None, ("quaero-ner_emea", "overall_f1"): "highest overall_f1",
        ("clister-regr", "edrm"): "highest edrm", ("clister-regr", "rmse"): "lowest rmse", ("clister-regr", "loss"): "lowest loss",
        ("morfitt-cls", "f1_weighted"): None, ("morfitt-cls", "accuracy"): "highest accuracy", ("morfitt-cls", "roc"): "highest roc",
        ("frenchmedmcqa-mcqa", "hamming_score"): "highest hamming_score", ("frenchmedmcqa-mcqa", "accuracy"): "highest accuracy",
        # The questions that have one right answer are chosen on their accuracy: a run that is given it is the run of the task, and says nothing
        ("frbmedqa-mcqa", "accuracy"): None, ("frbmedqa-mcqa", "hamming_score"): "highest hamming_score", ("frbmedqa-mcqa", "exact_match"): "highest exact_match",
        ("medexpqa-mcqa", "accuracy"): None, ("mediqal-mcqa_mcqu", "accuracy"): None, ("mediqal-mcqa_mcqu", "hamming_score"): "highest hamming_score",
        ("mediqal-mcqa_mcqm", "hamming_score"): "highest hamming_score", ("mediqal-mcqa_mcqm", "accuracy"): "highest accuracy",
        ("headqa-mcqa", "accuracy"): None, ("headqa-mcqa", "loss"): "lowest loss",
    }
    for (task, score), kept_epoch in said.items():
        of_the_task, _ = origins_of(task, "--seed", "1")
        args, _ = origins_of(task, "--seed", "1", "--selection_metric", score)
        assert (args["selection_metric"], args["kept_epoch"]) == (score, kept_epoch), (task, score)
        assert (name_with(args) == name_with(of_the_task)) == (kept_epoch == of_the_task["kept_epoch"]), (task, score)
        assert name_with(args) == name_with(of_the_task, kept_epoch=kept_epoch)
    # The runs of a similarity that kept the epoch of their lowest RMSE said so in these words: a run that is given this score is one of them
    assert name_with(origins_of("clister-regr", "--seed", "1", "--selection_metric", "rmse")[0]) == name_with(origins_of("clister-regr", "--seed", "1")[0], kept_epoch="lowest rmse")


def test_score_that_a_run_cannot_choose_its_model_on_is_refused(models_file, monkeypatch):
    """A score that the training of the task does not compute on its validation set, a decoder, which computes its loss alone, and a run that trains nothing."""
    monkeypatch.chdir(REPO)
    for task, score, computed in (
            ("cas-cls", "overall_f1", "accuracy, weighted_f1, precision, recall, loss"), ("cas-cls", "macro_f1", "accuracy, weighted_f1, precision, recall, loss"),
            ("cas-pos", "f1", "overall_precision, overall_recall, overall_f1, overall_accuracy, macro_f1, loss"),
            ("morfitt-cls", "weighted_f1", "f1_macro, f1_micro, f1_weighted, accuracy, roc, loss"), ("clister-regr", "spearman_correlation_coef", "edrm, rmse, loss"),
            ("frenchmedmcqa-mcqa", "hamming", "hamming_score, exact_match, accuracy, weighted_f1, precision, recall, loss"),
            # One right answer: the accuracy of the questions comes first
            ("frbmedqa-mcqa", "hamming", "accuracy, hamming_score, exact_match, weighted_f1, precision, recall, loss"),
            ("medexpqa-mcqa", "f1_weighted", "accuracy, hamming_score, exact_match, weighted_f1, precision, recall, loss")):
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of(task, "--seed", "1", "--selection_metric", score)
        assert str(refused.value) == (f"`selection_metric`: {score!r} is not a score that the training of {task} computes on its validation set. "
                                      f"The model of a run is chosen on one of them: {computed}.")
    # A decoder that is trained keeps the epoch of its lowest loss: it may be told so, and is the same run
    for method in ("lora", "full_finetuning"):
        of_the_task, _ = origins_of("cas-cls", "--seed", "1", "--method", method, model="Writer")
        args, origins = origins_of("cas-cls", "--seed", "1", "--method", method, "--selection_metric", "loss", model="Writer")
        assert (args["selection_metric"], origins["selection_metric"], args["kept_epoch"]) == ("loss", "command line", None) and name_with(args) == name_with(of_the_task)
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of("cas-cls", "--seed", "1", "--method", method, "--selection_metric", "accuracy", model="Writer")
        assert str(refused.value) == ("`--selection_metric accuracy`: a decoder that is trained computes the loss of its validation set alone, and keeps the model of "
                                      "the epoch whose loss is the lowest (`loss`).")
    for options, method in (((), "zero_shot"), (("--shots", "3"), "few_shot")):
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of("cas-cls", "--seed", "1", *options, "--selection_metric", "loss", model="Writer")
        assert str(refused.value) == f"`--selection_metric loss`: a `{method}` run trains nothing, and has no model to choose among the ones of its epochs."


def test_score_of_a_file_chooses_the_model_of_the_runs_that_compute_it(models_file, tmp_path, monkeypatch):
    """`selection_metric` in `config.yaml` is for every task whose training computes it, and in the YAML file of a task for the encoders of this task."""
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nmax_position_embeddings: 512\nselection_metric: accuracy\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    monkeypatch.chdir(REPO)
    # The questions that have one right answer are chosen on it without the file: their runs are the runs of their task, and say nothing
    for task, kept_epoch in (("cas-cls", "highest accuracy"), ("morfitt-cls", "highest accuracy"), ("frenchmedmcqa-mcqa", "highest accuracy"), ("frbmedqa-mcqa", None),
                             ("medexpqa-mcqa", None)):
        args, origins = origins_of(task, "--seed", "1")
        assert (args["selection_metric"], origins["selection_metric"], args["kept_epoch"]) == ("accuracy", str(config), kept_epoch), task
    # The tasks whose training does not compute it leave it, as a decoder and a run that trains nothing: they are the runs that they were
    for task, options, model in (("cas-pos", (), MODEL), ("clister-regr", (), MODEL), ("cas-cls", ("--method", "lora"), "Writer"), ("cas-cls", (), "Writer")):
        args, origins = origins_of(task, "--seed", "1", *options, model=model)
        assert args["selection_metric"] is None and "selection_metric" not in origins, (task, options)
        assert args["kept_epoch"] == (None if model == "Writer" or task == "cas-pos" else "highest edrm")
    # The command line of a run has the last word
    args, origins = origins_of("cas-cls", "--seed", "1", "--selection_metric", "recall")
    assert (args["selection_metric"], origins["selection_metric"], args["kept_epoch"]) == ("recall", "command line", "highest recall")

    # The YAML file of a task gives the score of this task: `config.yaml` comes before it, when the task computes its score
    file, command_line = file_of_a_task(tmp_path, selection_metric="precision")
    args, origins = arguments_of(*command_line, "--seed", "1")
    assert (args["selection_metric"], origins["selection_metric"]) == ("accuracy", str(config))
    config.write_text("offline: True\nmax_position_embeddings: 512\nselection_metric: overall_f1\n")
    args, origins = arguments_of(*command_line, "--seed", "1")
    assert (args["selection_metric"], origins["selection_metric"], args["kept_epoch"]) == ("precision", str(file), "highest precision")
    # A decoder of the same task leaves what the file gives to its encoders
    args, origins = arguments_of(*command_line, "--seed", "1", "--model_name", "Writer", "--prompt", str(REPO / "recipes" / "fr" / "cas" / "prompts" / "cls.yaml"), "--method", "lora")
    assert args["selection_metric"] is None and "selection_metric" not in origins and args["kept_epoch"] is None
    # A score that the trainings of this task do not compute is refused, with the file that gives it
    file, command_line = file_of_a_task(tmp_path, selection_metric="edrm")
    with pytest.raises(script_arguments.Refused) as refused:
        arguments_of(*command_line, "--seed", "1")
    assert str(refused.value) == (f"`selection_metric`: 'edrm' is not a score that the training of cas-cls computes on its validation set, in {display.shown_path(str(file))}. "
                                  "The model of a run is chosen on one of them: accuracy, weighted_f1, precision, recall, loss.")


def test_run_of_a_task_of_one_s_own_that_is_given_a_score_says_so(tmp_path, monkeypatch):
    """The script of a task of one's own may name another score than the one of its kind, which is not known when the arguments are read: every run that is given a score is named with it."""
    from drbenchmark.task import registry as tasks

    monkeypatch.chdir(REPO)
    file, command_line = file_of_a_task(tmp_path, "cas-pos", task="mine-ner")
    of_the_task, _ = arguments_of(*command_line, "--seed", "1")
    assert of_the_task["task"] == "mine-ner" and of_the_task["kept_epoch"] is None
    named = {}
    for score in ("overall_f1", "overall_accuracy", "loss"):
        args, _ = arguments_of(*command_line, "--seed", "1", "--selection_metric", score)
        assert args["kept_epoch"] == ("lowest loss" if score == "loss" else f"highest {score}") and name_with(args) != name_with(of_the_task)
        named[score] = name_with(args)
    # Also once the task is in the table of the tasks, as the guide says to add it: its script is still the only one that knows its score
    monkeypatch.setitem(tasks.TASKS, "mine-ner", tasks.Script("ner.py", "ner.yaml"))
    assert script_arguments.is_task("mine-ner")
    for score, name in named.items():
        assert name_with(arguments_of(*command_line, "--seed", "1", "--selection_metric", score)[0]) == name
    # The same task of the benchmark is known: a run that is given its score is its run
    of_the_benchmark, _ = origins_of("cas-pos", "--seed", "1")
    assert name_with(origins_of("cas-pos", "--seed", "1", "--selection_metric", "overall_f1")[0]) == name_with(of_the_benchmark)

    # A classification of one's own says the epoch that it keeps: given the score of its kind, a run says the same words, and has the same name.
    # What trains it stops when its script chooses on another score: see `test_run_that_would_have_the_name_of_the_run_of_its_task_stops`
    file, command_line = file_of_a_task(tmp_path, task="mine-cls")
    of_the_task, _ = arguments_of(*command_line, "--seed", "1")
    args, _ = arguments_of(*command_line, "--seed", "1", "--selection_metric", "weighted_f1")
    assert args["kept_epoch"] == of_the_task["kept_epoch"] == "highest weighted_f1" and name_with(args) == name_with(of_the_task)
    # Its name does not say whether its examples have one class or several labels: it is given the scores of both, and those of neither are refused
    for score in ("accuracy", "f1_micro", "f1_weighted", "roc", "recall"):
        args, _ = arguments_of(*command_line, "--seed", "1", "--selection_metric", score)
        assert (args["selection_metric"], args["kept_epoch"]) == (score, f"highest {score}") and name_with(args) != name_with(of_the_task)
    with pytest.raises(script_arguments.Refused) as refused:
        arguments_of(*command_line, "--seed", "1", "--selection_metric", "overall_f1")
    assert str(refused.value) == ("`selection_metric`: 'overall_f1' is not a score that the training of mine-cls computes on its validation set. The model of a run is "
                                  "chosen on one of them: accuracy, weighted_f1, precision, recall, f1_macro, f1_micro, f1_weighted, roc, loss.")

    # A task whose name does not say its kind: what its training computes is not known, and its run chooses on what it is given
    file, command_line = file_of_a_task(tmp_path, task="mine-something")
    args, origins = arguments_of(*command_line, "--seed", "1", "--selection_metric", "my_score")
    assert (args["selection_metric"], args["kept_epoch"]) == ("my_score", "highest my_score")
    file, command_line = file_of_a_task(tmp_path, task="mine-something", selection_metric="my_score")
    args, origins = arguments_of(*command_line, "--seed", "1")
    assert (args["selection_metric"], origins["selection_metric"], args["kept_epoch"]) == ("my_score", str(file), "highest my_score")


def test_score_of_every_task_is_left_by_a_task_whose_kind_is_not_known(tmp_path, monkeypatch):
    """`config.yaml` gives its score to the tasks whose training computes it: a task whose name says no kind leaves it, and is the run that it was."""
    monkeypatch.chdir(REPO)
    file, command_line = file_of_a_task(tmp_path, task="mine-something")
    of_the_task, _ = arguments_of(*command_line, "--seed", "1")
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nmax_position_embeddings: 512\nselection_metric: accuracy\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    args, origins = arguments_of(*command_line, "--seed", "1")
    assert args["selection_metric"] is None and "selection_metric" not in origins and args["kept_epoch"] is None and name_with(args) == name_with(of_the_task)
    # Its own command line still gives it one
    args, origins = arguments_of(*command_line, "--seed", "1", "--selection_metric", "loss")
    assert (args["selection_metric"], origins["selection_metric"], args["kept_epoch"]) == ("loss", "command line", "lowest loss")


def test_score_is_named_as_a_run_shows_it(models_file, tmp_path, monkeypatch):
    """The library logs a score of the validation set as `eval_accuracy`: the score that a run is given under this name is `accuracy`. What is not a name is refused."""
    monkeypatch.chdir(REPO)
    args, _ = origins_of("cas-cls", "--seed", "1", "--selection_metric", "eval_accuracy")
    assert (args["selection_metric"], args["kept_epoch"]) == ("accuracy", "highest accuracy")
    assert name_with(args) == name_with(origins_of("cas-cls", "--seed", "1", "--selection_metric", "accuracy")[0])
    args, _ = origins_of("cas-pos", "--seed", "1", "--selection_metric", "eval_loss")
    assert (args["selection_metric"], args["kept_epoch"]) == ("loss", "lowest loss")
    # The score of the task under this name is the run of the task
    assert name_with(origins_of("cas-pos", "--seed", "1", "--selection_metric", "eval_overall_f1")[0]) == name_with(origins_of("cas-pos", "--seed", "1")[0])
    file, command_line = file_of_a_task(tmp_path, task="mine-something")
    assert arguments_of(*command_line, "--seed", "1", "--selection_metric", "eval_loss")[0]["kept_epoch"] == "lowest loss"
    # A YAML file gives a number, or a list, where a name is expected
    for written, shown in ((0.5, "0.5"), (["accuracy"], "['accuracy']"), (True, "True")):
        for name in ("selection_metric", "main_metric"):
            file, command_line = file_of_a_task(tmp_path, **{name: written})
            with pytest.raises(script_arguments.Refused) as refused:
                arguments_of(*command_line, "--seed", "1")
            assert str(refused.value) == f"`{name}` must be the name of a score, got {shown}, in {display.shown_path(str(file))}."


def test_task_is_given_its_main_score(models_file, tmp_path, monkeypatch):
    """`--main_metric`: one of the scores of the test set of the task. It changes nothing to what a run computes, nor to its name."""
    monkeypatch.chdir(REPO)
    of_the_task, origins = origins_of("cas-cls", "--seed", "1")
    assert of_the_task["main_metric"] is None and "main_metric" not in origins
    for score in ("macro_f1", "weighted_f1", "accuracy"):
        args, origins = origins_of("cas-cls", "--seed", "1", "--main_metric", score)
        assert (args["main_metric"], origins["main_metric"]) == (score, "command line")
        assert name_with(args) == name_with(of_the_task) and {**args, "main_metric": None} == of_the_task
    # The run of a decoder computes the scores of the task too
    for options in ((), ("--shots", "3"), ("--method", "lora")):
        args, _ = origins_of("cas-cls", "--seed", "1", *options, "--main_metric", "accuracy", model="Writer")
        assert args["main_metric"] == "accuracy" and name_with(args) == name_with(args, main_metric=None)
    for task, score in (("cas-pos", "overall_recall"), ("quaero-ner_emea", "overall_accuracy"), ("frbmedqa-mcqa", "exact_match"), ("clister-regr", "spearman_correlation_coef"),
                        ("frbmedqa-mcqa", "accuracy"), ("medexpqa-mcqa", "hamming_score"), ("frenchmedmcqa-mcqa", "exact_match"), ("headqa-mcqa", "accuracy")):
        assert origins_of(task, "--seed", "1", "--main_metric", score)[0]["main_metric"] == score
    for task, score, scores in (("cas-cls", "overall_f1", "macro_f1, weighted_f1, accuracy"), ("cas-pos", "f1", "overall_f1, overall_accuracy, overall_precision, overall_recall"),
                                ("clister-regr", "rmse", "edrm, spearman_correlation_coef"), ("frenchmedmcqa-mcqa", "accuracy", "hamming_score, exact_match"),
                                ("mediqal-mcqa_mcqm", "accuracy", "hamming_score, exact_match"), ("frbmedqa-mcqa", "weighted_f1", "accuracy, hamming_score, exact_match")):
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of(task, "--seed", "1", "--main_metric", score)
        assert str(refused.value) == f"`main_metric`: {score!r} is not a score of {task}. The main score of this task is one of the scores of its test set: {scores}."

    # `config.yaml` gives it to every task that has this score, and the other ones leave it
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\nmax_position_embeddings: 512\nmain_metric: accuracy\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    args, origins = origins_of("cas-cls", "--seed", "1")
    assert (args["main_metric"], origins["main_metric"]) == ("accuracy", str(config)) and name_with(args) == name_with(of_the_task)
    args, origins = origins_of("cas-pos", "--seed", "1")
    assert args["main_metric"] is None and "main_metric" not in origins
    # The YAML file of a task gives the one of this task, after `config.yaml` and the command line
    file, command_line = file_of_a_task(tmp_path, main_metric="macro_f1")
    assert arguments_of(*command_line, "--seed", "1")[0]["main_metric"] == "accuracy"
    assert arguments_of(*command_line, "--seed", "1", "--main_metric", "weighted_f1")[0]["main_metric"] == "weighted_f1"
    config.write_text("offline: True\nmax_position_embeddings: 512\nmain_metric: overall_accuracy\n")
    args, origins = arguments_of(*command_line, "--seed", "1")
    assert (args["main_metric"], origins["main_metric"]) == ("macro_f1", str(file))
    file, command_line = file_of_a_task(tmp_path, main_metric="edrm")
    with pytest.raises(script_arguments.Refused) as refused:
        arguments_of(*command_line, "--seed", "1")
    assert str(refused.value) == (f"`main_metric`: 'edrm' is not a score of cas-cls, in {display.shown_path(str(file))}. "
                                  "The main score of this task is one of the scores of its test set: macro_f1, weighted_f1, accuracy.")
    # A task whose name does not say its kind has no score that is known
    file, command_line = file_of_a_task(tmp_path, task="mine-something")
    with pytest.raises(script_arguments.Refused) as refused:
        arguments_of(*command_line, "--seed", "1", "--main_metric", "accuracy")
    assert str(refused.value) == ("`main_metric`: 'accuracy' is given to mine-something, whose name does not say its kind (pos, ner, cls, mcqa or regr): "
                                  "the scores of a task are the ones of its kind.")
    assert arguments_of(*command_line, "--seed", "1")[0]["main_metric"] is None


def test_main_score_of_a_task_in_another_language_is_the_one_of_its_yaml_file(tmp_path, monkeypatch):
    """`e3c-ner_clinical@en` has the YAML file of `e3c-ner_clinical`: the main score that this file gives is the one of both."""
    recipes, config = tmp_path / "recipes", tmp_path / "config.yaml"
    monkeypatch.setattr(paths, "RECIPES_DIR", str(recipes))
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    (recipes / "fr" / "e3c" / "yaml").mkdir(parents=True)
    (recipes / "fr" / "e3c" / "yaml" / "ner.yaml").write_text("task: e3c-ner\nmain_metric: overall_recall\n")
    names = ("e3c-ner_clinical", "e3c-ner_clinical@en", "e3c-ner_temporal@it", "e3c-ner_clinical@de", "mantragsc-ner_emea@en")
    assert {task: script_arguments.main_metric_in_the_files(task) for task in names} == {
        "e3c-ner_clinical": "overall_recall", "e3c-ner_clinical@en": "overall_recall", "e3c-ner_temporal@it": "overall_recall",
        # A language that the corpus does not have is not a task that has a YAML file, and the file of another recipe is not there
        "e3c-ner_clinical@de": None, "mantragsc-ner_emea@en": None}


def test_main_score_that_the_files_give_to_a_task(tmp_path, monkeypatch):
    """What builds the tables reads the main score of a task in the files: `config.yaml`, for the tasks that have its score, then the YAML file of the task."""
    recipes, config = tmp_path / "recipes", tmp_path / "config.yaml"
    monkeypatch.setattr(paths, "RECIPES_DIR", str(recipes))
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    # Neither file is there: a copy of the tools reads the scores of a directory that has no recipe
    assert script_arguments.main_metric_in_the_files("cas-cls") is None and script_arguments.main_metric_in_the_files("mine-cls") is None
    (recipes / "fr" / "cas" / "yaml").mkdir(parents=True)
    (recipes / "fr" / "cas" / "yaml" / "cls.yaml").write_text("task: cas-cls\nmain_metric: macro_f1\n")
    (recipes / "fr" / "cas" / "yaml" / "pos.yaml").write_text("task: cas-pos\n")
    config.write_text("")
    assert script_arguments.main_metric_in_the_files("cas-cls") == "macro_f1" and script_arguments.main_metric_in_the_files("cas-pos") is None
    config.write_text("main_metric: accuracy\n")
    found = {task: script_arguments.main_metric_in_the_files(task) for task in ("cas-cls", "essai-cls", "mine-cls", "cas-pos", "clister-regr", "mine-something")}
    assert found == {"cas-cls": "accuracy", "essai-cls": "accuracy", "mine-cls": "accuracy", "cas-pos": None, "clister-regr": None, "mine-something": None}
    config.write_text("main_metric: overall_recall\n")
    assert script_arguments.main_metric_in_the_files("cas-cls") == "macro_f1" and script_arguments.main_metric_in_the_files("cas-pos") == "overall_recall"
    # A score that the YAML file of a task gives and that the task does not have
    (recipes / "fr" / "cas" / "yaml" / "pos.yaml").write_text("task: cas-pos\nmain_metric: weighted_f1\n")
    config.write_text("")
    with pytest.raises(script_arguments.NotAScore, match="`main_metric`: 'weighted_f1' is not a score of cas-pos, in "):
        script_arguments.main_metric_in_the_files("cas-pos")
    # What shows the scores of the runs of a command: the score that the command is given, when the task has it, or else the one of the files
    assert script_arguments.main_metric_shown("cas-cls", "accuracy") == "accuracy" and script_arguments.main_metric_shown("cas-cls", "overall_f1") == "macro_f1"
    assert script_arguments.main_metric_shown("cas-cls") == "macro_f1" and script_arguments.main_metric_shown("cas-pos") is None
    assert script_arguments.main_metric_shown("cas-pos", "overall_accuracy") == "overall_accuracy" and script_arguments.main_metric_shown("essai-cls") is None


def test_run_of_flaubert_that_scores_one_label_per_word_is_not_a_run_of_before():
    """A run of FlauBERT scored the label of each sub-token of a word until it said which one it scores: the runs of before keep their names, and a run of today has another one."""
    arguments = {"task": "cas-pos", "model": "flaubert/flaubert_base_uncased", "seed": 0, "epochs": 10, "train_ratio": 1.0}
    earlier = "DrBenchmark-cas-pos-b37685f37703670f"
    assert run_module.create_run_name(arguments) == run_module.create_run_name({**arguments, "label_of_a_word": None}) == earlier
    assert run_module.create_run_name({**arguments, "label_of_a_word": "first sub-token"}) == "DrBenchmark-cas-pos-db36fad8387cc8de"


def test_run_of_flaubert_says_that_it_scores_one_label_per_word(parse, models_file):
    """FlauBERT is given its words one by one, and each of their sub-tokens has a label: the run that fine-tunes it for a task that labels words says which one is the label of a word, and is named with it."""
    for model in ("flaubert/flaubert_base_uncased", "flaubert/flaubert_large_cased", "some/FlauBERT-of-mine"):
        for task in ("cas-pos", "quaero-ner_emea", "essai-ner_neg"):
            args = parse(task, "--seed", "1", model=model)
            assert args.label_of_a_word == "first sub-token"
            # The name of before is the one of the same arguments, without what the run says of the label of a word
            earlier = run_module.create_run_name({**vars(args), "label_of_a_word": None})
            assert run_module.create_run_name(args) != earlier and earlier == run_module.create_run_name(but(args, "label_of_a_word"))
    # It reads a text as the other models do for the other kinds of tasks: its runs say nothing, and keep their names
    for task in ("cas-cls", "morfitt-cls", "frenchmedmcqa-mcqa", "clister-regr"):
        args = parse(task, "--seed", "1", model="flaubert/flaubert_base_uncased")
        assert args.label_of_a_word is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "label_of_a_word"))
    # The tokenizer of another model says which word a sub-token comes from: its runs scored one label per word, and keep their names
    for model in (MODEL, "almanach/camembert-base", "another/model"):
        for task in ("cas-pos", "quaero-ner_emea"):
            args = parse(task, "--seed", "1", model=model)
            assert args.label_of_a_word is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "label_of_a_word"))
    # A decoder writes the labels of the words: no sub-token has one
    args = parse("cas-pos", "--seed", "1", "--architecture", "decoder", model="flaubert/a_decoder")
    assert args.label_of_a_word is None and run_module.create_run_name(args) == run_module.create_run_name(but(args, "label_of_a_word"))
    # The command that scores the runs and the one that reads their arguments ask the same function, which loads nothing that trains
    from drbenchmark.model import encoders
    assert encoders.word_by_word("flaubert/flaubert_base_uncased") and encoders.word_by_word("FlaubertTokenizer") and not encoders.word_by_word(MODEL)


def test_options_of_a_command_line_are_shown_as_they_are_typed(said, monkeypatch):
    """Under their names of today, without the YAML file of the task: what a run shows after the files that it reads."""
    typed = script_arguments.typed_options(["--config", "pos.yaml", "--subset", "pos", "--model_name", "some org/a model", "--seed", "3", "--learning_rate", "2e-5",
                                            "--offline", "False", "--keep_model", "true", "--devices", "cpu", "--epochs", "2"])
    # In the order of the help, with a value that has a space as a shell reads it
    assert typed == ["--model_name 'some org/a model'", "--seed 3", "--epochs 2", "--learning_rate 2e-05", "--subset pos", "--offline false", "--keep_model true", "--devices cpu"]
    assert script_arguments.typed_options(["--config", "pos.yaml"]) == []
    # An option that is typed under its earlier name is shown under the one of today
    assert script_arguments.typed_options(["--config", "pos.yaml", "--fewshot", "0.5"]) == ["--train_ratio 0.5"]
    # Without a command line, the one of the script
    monkeypatch.setattr(sys, "argv", ["pos.py", "--config", "pos.yaml", "--epochs", "2", "--devices", "2", "--strategy", "ddp"])
    assert script_arguments.typed_options() == ["--epochs 2", "--devices 2", "--strategy ddp"]


def test_earlier_name_of_the_proportion_is_not_shown(capsys):
    """The options that a script shows are the ones of today: the help of the option says the name that it had."""
    parser = argparse.ArgumentParser()
    names = script_arguments.add_arguments(parser)
    assert "train_ratio" in names and "fewshot" not in names
    usage = parser.format_help()
    assert re.search(r"^  --train_ratio TRAIN_RATIO$", usage, re.M) and not re.search(r"^  --fewshot", usage, re.M)
    assert "It was named --fewshot, which is still read." in " ".join(usage.split())
    # The earlier name is the one of its option: it is not read by what does not have the option
    parser = argparse.ArgumentParser()
    assert "train_ratio" not in script_arguments.add_arguments(parser, but=("config", "train_ratio"))
    with pytest.raises(SystemExit):
        parser.parse_args(["--fewshot", "0.5"])
    assert "unrecognized arguments: --fewshot 0.5" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["task", "dataset", "model_name", "epochs", "batch_size", "learning_rate", "weight_decay"])
def test_run_of_a_yaml_file_that_lacks_a_value_says_which_one(name, stores, tmp_path):
    """The YAML file of a recipe of one's own, where a line was forgotten: the run says which value it needs, in place of the error of what first reads it."""
    task = Task("cas-pos")
    lines = task.config_path.read_text().splitlines()
    assert sum(line.startswith(f"{name}:") for line in lines) == 1
    config = tmp_path / "pos.yaml"
    config.write_text("\n".join(line for line in lines if not line.startswith(f"{name}:")) + "\n")
    arguments = [f"--config={config}", "--seed", "1"] + ([] if name == "model_name" else ["--model_name", MODEL])

    with pytest.raises(script_arguments.Refused) as error:
        script_arguments.read_arguments(arguments)
    option = "" if name in ("task", "dataset") else f", or the command line with `--{name}`"
    assert str(error.value) == f"`{name}` is not given, and a run needs it: the YAML file of the task, {config}, gives it{option}."
    # The command line gives the values that it has an option for
    if name == "model_name":
        assert script_arguments.read_arguments([*arguments, "--model_name", MODEL])["model"] == MODEL
    elif option:
        assert script_arguments.read_arguments([*arguments, f"--{name}", "3"])[name] == 3


def test_yaml_file_that_is_empty_gives_no_value(stores, tmp_path):
    """A file that only has comments: the run asks for the first value that it needs, and `config.yaml` may be empty too."""
    config = tmp_path / "pos.yaml"
    config.write_text("# The hyper-parameters of the task\n")
    with pytest.raises(script_arguments.Refused, match="^`task` is not given, and a run needs it: the YAML file of the task, "):
        script_arguments.read_arguments([f"--config={config}", "--model_name", MODEL, "--seed", "1"])


def test_file_of_the_values_of_every_task_may_be_empty(stores, tmp_path, monkeypatch):
    """`config.yaml` without a value: a run has the ones of the YAML file of its task."""
    empty = tmp_path / "config.yaml"
    empty.write_text("# Nothing is changed for every task\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(empty))
    args = script_arguments.read_arguments([f"--config={Task('cas-pos').config_path}", "--model_name", MODEL, "--seed", "1"])
    assert (args["epochs"], args["offline"], args["max_position_embeddings"]) == (10, None, None)


GRADIENT_ACCUMULATION_TASKS = [task for task in ALL_TASKS if "gradient_accumulation_steps" in task.config]


def test_some_tasks_accumulate_gradients():
    """The tests below would check nothing if no YAML file set `gradient_accumulation_steps` any more."""
    assert {task.name for task in GRADIENT_ACCUMULATION_TASKS} == {"diamed-cls", "morfitt-cls", "deft2021-ner", "deft2021-cls"}


@pytest.mark.parametrize("task", GRADIENT_ACCUMULATION_TASKS, ids=task_ids)
def test_gradient_accumulation_of_the_yaml_file_is_kept(task, parse):
    assert task.config["gradient_accumulation_steps"] > 1
    assert parse(task).gradient_accumulation_steps == task.config["gradient_accumulation_steps"]


def test_gradient_accumulation_on_the_command_line_overrides_the_yaml_file(parse):
    assert parse("diamed-cls", "--gradient_accumulation_steps", "3").gradient_accumulation_steps == 3
    assert parse("cas-pos", "--gradient_accumulation_steps", "3").gradient_accumulation_steps == 3


@pytest.mark.parametrize(
    "task", [task for task in ALL_TASKS if task not in GRADIENT_ACCUMULATION_TASKS], ids=task_ids,
)
def test_no_gradient_accumulation_by_default(task, parse):
    """Without accumulation, the weights are updated after each batch."""
    assert parse(task).gradient_accumulation_steps == 1


@pytest.mark.parametrize("value", ["0", "-2"])
def test_gradient_accumulation_needs_at_least_one_batch(value, parse):
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        parse("cas-pos", "--gradient_accumulation_steps", value)


@pytest.mark.parametrize("line, name, written", [
    # Between quotes, without a dot, or a word: what a YAML file reads as a text
    ('gradient_accumulation_steps: "2"', "gradient_accumulation_steps", "'2'"),
    ("learning_rate: 1e-5", "learning_rate", "'1e-5'"),
    ('epochs: "3"', "epochs", "'3'"),
    ("batch_size: sixteen", "batch_size", "'sixteen'"),
    ('weight_decay: "0.01"', "weight_decay", "'0.01'"),
    ('max_position_embeddings: "512"', "max_position_embeddings", "'512'"),
    ('seed: "1"', "seed", "'1'"),
    # true and false, which Python takes for 1 and 0, and a list
    ("gradient_accumulation_steps: true", "gradient_accumulation_steps", "True"),
    ("epochs: [3]", "epochs", "[3]"),
])
def test_number_of_a_yaml_file_that_is_not_one_is_refused(line, name, written, parse, tmp_path, monkeypatch):
    """When the arguments are read, with what a YAML file does of such a value: not by an error of the libraries, once the model is loaded."""
    config = tmp_path / "config.yaml"
    config.write_text((REPO / "config.yaml").read_text() + f"\n{line}\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    with pytest.raises(ValueError) as error:
        # The seed of the file is the one that is read: the command line would give a number
        parse("cas-pos", *([] if name == "seed" else ["--seed", "1"]))
    assert str(error.value) == (f"`{name}` must be a number, got {written}: a YAML file reads a number as a text when it is written "
                                "between quotes, or without a dot as 1e-5, which is written 1.0e-5.")


@pytest.mark.parametrize("line, name", [
    ("batch_size: 16.0", "batch_size"),
    ("seed: 1.0", "seed"),
    ("gradient_accumulation_steps: 2.5", "gradient_accumulation_steps"),
    # The line of `config.yaml` that its comment says to change
    ("max_position_embeddings: 1024.0", "max_position_embeddings"),
])
def test_number_of_a_yaml_file_that_is_not_whole_is_refused(line, name, parse, tmp_path, monkeypatch):
    """A seed, a size or a length that is written with a dot: the libraries that train stop on it, each with an error of its own, once the model is loaded."""
    config = tmp_path / "config.yaml"
    config.write_text((REPO / "config.yaml").read_text() + f"\n{line}\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    with pytest.raises(ValueError) as error:
        parse("cas-pos", *([] if name == "seed" else ["--seed", "1"]))
    assert str(error.value) == f"`{name}` must be a whole number, got {line.split(': ')[1]}: a YAML file writes a whole number without a dot."
    # The command line, which makes numbers of what it reads, gives the run its number
    if name != "seed":
        assert getattr(parse("cas-pos", "--seed", "1", f"--{name}", "3"), name) == 3


def test_numbers_of_a_yaml_file_are_read_as_they_are_written(parse, tmp_path, monkeypatch):
    """With a dot or without one, and none at all for the ones that have a default value: nothing is refused of what a run can use."""
    config = tmp_path / "config.yaml"
    config.write_text((REPO / "config.yaml").read_text() + "\nlearning_rate: 1.0e-5\nweight_decay: 0\nepochs: 2.0\ngradient_accumulation_steps: 2\nmax_position_embeddings:\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    args = parse("cas-pos", "--seed", "1")
    assert (args.learning_rate, args.weight_decay, args.epochs, args.gradient_accumulation_steps, args.max_position_embeddings) == (1e-5, 0, 2.0, 2, None)
    assert script_arguments.is_number(3) and script_arguments.is_number(0.5) and script_arguments.is_number(3, whole=True)
    assert not script_arguments.is_number(0.5, whole=True) and not script_arguments.is_number("3") and not script_arguments.is_number(True)


@pytest.mark.parametrize("value, expected", [(None, True), ("true", True), ("false", False)])
def test_model_of_a_run_is_kept_unless_it_is_asked_not_to(value, expected, parse):
    args = parse("cas-pos", "--seed", "1", *(["--keep_model", value] if value else []))
    assert args.keep_model is expected


def test_what_is_kept_of_a_run_is_not_part_of_its_name(parse, tmp_path):
    """A run is the same one with or without its model: it is not computed twice."""
    kept = parse("cas-pos", "--seed", "1", "--run_dir", f"{tmp_path}/")
    not_kept = parse("cas-pos", "--seed", "1", "--run_dir", f"{tmp_path}/", "--keep_model", "false")
    assert kept.keep_model != not_kept.keep_model
    assert run_module.create_run_name(kept) == run_module.create_run_name(not_kept)
    assert run_module.get_run_path(kept) == run_module.get_run_path(not_kept)

    # Once it was computed without its model, it is not computed again to keep it
    open(run_module.get_run_path(not_kept), "w").close()
    with pytest.raises(SystemExit) as exit_info:
        parse("cas-pos", "--seed", "1", "--run_dir", f"{tmp_path}/")
    assert exit_info.value.code == 0


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_run_of_the_command_is_the_one_of_the_launcher(task, parse, monkeypatch, tmp_path):
    """The command starts the script of a task itself: its run has the arguments, hence the name, of the one of the launcher.

    The runs that the launchers computed are the ones that the command asks for: they are not computed again.
    """
    by_the_launcher = parse(task, "--seed", "3")
    monkeypatch.chdir(tmp_path)
    # What the command starts, without its program
    monkeypatch.setattr(sys, "argv", [*task.command(MODEL)[1:], "--seed", "3"])
    by_the_command = script_arguments.parse_args()
    assert by_the_command.config == str(task.config_path)
    assert but(by_the_command, "config") == but(by_the_launcher, "config")
    assert run_module.get_run_path(by_the_command) == run_module.get_run_path(by_the_launcher)


def test_name_of_a_run_is_stable(parse):
    """An unchanged configuration keeps the name of its run from one version of the code to the next.

    This is how a run already computed is recognised. The name is built from what the run
    computes: if this test fails, the change gives a new name to all the runs, even to the ones
    it does not affect, and they are all computed again. The value of `config.yaml` is given,
    for the test not to depend on that file.

    A run that trains its model says what its seed draws, since its seed draws the order of its
    examples and what its training drops: it is another run than the one of before, whose name is the
    one of the same arguments without it, as since the first scripts.
    """
    args = parse("cas-pos", "--seed", "0", "--max_position_embeddings", "512")
    assert run_module.create_run_name(args) == "DrBenchmark-cas-pos-d6e5ceddfd323fba"
    assert run_module.create_run_name(but(args, "seed_draws")) == "DrBenchmark-cas-pos-9eeabbd198d738d8"


@pytest.mark.parametrize("value, expected", [
    ("True", True), ("true", True), ("yes", True), ("1", True),
    ("False", False), ("false", False), ("no", False), ("0", False),
])
def test_offline_mode_on_the_command_line(value, expected, parse, monkeypatch):
    """`--offline` overrides `config.yaml`, in both directions."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    args = parse("cas-pos", "--offline", value)
    assert args.offline is expected
    assert ("HF_HUB_OFFLINE" in os.environ) is expected
    if not expected:
        # The model is downloaded from the Hub: its name is kept as it is
        assert args.model_name == MODEL


def test_offline_mode_needs_a_boolean(parse, capsys):
    with pytest.raises(SystemExit) as exit_info:
        parse("cas-pos", "--offline", "maybe")
    assert exit_info.value.code == 2
    assert "expected true or false" in capsys.readouterr().err


def test_run_is_given_the_tasks_that_its_model_is_tested_on(parse, models_file, tmp_path, monkeypatch):
    """`--test`: tasks of the kind of the one of the run, whose test set its model is also evaluated on. The run is the one that it was, under its name."""
    from drbenchmark.task import registry as tasks

    alone = parse("cas-pos", "--seed", "1")
    tested = parse("cas-pos", "--seed", "1", "--test", "essai-pos", "quaero-ner_emea", "cas-pos", "essai-pos")
    # Each task once, in the order they are named, without the one of the run: its test set is the one that the run is evaluated on
    assert alone.test is None and tested.test == ["essai-pos", "quaero-ner_emea"] and but(tested, "test") == but(alone, "test")
    assert run_module.create_run_name(tested) == run_module.create_run_name(alone) == run_module.create_run_name(but(alone, "test"))
    assert run_module.get_run_path(tested) == run_module.get_run_path(alone) and "trained_on" not in vars(tested)
    assert parse("cas-pos", "--seed", "1", "--test", "cas-pos").test is None
    monkeypatch.chdir(REPO)
    assert origins_of("cas-pos", "--seed", "1", "--test", "essai-pos")[1]["test"] == "command line"
    assert "test" not in origins_of("cas-pos", "--seed", "1", "--test", "cas-pos")[1] and "test" not in origins_of("cas-pos", "--seed", "1")[1]
    # What a run shows of the options that it was typed with: the tasks as they were typed
    monkeypatch.setattr(sys, "argv", ["pos.py", "--config", "pos.yaml", "--test", "essai-pos", "cas-pos", "--epochs", "2"])
    assert script_arguments.typed_options() == ["--epochs 2", "--test essai-pos cas-pos"]

    for task, options, model, said in (
        ("cas-pos", ("--test", "essai-pos", "nothing"), MODEL, "`test`: nothing: not a task of the benchmark. " + tasks.its_tasks()),
        ("cas-pos", ("--test", "essai-pos", "cas-cls"), MODEL,
         "`test`: cas-cls is not a task of the kind of cas-pos. The model of a run is evaluated on the test set of a task of its kind."),
        ("cas-pos", ("--test", "clister-regr", "essai-pos", "frenchmedmcqa-mcqa"), MODEL,
         "`test`: clister-regr, frenchmedmcqa-mcqa are not tasks of the kind of cas-pos. The model of a run is evaluated on the test set of a task of its kind."),
        # One class and several labels are two kinds: the name of a task of the benchmark says which
        ("cas-cls", ("--test", "morfitt-cls"), MODEL, "`test`: morfitt-cls is not a task of the kind of cas-cls. The model of a run is evaluated on the test set of a task of its kind."),
        # A decoder that is only asked has nothing of its own to test: neither examples that it shows, nor weights that it trained
        ("frenchmedmcqa-mcqa", ("--test", "mediqal-mcqa_mcqm", "frenchmedmcqa-mcqa"), "Writer", "`--test mediqal-mcqa_mcqm`: a `zero_shot` run shows no example to its model and trains nothing. It has nothing of its own to test on another task: a run of this task asks the same model. A decoder is tested on another task after the examples that its run shows, `one_shot` and `few_shot`, or once it is trained."),
        ("frenchmedmcqa-mcqa", ("--test", "mediqal-mcqa_mcqm", "--shots", "0"), "Writer", "`--test mediqal-mcqa_mcqm`: a `zero_shot` run shows no example to its model and trains nothing. It has nothing of its own to test on another task: a run of this task asks the same model. A decoder is tested on another task after the examples that its run shows, `one_shot` and `few_shot`, or once it is trained."),
    ):
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of(task, "--seed", "1", *options, model=model)
        assert str(refused.value) == said, options
    # A decoder is tested with what its run asks with: the examples that it shows, or what it trained
    for options in (("--shots", "1"), ("--shots", "3"), ("--method", "few_shot"), ("--method", "lora"), ("--method", "dora"), ("--method", "full_finetuning")):
        args, origins = origins_of("frenchmedmcqa-mcqa", "--seed", "1", "--test", "mediqal-mcqa_mcqm", "frenchmedmcqa-mcqa", *options, model="Writer")
        assert (args["architecture"], args["test"], origins["test"]) == ("decoder", ["mediqal-mcqa_mcqm"], "command line"), options
    # Tasks of one kind whatever their corpus: the labels of words, a score, questions
    assert origins_of("deft2021-cls", "--seed", "1", "--test", "morfitt-cls")[0]["test"] == ["morfitt-cls"]
    assert origins_of("clister-regr", "--seed", "1", "--test", "deft2020-regr")[0]["test"] == ["deft2020-regr"]
    assert origins_of("quaero-ner_emea", "--seed", "1", "--test", "cas-pos", "e3c-ner_clinical")[0]["test"] == ["cas-pos", "e3c-ner_clinical"]

    # What `config.yaml` names is for every run: each of them takes the tasks of its kind, a decoder leaves them, and a task alone is a list of one
    config = tmp_path / "config.yaml"
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    config.write_text("offline: True\nmax_position_embeddings: 512\ntest: [essai-pos, essai-cls, cas-pos]\n")
    args, origins = origins_of("cas-pos", "--seed", "1")
    assert (args["test"], origins["test"]) == (["essai-pos"], str(config)) and origins_of("cas-cls", "--seed", "1")[0]["test"] == ["essai-cls"]
    args, origins = origins_of("clister-regr", "--seed", "1")
    assert args["test"] is None and "test" not in origins
    args, origins = origins_of("cas-cls", "--seed", "1", model="Writer")
    assert args["test"] is None and "test" not in origins and args["method"] == "zero_shot"
    # The run of a decoder that shows examples, or that trains it, takes them as the run of an encoder does
    args, origins = origins_of("cas-cls", "--seed", "1", "--shots", "2", model="Writer")
    assert (args["test"], origins["test"]) == (["essai-cls"], str(config))
    assert origins_of("cas-cls", "--seed", "1", "--method", "lora", model="Writer")[0]["test"] == ["essai-cls"]
    config.write_text("offline: True\nmax_position_embeddings: 512\ntest: essai-pos\n")
    assert origins_of("cas-pos", "--seed", "1")[0]["test"] == ["essai-pos"]
    # The command line takes its place, and a name that is not one of a task is refused wherever it is
    assert origins_of("cas-pos", "--seed", "1", "--test", "quaero-ner_emea")[0]["test"] == ["quaero-ner_emea"]
    for value, said in (("nothing", "`test`: nothing: not a task of the benchmark. Its tasks are: "), ("3", "`test` must be the names of tasks, got 3."),
                        ("[essai-pos, 3]", "`test` must be the names of tasks, got ['essai-pos', 3]."), ("[]", "`test` must be the names of tasks, got [].")):
        config.write_text(f"offline: True\nmax_position_embeddings: 512\ntest: {value}\n")
        with pytest.raises(script_arguments.Refused) as refused:
            origins_of("cas-pos", "--seed", "1")
        assert str(refused.value).startswith(said), value
    # The YAML file of a task names the ones of this task: another kind is refused there
    config.write_text("offline: True\nmax_position_embeddings: 512\n")
    file, command_line = file_of_a_task(tmp_path, "cas-pos", test=["essai-pos"])
    assert arguments_of(*command_line, "--seed", "1")[0]["test"] == ["essai-pos"]
    file, command_line = file_of_a_task(tmp_path, "cas-pos", test=["essai-cls"])
    with pytest.raises(script_arguments.Refused, match="`test`: essai-cls is not a task of the kind of cas-pos."):
        arguments_of(*command_line, "--seed", "1")
