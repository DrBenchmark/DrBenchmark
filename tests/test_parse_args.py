"""Tests of `drbenchmark.train.arguments` and `drbenchmark.train.run`: command line of a script, and names of the runs."""

import os
import re
import subprocess
import sys

import pytest
import yaml

from helpers import ALL_TASKS, RECIPES, REPO, Task, relative_path, use_stores

from drbenchmark import paths
from drbenchmark.train import arguments as script_arguments, run as run_module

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
    It is started from `cwd`: from its `scripts/` directory by default.
    """
    def parse(task, *extra_args, model=MODEL, cwd=None):
        if isinstance(task, str):
            task = Task(task)
        script = task.script if cwd is None else relative_path(task.scripts_dir / task.script, cwd)
        monkeypatch.chdir(task.scripts_dir if cwd is None else cwd)
        monkeypatch.setattr(sys, "argv", [script, *task.script_args(model, cwd), *extra_args])
        return script_arguments.parse_args()

    return parse


@pytest.fixture
def starting_directories(tmp_path):
    """Directories a script can be started from, other than its `scripts/` directory."""
    def directories(task):
        other_recipe = "essai" if task.recipe != "essai" else "cas"
        return {
            "the root of the repository": REPO,
            "a directory out of the repository": tmp_path,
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


def test_yaml_file_gives_the_default_values(parse):
    task = Task("cas-pos")
    args = parse(task)
    for name in ("epochs", "batch_size", "weight_decay", "learning_rate", "fewshot"):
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
    for name, value in GLOBAL_CONFIG.items():
        assert getattr(args, name) == value, name


def test_command_line_overrides_the_yaml_file(parse):
    args = parse(
        "cas-pos",
        "--epochs", "3", "--batch_size", "2", "--learning_rate", "0.5", "--weight_decay", "0.25",
        "--seed", "7", "--fewshot", "0.5", "--max_position_embeddings", "128", "--run_dir", "/tmp/somewhere/",
    )
    assert (args.epochs, args.batch_size, args.learning_rate, args.weight_decay) == (3, 2, 0.5, 0.25)
    assert (args.seed, args.fewshot, args.max_position_embeddings) == (7, 0.5, 128)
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
                          ("--gradient_accumulation_steps", "2"), ("--fewshot", "0.5"), ("--max_train_samples", "4"),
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
    assert capsys.readouterr().out.startswith(f"This configuration was already computed (seed: 1, model: {MODEL}).\n")
    # The run of another task, or with another seed, is not this one
    assert parse("cas-cls", "--seed", "1").seed == 1 and parse("cas-pos", "--seed", "2").seed == 2


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_run_already_computed_is_skipped_before_the_libraries_are_loaded(task, parse, tmp_path):
    """Loading torch and transformers takes seconds: the script of a run whose results exist stops before."""
    options = ["--seed", "0", "--run_dir", f"{tmp_path}/"]
    # The results of the run, where its script looks for them
    open(run_module.get_run_path(parse(task, *options)), "w").close()

    # The script, as the command that trains starts it: from any directory
    program, *arguments = task.command(MODEL)
    completed = subprocess.run(
        [program, "-X", "importtime", *arguments, *options], cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.startswith(f"This configuration was already computed (seed: 0, model: {MODEL}).\n")
    imported = {line.split("|")[-1].strip().split(".")[0] for line in completed.stderr.splitlines() if line.startswith("import time:")}
    assert "yaml" in imported and not imported & {"torch", "transformers", "datasets", "numpy"}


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
    assert sorted(run_module.NOT_IN_RUN_NAME) == ["config", "data_dir", "hub_model_name", "keep_model", "model_name", "offline", "output_dir", "run_dir"]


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


@pytest.mark.parametrize("spelling", ["./../yaml/pos.yaml", "../yaml/../yaml/pos.yaml", "absolute"])
def test_run_is_the_same_however_the_yaml_file_is_given(spelling, parse, monkeypatch):
    """The launchers give `<their directory>/../yaml/<file>.yaml`, the command gives the whole path: the run must keep its name."""
    task = Task("cas-pos")
    reference = parse(task, "--seed", "1")

    config = str(task.config_path) if spelling == "absolute" else spelling
    monkeypatch.setattr(sys, "argv", [f"./{task.script}", f"--config={config}", f"--model={MODEL}", "--seed", "1"])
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

    # The same directories, typed from `scripts/`, give the same arguments
    from_scripts = [relative_path(tmp_path / path, task.scripts_dir) for path in ("data", "results", "models")]
    same = parse(task, "--seed", "1", "--data_dir", from_scripts[0] + "/", "--run_dir", from_scripts[1],
                 "--output_dir", from_scripts[2] + "/")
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


def test_fewshot_and_max_train_samples_are_exclusive(parse):
    with pytest.raises(ValueError):
        parse("cas-pos", "--fewshot", "0.5", "--max_train_samples", "10")
    assert parse("cas-pos", "--max_train_samples", "10").max_train_samples == 10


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
    """
    args = parse("cas-pos", "--seed", "0", "--max_position_embeddings", "512")
    assert run_module.create_run_name(args) == "DrBenchmark-cas-pos-9eeabbd198d738d8"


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
