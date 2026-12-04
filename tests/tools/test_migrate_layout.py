"""Tests of the tool that moves the runs, the corpora and the models of the earlier layout: `migrate-layout`.

Before the package `drbenchmark`, each recipe had its data, its results and its kept models, and the
name of a run depended on where its files were. The results of the earlier scripts are written
by hand here, with the arguments that these scripts wrote.
"""

import datetime
import json
import os
import shutil
import sys

import pytest

import synthetic
from helpers import REPO, Task, copy_package, python_m, read_json, run_tool, use_repository

from drbenchmark.corpus import store as corpus_store
from drbenchmark.model import store as model_store
from drbenchmark.tools.runs import migrate_layout
from drbenchmark.train import arguments as script_arguments, run as run_module, runs as runs_reader

MODEL = "Dr-BERT/DrBERT-7GB"
COPY = "../../../models/dr-bert_drbert-7gb"
# The arguments that the results of the last scripts of the earlier layout have: `fewshot` is what `train_ratio` was named
EARLIER_ARGUMENTS = (
    "epochs", "model_name", "batch_size", "weight_decay", "learning_rate", "output_dir", "run_dir", "data_dir", "subset", "fewshot", "task", "dataset",
    "offline", "max_position_embeddings", "config", "seed", "gradient_accumulation_steps", "max_train_samples", "max_val_samples", "max_test_samples",
    "keep_model", "hub_model_name",
)


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """A repository of the earlier layout: the recipes, and nothing of what the toolkit writes."""
    root = tmp_path / "repository"
    root.mkdir()
    shutil.copy(REPO / "config.yaml", root)
    # The recipes of the repository, without what a repository that was updated may still have next to them: the directory that a recipe
    # left when it moved, with the bytecode of its scripts
    (root / "recipes").mkdir()
    shutil.copy(REPO / "recipes" / "README.md", root / "recipes")
    shutil.copytree(REPO / "recipes" / "fr", root / "recipes" / "fr", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    (root / "models.yaml").write_text(f"DrBERT-FS: {MODEL}\n")
    use_repository(monkeypatch, root)
    return root


@pytest.fixture
def migrate(repository, monkeypatch, capsys):
    """Run the tool in the repository of the test: the lines that it prints."""
    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["migrate-layout", *arguments])
        capsys.readouterr()
        migrate_layout.main()
        return capsys.readouterr().out.splitlines()

    return run


def arguments_now(monkeypatch, task_name, model, *options):
    """The arguments of a run of a task, as the script of the task reads them now."""
    task = Task(task_name)
    monkeypatch.setattr(sys, "argv", [*task.command(model)[1:], *options])
    return vars(script_arguments.parse_args())


def name_before(arguments):
    """The name that a run of the earlier scripts has now, from the arguments of the run of today: the one of a run that does not say what its seed draws.

    The earlier scripts trained every run with the order of the examples and the dropout of one
    seed. A run of today says that its seed draws them: it is another run, under another name.
    """
    assert arguments["seed_draws"] == run_module.ORDER_AND_DROPOUT
    return run_module.create_run_name({**arguments, "seed_draws": None})


def earlier_results(repository, arguments, name, model_name, hub_model_name=..., kept=True, **changes):
    """Write the results of a run as the earlier scripts did, in the recipe of its task, with the model that it kept.

    `arguments` are the ones that the run has now: the earlier scripts wrote the same ones for what
    a run computes, and their own for where its files were.
    """
    recipe = repository / "recipes" / arguments["task"].split("-")[0]
    hyperparameters = {key: arguments[script_arguments.RENAMED.get(key, key)] for key in EARLIER_ARGUMENTS}
    hyperparameters.update(
        config=f"../yaml/{os.path.basename(arguments['config'])}", output_dir="../save_models", run_dir="../runs/", data_dir="../data/",
        model_name=model_name, hub_model_name=hub_model_name, **changes)
    if hub_model_name is ...:
        # The first scripts did not write the name of the model on the Hub
        del hyperparameters["hub_model_name"]
    for key, value in list(hyperparameters.items()):
        if value is ...:
            del hyperparameters[key]
    results = {
        "model_name": f"../save_models/{name}_best_model" if kept is not None else None,
        "metrics": {"overall_f1": 0.75, "overall_accuracy": 0.875},
        "hyperparameters": hyperparameters,
        "predictions": {"identifiers": ["0"], "real_labels": [[1]], "system_predictions": [[2]]},
        "trainer_state": {"best_metric": 0.5, "log_history": [{"eval_f1": 0.5}]},
    }
    # Where the earlier layout had the recipe: its files of today are in the directory of its language
    (recipe / "runs").mkdir(parents=True, exist_ok=True)
    if kept:
        model = recipe / "save_models" / f"{name}_best_model"
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"weights of " + name.encode())
    path = recipe / "runs" / f"{name}.json"
    path.write_text(json.dumps(results))
    return path


def tree(directory):
    return sorted(str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file())


# ---------------------------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------------------------

WAYS_TO_WRITE_THE_MODEL = {
    "with the network": {"model_name": MODEL, "hub_model_name": MODEL, "offline": False},
    "without the network": {"model_name": COPY, "hub_model_name": MODEL, "offline": True},
    "without the network, by scripts that did not write its name": {"model_name": COPY, "offline": True},
    "with the network, by the first scripts": {"model_name": MODEL, "offline": False},
}


@pytest.mark.parametrize("way", WAYS_TO_WRITE_THE_MODEL)
@pytest.mark.parametrize("task_name, options", [
    ("cas-pos", ["--seed", "3"]),
    ("e3c-ner_clinical", ["--seed", "0", "--epochs", "2", "--train_ratio", "0.5"]),
    ("morfitt-cls", ["--seed", "1", "--max_position_embeddings", "128", "--batch_size", "4"]),
])
def test_moved_run_has_the_name_of_a_run_of_before(task_name, options, way, repository, migrate, monkeypatch):
    """A run that is moved has the name that the scripts give now to a run of before, whatever wrote its model: the same arguments, without what a run of today says of its seed.

    The command that trains does not take it for the run of today, which draws the order of its
    examples and what its training drops with its seed: it computes this one.
    """
    now = arguments_now(monkeypatch, task_name, MODEL, *options)
    earlier_results(repository, now, "DrBenchmark-earlier-name", **WAYS_TO_WRITE_THE_MODEL[way])

    migrate("--move")
    assert tree(repository / "runs") == [f"{task_name}/{name_before(now)}.json"]
    assert name_before(now) != run_module.create_run_name(now) and not os.path.exists(run_module.get_run_path(now))
    # The script of the run of today does not stop on it
    assert arguments_now(monkeypatch, task_name, MODEL, *options) == now
    # The run of before is the one that a script of before the seed drew anything else would look for: it is not computed again by such a script
    assert os.path.isfile(os.path.join(now["run_dir"], f"{name_before(now)}.json"))


def test_run_of_the_first_scripts_has_the_name_of_a_run_of_before(repository, migrate, monkeypatch):
    """They had neither the options that came later, nor numbers for what their YAML files wrote `1e-5`."""
    now = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "2")
    assert (now["learning_rate"], now["gradient_accumulation_steps"], now["max_train_samples"]) == (1e-5, 1, None)
    earlier_results(
        repository, now, "DrBenchmark-first-scripts", MODEL, learning_rate="1e-5", weight_decay="0.01", gradient_accumulation_steps=...,
        max_train_samples=..., max_val_samples=..., max_test_samples=..., keep_model=...)
    migrate("--move")
    assert tree(repository / "runs") == [f"cas-pos/{name_before(now)}.json"]


@pytest.mark.parametrize("in_the_repository", [True, False])
def test_run_of_a_model_that_is_a_directory_keeps_its_model(in_the_repository, repository, migrate, monkeypatch, tmp_path):
    """The scripts ran in the directory of the scripts of their recipe: the path of a model was written from there."""
    directory = (repository if in_the_repository else tmp_path) / "my_models" / "tiny"
    directory.mkdir(parents=True)
    now = arguments_now(monkeypatch, "cas-pos", str(directory), "--seed", "0")
    assert now["model"] == ("my_models/tiny" if in_the_repository else str(directory)) and now["hub_model_name"] is None

    written = "../../../my_models/tiny" if in_the_repository else str(directory)
    earlier_results(repository, now, "DrBenchmark-directory", written, None)
    migrate("--move")
    (results,) = (repository / "runs" / "cas-pos").glob("*.json")
    assert results.stem == name_before(now)
    assert read_json(results)["hyperparameters"]["model"] == now["model"]


def test_results_and_kept_model_are_moved(repository, migrate, monkeypatch):
    now = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "0")
    earlier = earlier_results(repository, now, "DrBenchmark-cas-pos-0123456789abcdef", COPY, MODEL)
    before = read_json(earlier)
    name = name_before(now)

    assert migrate("--move") == [
        "runs:",
        f"  recipes/cas/runs/DrBenchmark-cas-pos-0123456789abcdef.json -> runs/cas-pos/{name}.json (with its model, models/fine_tuned/cas-pos/{name})",
        "Moved: 1 runs, 0 corpora, 0 copies of models, 0 YAML files.",
        "Removed recipes/cas: nothing was left there, and these recipes are in recipes/fr/.",
    ]
    # Nothing is left of the earlier layout: the directory that it had for the recipe is removed with what was moved from it, and the
    # recipe is in the directory of its language, with what a file browser left in the recipe that it is a copy of
    assert not (repository / "recipes" / "cas").exists()
    assert sorted(path.name for path in (repository / "recipes" / "fr" / "cas").iterdir() if not path.name.startswith(".")) == [
        "README.md", "prompts", "run_cls.sh", "run_ner_neg.sh", "run_ner_spec.sh", "run_pos.sh", "scripts", "yaml"]
    assert sorted(path.name for path in (repository / "recipes").iterdir() if not path.name.startswith(".")) == ["README.md", "fr"]
    assert tree(repository / "runs") == [f"cas-pos/{name}.json"]
    assert tree(repository / "models") == [f"fine_tuned/cas-pos/{name}/config.json", f"fine_tuned/cas-pos/{name}/model.safetensors"]
    assert (repository / "models" / "fine_tuned" / "cas-pos" / name / "model.safetensors").read_bytes() == b"weights of DrBenchmark-cas-pos-0123456789abcdef"

    after = read_json(repository / "runs" / "cas-pos" / f"{name}.json")
    # The model that the run fine-tuned, where its results were, and its kept model from the directory of the results
    assert after.pop("migrated_from") == "recipes/cas/runs/DrBenchmark-cas-pos-0123456789abcdef.json"
    assert after["hyperparameters"].pop("model") == MODEL
    assert after.pop("model_name") == f"../../models/fine_tuned/cas-pos/{name}"
    assert before.pop("model_name") == "../save_models/DrBenchmark-cas-pos-0123456789abcdef_best_model"
    # What the run computed is as it was
    assert after == before

    run = runs_reader.read_run(str(repository / "runs" / "cas-pos" / f"{name}.json"))
    assert (run.task, run.model, run.seed, run.missing) == ("cas-pos", MODEL, 0, None)
    assert run.model_dir == str(repository / "models" / "fine_tuned" / "cas-pos" / name)
    assert [found.path for found in runs_reader.read_runs("cas-pos", MODEL)] == [run.path]


def test_nothing_is_moved_unless_it_is_asked(repository, migrate, monkeypatch):
    now = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "0")
    earlier_results(repository, now, "DrBenchmark-earlier", MODEL, MODEL)
    before = tree(repository)
    name = name_before(now)

    lines = migrate()
    assert lines == [
        "runs:",
        f"  recipes/cas/runs/DrBenchmark-earlier.json -> runs/cas-pos/{name}.json (with its model, models/fine_tuned/cas-pos/{name})",
        "To move: 1 runs, 0 corpora, 0 copies of models, 0 YAML files. Nothing was moved: give --move to move them.",
    ]
    assert tree(repository) == before

    # Once it is moved, there is nothing left to move
    migrate("--move")
    assert migrate() == migrate("--move") == ["Nothing to move: no run, corpus or model of the earlier layout."]


def test_run_computed_with_and_without_the_network_is_one_run(repository, migrate, monkeypatch):
    """Their earlier names were not the same: they are the same run now, and the second one is left where it is."""
    now = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "0")
    earlier_results(repository, now, "DrBenchmark-a-with-the-network", MODEL, MODEL, offline=False)
    second = earlier_results(repository, now, "DrBenchmark-b-without-the-network", COPY, MODEL, offline=True)
    name = name_before(now)

    lines = migrate("--move")
    assert lines[-3:] == [
        "left where they are:",
        "  recipes/cas/runs/DrBenchmark-b-without-the-network.json: it is the same run as recipes/cas/runs/DrBenchmark-a-with-the-network.json",
        "Moved: 1 runs, 0 corpora, 0 copies of models, 0 YAML files.",
    ]
    assert tree(repository / "runs") == [f"cas-pos/{name}.json"]
    assert second.is_file() and (repository / "recipes" / "cas" / "save_models" / "DrBenchmark-b-without-the-network_best_model" / "config.json").is_file()
    # It is said again, of the run that was moved
    assert migrate("--move")[:2] == [
        "left where they are:", f"  recipes/cas/runs/DrBenchmark-b-without-the-network.json: it is the same run as runs/cas-pos/{name}.json"]


def test_run_whose_model_is_not_known_is_left(repository, migrate, monkeypatch):
    """The copy of a model had its name in lower case: without the name of the model, the run would get another name than the one it has now."""
    now = arguments_now(monkeypatch, "cas-pos", "Other-Org/Other-Model", "--seed", "0")
    earlier = earlier_results(repository, now, "DrBenchmark-unknown-model", "../../../models/other-org_other-model", offline=True)
    assert migrate("--move") == [
        "left where they are:",
        "  recipes/cas/runs/DrBenchmark-unknown-model.json: its model, ../../../models/other-org_other-model, is the copy of a model whose name on "
        "the HuggingFace Hub is not known: add this name to models.yaml",
        "Nothing to move: no run, corpus or model of the earlier layout, but what is left where it is.",
    ]
    assert earlier.is_file() and not (repository / "runs").exists()

    (repository / "models.yaml").write_text(f"DrBERT-FS: {MODEL}\nOther: Other-Org/Other-Model\n")
    migrate("--move")
    assert tree(repository / "runs") == [f"cas-pos/{name_before(now)}.json"]


def test_name_of_a_model_is_the_one_that_another_run_wrote(repository, migrate, monkeypatch):
    (repository / "models.yaml").unlink()
    now = arguments_now(monkeypatch, "cas-pos", "Other-Org/Other-Model", "--seed", "0")
    earlier_results(repository, now, "DrBenchmark-without-its-name", "../../../models/other-org_other-model", offline=True)
    other = arguments_now(monkeypatch, "cas-cls", "Other-Org/Other-Model", "--seed", "0")
    earlier_results(repository, other, "DrBenchmark-with-its-name", "../../../models/other-org_other-model", "Other-Org/Other-Model", offline=True)
    migrate("--move")
    # The run of a classification of before did not say which epoch it kept either: it is moved under the name of a run that says
    # neither, which is not the run of today, whose model is the one of the epoch of the highest weighted F1
    before = {**other, "kept_epoch": None, "seed_draws": None}
    assert other["kept_epoch"] == "highest weighted_f1" and run_module.create_run_name(before) != run_module.create_run_name({**other, "seed_draws": None})
    assert tree(repository / "runs") == [f"cas-cls/{run_module.create_run_name(before)}.json", f"cas-pos/{name_before(now)}.json"]


def test_runs_without_their_model_are_moved(repository, migrate, monkeypatch):
    not_kept = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "0")
    earlier_results(repository, not_kept, "DrBenchmark-not-kept", MODEL, MODEL, kept=None)
    removed = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "1")
    earlier_results(repository, removed, "DrBenchmark-removed", MODEL, MODEL, kept=False)

    lines = migrate("--move")
    names = [name_before(arguments) for arguments in (not_kept, removed)]
    assert lines[1:3] == [
        f"  recipes/cas/runs/DrBenchmark-not-kept.json -> runs/cas-pos/{names[0]}.json (its model was not kept)",
        f"  recipes/cas/runs/DrBenchmark-removed.json -> runs/cas-pos/{names[1]}.json (its model is not there any more)",
    ]
    first, second = (runs_reader.read_run(str(repository / "runs" / "cas-pos" / f"{name}.json")) for name in names)
    assert (first.model_dir, first.missing) == (None, "not kept (--keep_model false)")
    assert (second.model_dir, second.missing) == (None, "not here")
    assert not (repository / "models").exists()


def test_model_that_was_kept_out_of_the_recipe_stays_there(repository, migrate, monkeypatch, tmp_path):
    """A run that was asked to keep its model somewhere else: the results name it where it is."""
    now = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "0")
    earlier = earlier_results(repository, now, "DrBenchmark-elsewhere", MODEL, MODEL, kept=False)
    elsewhere = tmp_path / "scratch" / "DrBenchmark-elsewhere_best_model"
    elsewhere.mkdir(parents=True)
    (elsewhere / "config.json").write_text("{}")
    results = read_json(earlier)
    results["model_name"] = str(elsewhere)
    earlier.write_text(json.dumps(results))

    name = name_before(now)
    assert migrate("--move")[1] == f"  recipes/cas/runs/DrBenchmark-elsewhere.json -> runs/cas-pos/{name}.json (its model stays in {elsewhere})"
    run = runs_reader.read_run(str(repository / "runs" / "cas-pos" / f"{name}.json"))
    assert run.model_dir == str(elsewhere) and (elsewhere / "config.json").is_file()


def test_model_of_results_that_were_copied_from_another_machine_is_found(repository, migrate, monkeypatch):
    """Results that name their model by a whole path, which is not there: the model is the one that the recipe has under the name of the run."""
    now = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "0")
    earlier = earlier_results(repository, now, "DrBenchmark-copied", MODEL, MODEL)
    results = read_json(earlier)
    results["model_name"] = "/scratch/someone/DrBenchmark/recipes/cas/save_models/DrBenchmark-copied_best_model"
    earlier.write_text(json.dumps(results))

    name = name_before(now)
    assert migrate("--move")[1] == f"  recipes/cas/runs/DrBenchmark-copied.json -> runs/cas-pos/{name}.json (with its model, models/fine_tuned/cas-pos/{name})"
    run = runs_reader.read_run(str(repository / "runs" / "cas-pos" / f"{name}.json"))
    assert run.model_dir == str(repository / "models" / "fine_tuned" / "cas-pos" / name) and run.missing is None
    assert not (repository / "recipes" / "cas" / "save_models").exists()


def test_what_is_not_the_results_of_a_run_is_left(repository, migrate):
    runs = repository / "recipes" / "cas" / "runs"
    runs.mkdir(parents=True)
    (runs / "notes.json").write_text('{"about": "these runs"}')
    (runs / "broken.json").write_text("{")
    (runs / "README.txt").write_text("my runs")
    assert migrate("--move") == ["Nothing to move: no run, corpus or model of the earlier layout."]
    assert sorted(path.name for path in runs.iterdir()) == ["README.txt", "broken.json", "notes.json"]


# ---------------------------------------------------------------------------------------------
# The corpora
# ---------------------------------------------------------------------------------------------

def earlier_dataset(repository, recipe, subset, dataset=None):
    """Save a dataset where the earlier command saved it: `recipes/<recipe>/data/local_hf_<subset>/`."""
    path = repository / "recipes" / recipe / "data" / f"local_hf_{subset}"
    (dataset or synthetic.dataset_of(recipe, subset)).save_to_disk(str(path))
    return path


def test_datasets_of_the_recipes_become_corpora(repository, migrate):
    earlier_dataset(repository, "cas", "pos")
    earlier_dataset(repository, "diamed", None)
    earlier_dataset(repository, "deft2019", None)
    os.makedirs(repository / "recipes" / "mine" / "yaml")
    earlier_dataset(repository, "mine", "v1", synthetic.dataset_of("cas", "cls"))
    files = tree(repository / "recipes" / "cas" / "data" / "local_hf_pos")
    # The files of the distribution of DEFT-2019, which the earlier command read in the same directory, are not a dataset
    (repository / "recipes" / "deft2019" / "data" / "distribution-corpus.txt").write_text("the split of each document")

    lines = migrate("--move")
    assert lines == [
        "corpora:",
        "  recipes/cas/data/local_hf_pos -> corpora/cas/pos",
        "  recipes/deft2019/data/local_hf_None -> corpora/deft2019/default",
        "  recipes/diamed/data/local_hf_None -> corpora/diamed/default",
        "  recipes/mine/data/local_hf_v1 -> corpora/mine/v1",
        "Moved: 0 runs, 4 corpora, 0 copies of models, 0 YAML files.",
        "Removed recipes/cas, recipes/diamed: nothing was left there, and these recipes are in recipes/fr/.",
    ]
    # The dataset is moved as it is, and its manifest says what is known of it
    assert tree(repository / "corpora" / "cas" / "pos" / "dataset") == files
    today = datetime.date.today().isoformat()
    manifests = {(corpus, subset): manifest for corpus, subset, manifest in corpus_store.saved_corpora()}
    assert sorted(manifests) == [("cas", "pos"), ("deft2019", "default"), ("diamed", "default"), ("mine", "v1")]
    assert {name: manifests["cas", "pos"][name] for name in ("corpus", "subset", "source", "saved", "splits")} == {
        "corpus": "CAS", "subset": "pos", "source": {"type": "hub", "repository": "DrBenchmark/CAS", "revision": None}, "saved": today,
        "splits": {"train": 12, "validation": 6, "test": 6}}
    assert manifests["diamed", "default"]["subset"] is None
    assert manifests["deft2019", "default"]["source"] == {"type": "files", "converter": "deft2019", "directory": None}
    assert (manifests["mine", "v1"]["corpus"], manifests["mine", "v1"]["source"]) == ("mine", {"type": "unknown"})
    assert all(corpus_store.verify(corpus_store.directory(corpus, None if subset == "default" else subset)) == [] for corpus, subset in manifests)

    # The runs read them there, without the network
    assert len(corpus_store.load("DrBenchmark/CAS", "pos", offline=True)["train"]) == 12
    assert len(corpus_store.load("DrBenchmark/DEFT2019", offline=True)["test"]) == 6
    # The directories that have nothing left are removed, with the one that the earlier layout had for their recipe: the other ones are left
    assert not (repository / "recipes" / "cas").exists() and not (repository / "recipes" / "diamed").exists()
    assert tree(repository / "recipes" / "deft2019") == ["data/distribution-corpus.txt"] and tree(repository / "recipes" / "mine") == []
    assert (repository / "recipes" / "mine" / "yaml").is_dir() and (repository / "recipes" / "fr" / "cas" / "yaml" / "pos.yaml").is_file()


def test_dataset_of_a_corpus_that_is_read_on_the_web_says_nothing_of_its_source(repository, migrate):
    """The earlier layout had no such corpus. A dataset that would be there is moved, and its manifest does not say where it came from: neither a repository nor a converter."""
    earlier_dataset(repository, "mediqal", "mcqu")
    earlier_dataset(repository, "fracco", None)
    assert migrate("--move")[:3] == ["corpora:", "  recipes/fracco/data/local_hf_None -> corpora/fracco/default", "  recipes/mediqal/data/local_hf_mcqu -> corpora/mediqal/mcqu"]
    manifests = {(corpus, subset): manifest for corpus, subset, manifest in corpus_store.saved_corpora()}
    assert manifests["mediqal", "mcqu"]["source"] == manifests["fracco", "default"]["source"] == {"type": "unknown"}


def test_corpus_that_is_already_saved_is_not_replaced(repository, migrate):
    earlier = earlier_dataset(repository, "cas", "pos")
    synthetic.save(synthetic.dataset_of("cas", "cls"), repository / "corpora", "cas", "pos")
    before = read_json(repository / "corpora" / "cas" / "pos" / "corpus.json")
    assert migrate("--move") == [
        "left where they are:", "  recipes/cas/data/local_hf_pos: corpora/cas/pos is already saved",
        "Nothing to move: no run, corpus or model of the earlier layout, but what is left where it is."]
    assert earlier.is_dir() and read_json(repository / "corpora" / "cas" / "pos" / "corpus.json") == before


# ---------------------------------------------------------------------------------------------
# The copies of the models
# ---------------------------------------------------------------------------------------------

def earlier_copy(repository, name, loaded_as=None):
    path = repository / "models" / name
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"_name_or_path": loaded_as} if loaded_as else {}))
    (path / "model.safetensors").write_bytes(b"weights")
    return path


def test_copies_of_models_get_their_names_back(repository, migrate):
    earlier_copy(repository, "dr-bert_drbert-7gb")
    # A model that is not in `models.yaml`: its copy says the name that it was loaded with
    earlier_copy(repository, "almanach_camembert-bio-base", "almanach/camembert-bio-base")
    # A name that is not the one of the copy says nothing
    unknown = earlier_copy(repository, "some-org_some-model", "/somewhere/a/directory")
    # What the toolkit writes is not a copy of the earlier layout
    (repository / "models" / "fine_tuned" / "cas-pos" / "DrBenchmark-run").mkdir(parents=True)
    (repository / "models" / ".gitignore").write_text("*")

    assert migrate("--move") == [
        "copies of models:",
        "  models/almanach_camembert-bio-base -> models/pretrained/almanach/camembert-bio-base (the copy of almanach/camembert-bio-base)",
        "  models/dr-bert_drbert-7gb -> models/pretrained/Dr-BERT/DrBERT-7GB (the copy of Dr-BERT/DrBERT-7GB)",
        "left where they are:",
        "  models/some-org_some-model: the name of this model on the HuggingFace Hub is not known: add it to models.yaml",
        "Moved: 0 runs, 0 corpora, 2 copies of models, 0 YAML files.",
        # The command names the copies that were moved: without a name, it would only save the models of `models.yaml`
        "The copies of models are the ones that the earlier scripts saved: they may not be the files that the HuggingFace Hub has for these models "
        "(see docs/model.md). `python -m drbenchmark.model.cli download almanach/camembert-bio-base Dr-BERT/DrBERT-7GB --force` saves them again, "
        "on a machine that has access to the HuggingFace Hub.",
    ]
    copy = repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    assert sorted(path.name for path in copy.iterdir()) == ["config.json", "model.json", "model.safetensors"]
    assert read_json(copy / "model.json") == {"name": MODEL, "revision": None, "saved": None}
    assert unknown.is_dir()
    # Nothing says how the earlier scripts saved it: it is not a copy that is known to be the files of the Hub
    assert model_store.state_of(str(copy)) == (model_store.EARLIER, None)

    # The runs read the copy, by the name of the model or by its path
    for reference in (MODEL, str(copy)):
        assert model_store.resolve(reference, offline=True) == model_store.Model(MODEL, str(copy), MODEL)


def test_command_of_the_remark_saves_again_every_copy_that_was_moved(repository, migrate, monkeypatch):
    """The copy of a model that `models.yaml` does not have too: the command is run as it is printed."""
    from drbenchmark.model import cli as model_cli

    earlier_copy(repository, "dr-bert_drbert-7gb")
    earlier_copy(repository, "almanach_camembert-bio-base", "almanach/camembert-bio-base")
    command = migrate("--move")[-1].split("`")[1]
    assert command.startswith("python -m drbenchmark.model.cli download ") and command.endswith(" --force")

    saved = []
    monkeypatch.setattr(model_store, "save_locally", lambda name, revision=None: saved.append(name))
    monkeypatch.setattr(sys, "argv", ["cli", *command.split()[3:]])
    model_cli.main()
    assert sorted(saved) == [MODEL, "almanach/camembert-bio-base"]
    # Without `--move`, the command is the one of the copies that would be moved
    earlier_copy(repository, "other-org_other-model", "Other-Org/Other-Model")
    assert "`python -m drbenchmark.model.cli download Other-Org/Other-Model --force`" in migrate()[-1]


def test_run_that_is_moved_still_names_the_copy_that_it_read(repository, migrate, monkeypatch):
    """As the earlier scripts wrote it: the page of the models gives it, with what the toolkit writes, to find the runs that read an earlier copy."""
    from drbenchmark import paths
    from drbenchmark.tools.scores import collect_and_average_scores

    now = arguments_now(monkeypatch, "cas-pos", MODEL, "--seed", "0")
    earlier_results(repository, now, "DrBenchmark-earlier", COPY, MODEL, offline=True)
    earlier_copy(repository, "dr-bert_drbert-7gb")
    migrate("--move")
    (moved,) = (repository / "runs" / "cas-pos").glob("*.json")
    written = read_json(moved)
    assert written["hyperparameters"]["model_name"] == COPY and COPY.startswith(model_store.EARLIER_COPIES) and "sources" not in written
    # A run of the toolkit that reads the copy that was moved writes its place in the repository, and no revision
    copy = model_store.resolve(MODEL, offline=True)
    of_the_toolkit = model_store.in_repository(paths.PRETRAINED_DIR) + "/"
    assert of_the_toolkit == "models/pretrained/" and model_store.in_repository(copy.location).startswith(of_the_toolkit) and model_store.revision_of(copy) is None

    (kept,) = [line for line in (REPO / "docs" / "model.md").read_text(encoding="utf-8").splitlines() if line.startswith("**The runs that read the earlier copy are kept.**")]
    assert f"`{of_the_toolkit}`" in kept and f"`{model_store.EARLIER_COPIES}`" in kept
    # What may still tell these runs from the ones of the new copy, and what the tool that averages them compares
    assert "`sources.model.revision`" in kept and f"`{collect_and_average_scores.MODEL_REVISION}`" in kept and "nothing tells them apart" not in kept


def test_copy_that_is_already_saved_is_not_replaced(repository, migrate):
    earlier = earlier_copy(repository, "dr-bert_drbert-7gb")
    (repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB").mkdir(parents=True)
    assert migrate("--move")[:2] == ["left where they are:", "  models/dr-bert_drbert-7gb: models/pretrained/Dr-BERT/DrBERT-7GB is already saved"]
    assert earlier.is_dir()


def test_file_of_the_models_of_the_earlier_layout_still_names_the_models(repository, migrate):
    """`models.txt` had one model per line: it is not read to run the benchmark any more, but its names are the ones of the copies."""
    (repository / "models.txt").write_text(f"# The models to evaluate\n{MODEL}\n\nOther-Org/Other-Model\n")
    earlier_copy(repository, "other-org_other-model")
    assert migrate("--move") == [
        "copies of models:",
        "  models/other-org_other-model -> models/pretrained/Other-Org/Other-Model (the copy of Other-Org/Other-Model)",
        "left where they are:",
        "  models.txt: it is not read any more: the models to evaluate are in models.yaml, with their short names. It does not have Other-Org/Other-Model",
        "Moved: 0 runs, 0 corpora, 1 copies of models, 0 YAML files.",
        "The copies of models are the ones that the earlier scripts saved: they may not be the files that the HuggingFace Hub has for these models "
        "(see docs/model.md). `python -m drbenchmark.model.cli download Other-Org/Other-Model --force` saves them again, "
        "on a machine that has access to the HuggingFace Hub.",
    ]
    (repository / "models.yaml").write_text(f"DrBERT-FS: {MODEL}\nOther: Other-Org/Other-Model\n")
    assert migrate()[:2] == [
        "left where they are:", "  models.txt: it is not read any more: the models to evaluate are in models.yaml, with their short names, which has all of its models"]
    assert (repository / "models.txt").is_file()


# ---------------------------------------------------------------------------------------------
# The YAML files, and everything at once
# ---------------------------------------------------------------------------------------------

def test_yaml_file_of_a_recipe_of_one_s_own_loses_the_three_directories(repository, migrate):
    recipe = repository / "recipes" / "mine" / "yaml"
    recipe.mkdir(parents=True)
    kept = 'epochs: 10\n# A comment\nsubset: null\ntask: "mine-cls"\ndataset: "mine"\n'
    (recipe / "cls.yaml").write_text('epochs: 10\noutput_dir: "../save_models/"\nrun_dir: "../runs/"\n# A comment\ndata_dir: ../data\nsubset: null\ntask: "mine-cls"\ndataset: "mine"\n')
    other = 'epochs: 10\noutput_dir: "/scratch/models/"\nrun_dir: "../runs/"\n'
    (recipe / "other.yaml").write_text(other)
    before = tree(repository)

    assert migrate("--move") == [
        "YAML files:",
        "  recipes/mine/yaml/cls.yaml (output_dir, run_dir, data_dir removed)",
        "left where they are:",
        "  recipes/mine/yaml/other.yaml: output_dir: not the directory of the earlier layout. A path of a YAML file is read from the directory of "
        "this file; `data_dir` is now the directory of the corpora",
        "Moved: 0 runs, 0 corpora, 0 copies of models, 1 YAML files.",
    ]
    assert (recipe / "cls.yaml").read_text() == kept and (recipe / "other.yaml").read_text() == other
    # The YAML files of the benchmark give none of them
    assert tree(repository) == before

    # The earlier layout had its recipes in `recipes/<recipe>/`: what a recipe has in the directory of its language is not read as the earlier layout
    moved = repository / "recipes" / "fr" / "another"
    (moved / "yaml").mkdir(parents=True)
    (moved / "yaml" / "ner.yaml").write_text('epochs: 5\nrun_dir: "../runs/"\ntask: "another-ner"\n')
    (moved / "runs").mkdir()
    (moved / "data" / "local_hf_None").mkdir(parents=True)
    (moved / "data" / "local_hf_None" / "dataset_dict.json").write_text('{"splits": ["train"]}')
    before = tree(repository)
    assert migrate("--move") == [
        "left where they are:",
        "  recipes/mine/yaml/other.yaml: output_dir: not the directory of the earlier layout. A path of a YAML file is read from the directory of "
        "this file; `data_dir` is now the directory of the corpora",
        "Nothing to move: no run, corpus or model of the earlier layout, but what is left where it is.",
    ]
    assert tree(repository) == before and (moved / "runs").is_dir()


def test_directory_that_a_recipe_left_is_removed_once_it_has_nothing_left(repository, migrate, monkeypatch):
    """Git moves the files of a recipe that it tracks to the directory of its language, and leaves its directory with what it does not track: the bytecode of its scripts."""
    recipes = repository / "recipes"

    def left(recipe, *names):
        for name in ("scripts/__pycache__/pos.cpython-311.pyc", "scripts/.DS_Store", ".DS_Store", *names):
            (recipes / recipe / name).parent.mkdir(parents=True, exist_ok=True)
            (recipes / recipe / name).write_bytes(b"")

    left("cas")
    left("clister", "yaml/__pycache__/nested/kept.pyc")
    (recipes / "diamed").mkdir()
    # What has something of someone: a script, a note, a link, what the earlier layout left where it is, and a recipe that is in no directory of a language
    left("deft2019", "scripts/mine.py")
    left("deft2020", "notes.txt")
    left("deft2021")
    (recipes / "deft2021" / "data").symlink_to(repository, target_is_directory=True)
    left("essai", "runs/notes.json")
    left("mine")
    (recipes / "fracco.txt").write_text("not a directory")
    # A link that has the name of a recipe is someone's too, whatever it leads to
    (repository / "elsewhere").mkdir()
    (recipes / "frasimed").symlink_to(repository / "elsewhere", target_is_directory=True)
    before = tree(repository)

    emptied = "recipes/cas, recipes/clister, recipes/diamed"
    assert migrate() == [
        "Nothing to move: no run, corpus or model of the earlier layout.",
        f"Nothing is left in {emptied} but what nothing reads, as the bytecode of scripts: these recipes are in recipes/fr/. Give --move to remove these directories.",
    ]
    assert tree(repository) == before and (recipes / "diamed").is_dir()
    assert migrate("--move") == ["Nothing to move: no run, corpus or model of the earlier layout.", f"Removed {emptied}: nothing was left there, and these recipes are in recipes/fr/."]
    assert sorted(path.name for path in recipes.iterdir() if path.is_dir()) == ["deft2019", "deft2020", "deft2021", "essai", "fr", "frasimed", "mine"]
    assert (recipes / "frasimed").is_symlink() and (repository / "elsewhere").is_dir()
    assert tree(repository) == [name for name in before if not name.startswith(("recipes/cas/", "recipes/clister/"))]
    assert (recipes / "deft2021" / "data").is_symlink() and (recipes / "fr" / "cas" / "scripts" / "pos.py").is_file() and (recipes / "essai" / "runs" / "notes.json").is_file()
    assert migrate() == migrate("--move") == ["Nothing to move: no run, corpus or model of the earlier layout."]


def test_directory_that_cannot_be_read_or_removed_is_left(repository, migrate, monkeypatch):
    """What the tool cannot read may be someone's, and what it cannot remove is said: the tool goes on."""
    recipes = repository / "recipes"
    for recipe in ("cas", "clister", "diamed"):
        (recipes / recipe / "scripts" / "__pycache__").mkdir(parents=True)
        (recipes / recipe / "scripts" / "__pycache__" / "pos.cpython-311.pyc").write_bytes(b"")
    (recipes / "clister" / "private").mkdir()
    (recipes / "clister" / "private" / "notes.txt").write_text("mine")

    # A directory that the system does not let read: what it has is not known
    scandir = os.scandir

    def refusing(path):
        if os.path.basename(path) == "private":
            raise PermissionError(13, "Permission denied", str(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", refusing)
    assert migrate()[-1] == ("Nothing is left in recipes/cas, recipes/diamed but what nothing reads, as the bytecode of scripts: these recipes are in recipes/fr/. "
                             "Give --move to remove these directories.")
    monkeypatch.setattr(os, "scandir", scandir)

    # A directory that the system does not let remove: the other ones are removed, and the tool says what it did
    rmtree = shutil.rmtree

    def refused(path):
        if os.path.basename(path) == "cas":
            raise PermissionError(13, "Permission denied", str(path))
        rmtree(path)

    (recipes / "clister" / "private" / "notes.txt").unlink()
    (recipes / "clister" / "private").rmdir()
    monkeypatch.setattr(shutil, "rmtree", refused)
    assert migrate("--move") == [
        "Nothing to move: no run, corpus or model of the earlier layout.",
        "Removed recipes/clister, recipes/diamed: nothing was left there, and these recipes are in recipes/fr/.",
        f"recipes/cas has nothing left, and could not be removed: [Errno 13] Permission denied: '{recipes / 'cas'}'",
    ]
    assert sorted(path.name for path in recipes.iterdir() if path.is_dir()) == ["cas", "fr"]


@pytest.mark.e2e
def test_run_of_the_earlier_layout_is_read_where_it_is_moved(tiny_bert, synthetic_data, tmp_path):
    """A repository of the earlier layout, with a run, its model, its dataset and the copy of a model: after the tool, the commands find them.

    The run is a real one, computed by the command that trains: its files are put where the
    earlier scripts wrote them, with the arguments that they wrote. It is a run of before: its
    model predicts, and the command that trains computes the run of today next to it.
    """
    repository = tmp_path / "repository"
    # The directory that the earlier layout had for the recipe, with what its runs wrote, and the recipe of today, in the directory of its language
    recipe, of_today = repository / "recipes" / "cas", repository / "recipes" / "fr" / "cas"
    recipe.mkdir(parents=True)
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    for name in ("scripts", "yaml"):
        shutil.copytree(REPO / "recipes" / "fr" / "cas" / name, of_today / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(synthetic.corpus_dir(synthetic_data, "cas", "pos"), repository / "corpora" / "cas" / "pos")

    def train():
        completed = python_m("drbenchmark.train.cli", "--tasks", "cas-pos", "--models", tiny_bert, "--epochs", "1", "--offline", "true", repository=repository)
        assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
        return completed.stderr

    assert "INFO::1 run(s): 1 computed, 0 already computed, 0 failed" in train()
    (results,) = (repository / "runs" / "cas-pos").glob("*.json")
    today = results.stem

    # The earlier layout: the results and the model in the recipe, under another name, and the dataset as `datasets` saved it
    written = read_json(results)
    # The earlier scripts wrote the proportion of the training set under the name that it had
    hyperparameters = {key: written["hyperparameters"][script_arguments.RENAMED.get(key, key)] for key in EARLIER_ARGUMENTS}
    assert "fewshot" in hyperparameters and "train_ratio" not in hyperparameters
    hyperparameters.update(config="../yaml/pos.yaml", output_dir="../save_models", run_dir="../runs/", data_dir="../data/")
    earlier = dict(written, model_name="../save_models/DrBenchmark-cas-pos-0123456789abcdef_best_model", hyperparameters=hyperparameters)
    (recipe / "runs").mkdir()
    (recipe / "runs" / "DrBenchmark-cas-pos-0123456789abcdef.json").write_text(json.dumps(earlier))
    shutil.move(repository / "models" / "fine_tuned" / "cas-pos" / today, recipe / "save_models" / "DrBenchmark-cas-pos-0123456789abcdef_best_model")
    shutil.move(repository / "corpora" / "cas" / "pos" / "dataset", recipe / "data" / "local_hf_pos")
    for directory in ("runs", "models", "corpora"):
        shutil.rmtree(repository / directory)

    # The earlier scripts did not say what the seed of a run draws: the run is moved under the name of the same arguments without it
    assert written["hyperparameters"]["seed_draws"] == "order and dropout" and "seed_draws" not in hyperparameters
    name = run_module.create_run_name({**written["hyperparameters"], "seed_draws": None})
    assert name != today

    completed = run_tool("migrate-layout", repository, "--move", cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.splitlines() == [
        "runs:",
        f"  recipes/cas/runs/DrBenchmark-cas-pos-0123456789abcdef.json -> runs/cas-pos/{name}.json (with its model, models/fine_tuned/cas-pos/{name})",
        "corpora:",
        "  recipes/cas/data/local_hf_pos -> corpora/cas/pos",
        "Moved: 1 runs, 1 corpora, 0 copies of models, 0 YAML files.",
        "Removed recipes/cas: nothing was left there, and these recipes are in recipes/fr/.",
    ]
    # Nothing is left where the earlier layout had the recipe, and the recipe of today is as it was
    assert not recipe.exists() and sorted(path.name for path in of_today.iterdir()) == ["scripts", "yaml"]
    # Its results are moved as they are, with the earlier name of the proportion of the training set
    moved = read_json(repository / "runs" / "cas-pos" / f"{name}.json")["hyperparameters"]
    assert moved["fewshot"] == 1.0 and "train_ratio" not in moved and "seed_draws" not in moved

    # Its model predicts
    completed = python_m("drbenchmark.predict.cli", "--task", "cas-pos", "--model", tiny_bert, "le patient présente une douleur", repository=repository)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.count("/") == 5 and "fine-tuned on cas-pos, seed 0" in completed.stderr
    # The command that trains asks for the run of today, which draws its training with its seed: it computes it, next to the run of before
    assert "INFO::1 run(s): 1 computed, 0 already computed, 0 failed" in train()
    assert sorted(path.stem for path in (repository / "runs" / "cas-pos").glob("*.json")) == sorted([name, today])
    assert "INFO::1 run(s): 0 computed, 1 already computed, 0 failed" in train()
