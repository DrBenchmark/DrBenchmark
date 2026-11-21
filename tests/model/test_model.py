"""Tests of the models: the file that lists them, their copies, and the command that manages them and the models that the runs kept.

Nothing is downloaded and nothing is published: the HuggingFace Hub is replaced by objects that
record what they are asked for.
"""

import datetime
import json
import os
import shutil
import sys
import types

import pytest

from helpers import MODELS_FILE, MODELS_OF_THE_FILE, RECIPES, REPO, Runs, Task, copy_package, python_m, read_json, use_repository, use_stores

from drbenchmark.model import cli, fine_tuned, store
from drbenchmark.train import arguments as script_arguments, run as run_module

MODEL = "Some-Org/Some-Model"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
TODAY = datetime.date.today().isoformat()


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """A repository that has the file of the models of the tests: the package that is imported reads and writes there."""
    root = tmp_path / "repository"
    root.mkdir()
    (root / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: almanach/camembert-base\n")
    use_repository(monkeypatch, root)
    return root


class Loaded:
    """Stands for a model or a tokenizer that `from_pretrained` gives: it records where it is saved."""

    def __init__(self, saved, commit):
        self.saved = saved
        self.config = types.SimpleNamespace(_commit_hash=commit)

    def save_pretrained(self, directory):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "config.json"), "w") as f:
            f.write("{}")
        self.saved.append(directory)


@pytest.fixture
def hub(monkeypatch):
    """The HuggingFace Hub: what `from_pretrained` is asked for, and where what it gives is saved."""
    hub = types.SimpleNamespace(asked=[], saved=[], commit=COMMIT)

    def from_pretrained(name, **options):
        hub.asked.append((name, options))
        return Loaded(hub.saved, hub.commit)

    for name in ("AutoModel", "AutoTokenizer"):
        monkeypatch.setattr(f"transformers.{name}", types.SimpleNamespace(from_pretrained=from_pretrained))
    return hub


@pytest.fixture
def model_command(repository, monkeypatch, capsys):
    """Run `python -m drbenchmark.model.cli` with arguments, in the repository of the test: the lines that it prints."""
    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["cli", *(str(argument) for argument in arguments)])
        capsys.readouterr()
        cli.main()
        return capsys.readouterr().out.splitlines()

    return run


def refused(command, *arguments):
    with pytest.raises(cli.ModelError) as error:
        command(*arguments)
    return str(error.value)


def copy_of(repository, name, revision=COMMIT, weights=1500):
    """The copy of a model, as `download` saves it."""
    directory = repository / "models" / "pretrained" / name
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"0" * weights)
    if revision is not ...:
        (directory / "model.json").write_text(json.dumps({"name": name, "revision": revision, "saved": "2026-01-31"}))
    return directory


# ---------------------------------------------------------------------------------------------
# The file of the models, and their short names
# ---------------------------------------------------------------------------------------------

def test_models_of_the_file_are_read_in_its_order(repository):
    """Neither the empty lines nor the comments of `models.yaml` are models."""
    (repository / "models.yaml").write_text(MODELS_FILE)
    assert store.models_file() == {"First": "first/model", "Second": "second/model"}
    assert store.models_to_evaluate() == MODELS_OF_THE_FILE
    (repository / "models.yaml").write_text("# Nothing yet\n")
    assert store.models_file() == {} and store.models_to_evaluate() == []


def test_models_file_of_the_repository_has_the_models_of_the_paper():
    models = read_models(REPO / "models.yaml")
    assert list(models) == ["CamemBERT", "CamemBERTa", "FlauBERT", "XLM-RoBERTa", "PubMedBERT", "DrBERT-FS", "DrBERT-CP", "CamemBERT-BIO"]
    assert models["DrBERT-FS"] == "Dr-BERT/DrBERT-7GB" and len(set(models.values())) == 8
    # A short name does not look like the name of a repository of the Hub, nor like a path
    assert not any("/" in short or " " in short for short in models)


def read_models(path):
    import yaml

    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("content, expected", [
    ("- first/model\n- second/model\n", "each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`"),
    ("first/model\nsecond/model\n", "each line has a short name, then a model"),
    ("First:\n  model: first/model\n", "each line has a short name, then a model"),
    ("First: first/model\nSecond:\n", "each line has a short name, then a model"),
    ("First: [unclosed\n", "is not a YAML file: "),
])
def test_models_file_that_cannot_be_read_is_said(content, expected, repository):
    """As the file of the earlier versions, which had one model per line: the message shows a line."""
    (repository / "models.yaml").write_text(content)
    with pytest.raises(store.ModelsFileError) as error:
        store.models_file()
    assert str(error.value).startswith(f"{repository}/models.yaml") and expected in str(error.value)


def test_short_name_stands_for_its_model_whatever_its_case(repository):
    assert [store.model_of_short_name(name) for name in ("DrBERT-FS", "drbert-fs", "DRBERT-FS")] == ["Dr-BERT/DrBERT-7GB"] * 3
    # What is not a short name is what it is: a name of the Hub, a path
    assert [store.model_of_short_name(name) for name in ("Dr-BERT/DrBERT-7GB", "another/model", "/a/directory")] == ["Dr-BERT/DrBERT-7GB", "another/model", "/a/directory"]
    (repository / "models.yaml").unlink()
    assert store.model_of_short_name("DrBERT-FS") == "DrBERT-FS"


def test_tables_name_a_model_by_its_short_name(repository):
    assert store.short_names() == {"Dr-BERT/DrBERT-7GB": "DrBERT-FS", "almanach/camembert-base": "CamemBERT"}
    assert store.short_name("Dr-BERT/DrBERT-7GB") == store.short_name("drbert-fs") == "DrBERT-FS"
    # A model that is not in the file keeps its name
    assert store.short_name("another/model") == "another/model"
    # The first name of a model that has two
    (repository / "models.yaml").write_text("First: a/model\nSecond: a/model\n")
    assert store.short_name("a/model") == "First"
    # Without the file, or with one that cannot be read, a table is still built
    (repository / "models.yaml").write_text("- a/model\n")
    assert store.short_names() == {} and store.short_name("a/model") == "a/model"
    (repository / "models.yaml").unlink()
    assert store.short_names() == {} and store.short_name("a/model") == "a/model"


def test_run_of_a_short_name_is_the_one_of_its_model(repository, monkeypatch):
    """The name of a run has the name of its model, not its short name: a model is renamed in the file, not its runs."""
    task = Task("cas-pos")
    use_stores(monkeypatch, repository)
    monkeypatch.setattr("drbenchmark.paths.CONFIG_FILE", str(REPO / "config.yaml"))

    def parse(model):
        monkeypatch.setattr(sys, "argv", [task.script, f"--config={task.config_path}", f"--model={model}", "--seed", "1"])
        return script_arguments.parse_args()

    by_its_name = parse("Dr-BERT/DrBERT-7GB")
    for short in ("DrBERT-FS", "drbert-fs"):
        args = parse(short)
        assert (args.model, args.hub_model_name) == ("Dr-BERT/DrBERT-7GB", "Dr-BERT/DrBERT-7GB")
        assert vars(args) == vars(by_its_name)
    (repository / "models.yaml").write_text("Renamed: Dr-BERT/DrBERT-7GB\n")
    assert run_module.create_run_name(parse("renamed")) == run_module.create_run_name(by_its_name)

    # A file that cannot be read stops the script with what it should have
    (repository / "models.yaml").write_text("- Dr-BERT/DrBERT-7GB\n")
    with pytest.raises(SystemExit) as stopped:
        parse("Dr-BERT/DrBERT-7GB")
    assert "each line has a short name, then a model" in stopped.value.code


def test_path_of_the_file_is_a_model_of_the_repository(repository, tmp_path):
    """A model of the file may be a directory: by its path from the root of the repository, wherever the command is run from."""
    (repository / "my_models" / "tiny").mkdir(parents=True)
    (repository / "models.yaml").write_text("Tiny: my_models/tiny\n")
    os.chdir(tmp_path)
    assert store.resolve("tiny") == store.Model("my_models/tiny", str(repository / "my_models" / "tiny"), None)


# ---------------------------------------------------------------------------------------------
# The copies of the models
# ---------------------------------------------------------------------------------------------

def test_model_is_saved_under_its_name(repository, hub, tmp_path):
    """The organisation and the model are directories, as on the HuggingFace Hub, and the copy says what it is."""
    os.chdir(tmp_path)
    copy = repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    assert store.local_copy("Dr-BERT/DrBERT-7GB") == str(copy)
    assert store.save_locally("Dr-BERT/DrBERT-7GB") == str(copy)

    assert hub.asked == [("Dr-BERT/DrBERT-7GB", {})] * 2 and hub.saved == [str(copy)] * 2
    assert read_json(copy / "model.json") == {"name": "Dr-BERT/DrBERT-7GB", "revision": COMMIT, "saved": TODAY}
    assert [path.name for path in tmp_path.iterdir()] == ["repository"]
    # The copies of the real repository are in its models
    assert store.local_copy.__module__ == "drbenchmark.model.store"


def test_revision_of_a_model_is_saved(repository, hub):
    """A branch, a tag or a commit is asked for: the copy says which commit it is."""
    store.save_locally(MODEL, "v1.0")
    assert hub.asked == [(MODEL, {"revision": "v1.0"})] * 2
    assert read_json(repository / "models" / "pretrained" / "Some-Org" / "Some-Model" / "model.json")["revision"] == COMMIT
    # A library that does not say the commit: what was asked for is written
    hub.commit = None
    store.save_locally(MODEL, "v1.0")
    assert read_json(repository / "models" / "pretrained" / "Some-Org" / "Some-Model" / "model.json")["revision"] == "v1.0"


def test_copies_that_are_saved_are_found(repository):
    assert store.saved_copies() == []
    with_organisation = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    # A model of the Hub that has no organisation, and a copy that `download` did not save: a model in a directory
    alone = copy_of(repository, "some-model")
    by_hand = copy_of(repository, "Other/model", revision=...)
    (repository / "models" / "pretrained" / ".gitignore").write_text("*")
    (repository / "models" / "pretrained" / "Empty").mkdir()
    (repository / "models" / "fine_tuned" / "cas-pos" / "DrBenchmark-run").mkdir(parents=True)

    found = {name: (directory, manifest) for name, directory, manifest in store.saved_copies()}
    assert sorted(found) == ["Dr-BERT/DrBERT-7GB", "Other/model", "some-model"]
    assert found["Dr-BERT/DrBERT-7GB"] == (str(with_organisation), {"name": "Dr-BERT/DrBERT-7GB", "revision": COMMIT, "saved": "2026-01-31"})
    assert found["some-model"][0] == str(alone) and found["Other/model"] == (str(by_hand), None)


def test_revision_of_the_model_of_a_run(repository):
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB", revision="abc")
    loaded = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash="def"))
    # The copy says its revision; a model that is read from the Hub has it once it is loaded
    assert store.revision_of(store.Model("Dr-BERT/DrBERT-7GB", str(copy), "Dr-BERT/DrBERT-7GB"), loaded) == "abc"
    assert store.revision_of(store.Model(MODEL, MODEL, MODEL), loaded) == "def"
    assert store.revision_of(store.Model(MODEL, MODEL, MODEL)) is None
    # A directory has no revision, whatever the library says of where it was loaded from
    directory = repository / "my_model"
    directory.mkdir()
    assert store.revision_of(store.Model("my_model", str(directory), None), loaded) is None
    # A copy that an earlier version saved does not know its revision
    earlier = copy_of(repository, "Old/model", revision=None)
    assert store.revision_of(store.Model("Old/model", str(earlier), "Old/model"), loaded) is None


# ---------------------------------------------------------------------------------------------
# The command: download, list, info, remove
# ---------------------------------------------------------------------------------------------

def test_download_saves_the_models_of_the_file(model_command, repository, hub):
    model_command("download")
    assert [name for name, _ in hub.asked[::2]] == ["Dr-BERT/DrBERT-7GB", "almanach/camembert-base"]
    assert (repository / "models" / "pretrained" / "almanach" / "camembert-base" / "model.json").is_file()
    # What is saved is not downloaded again, unless it is asked for
    hub.asked.clear()
    model_command("download")
    assert hub.asked == []
    model_command("download", "camembert", "--force")
    assert [name for name, _ in hub.asked] == ["almanach/camembert-base"] * 2


def test_download_saves_the_models_that_are_given(model_command, repository, hub):
    """By their short names or their names on the Hub: other models than the ones of the file too."""
    model_command("download", "drbert-fs", "another/model")
    assert [name for name, _ in hub.asked[::2]] == ["Dr-BERT/DrBERT-7GB", "another/model"]
    assert sorted(name for name, _, _ in store.saved_copies()) == ["Dr-BERT/DrBERT-7GB", "another/model"]

    # One revision of one model
    model_command("download", "another/model", "--revision", "v2", "--force")
    assert hub.asked[-1] == ("another/model", {"revision": "v2"})
    assert refused(model_command, "download", "--revision", "v2") == "--revision is the revision of one model: give this model"


def test_download_does_not_save_a_directory(model_command, repository, hub, caplog):
    (repository / "my_model").mkdir()
    (repository / "models.yaml").write_text("Mine: my_model\nDrBERT-FS: Dr-BERT/DrBERT-7GB\n")
    with caplog.at_level("INFO"):
        model_command("download")
    assert [name for name, _ in hub.asked[::2]] == ["Dr-BERT/DrBERT-7GB"]
    assert f">> my_model is a directory: it is read where it is, {repository / 'my_model'}" in caplog.messages


def test_download_needs_models(model_command, repository, hub):
    """Without `models.yaml`, the command says how to give the models instead of failing on the file."""
    (repository / "models.yaml").unlink()
    assert refused(model_command, "download") == f"`models.yaml` is not in {repository}: give the models to save, `download <model> ...`."
    model_command("download", "another/model")
    assert [name for name, _ in hub.asked[::2]] == ["another/model"]


def test_list_shows_the_models_and_their_copies(model_command, repository):
    (repository / "my_model").mkdir()
    (repository / "my_model" / "config.json").write_text("{}")
    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: almanach/camembert-base\nMine: my_model\n")
    copy_of(repository, "Dr-BERT/DrBERT-7GB")
    copy_of(repository, "Other/model", revision=...)

    assert [line.split() for line in model_command("list")] == [
        ["short", "name", "model", "copy", "revision", "saved", "size"],
        ["DrBERT-FS", "Dr-BERT/DrBERT-7GB", "yes", "0123456", "2026-01-31", "1.6", "kB"],
        ["CamemBERT", "almanach/camembert-base", "no", "-", "-", "-"],
        ["Mine", "my_model", "a", "directory", "-", "-", "2", "bytes"],
        # A copy of a model that is not in the file, which `download` did not save
        ["-", "Other/model", "yes", "unknown", "unknown", "1.5", "kB"],
    ]
    (repository / "models.yaml").unlink()
    assert [line.split()[:2] for line in model_command("list")[1:]] == [["-", "Dr-BERT/DrBERT-7GB"], ["-", "Other/model"]]


def test_info_says_what_the_copy_of_a_model_is(model_command, repository):
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    lines = model_command("info", "drbert-fs")
    assert lines[:2] == ["Dr-BERT/DrBERT-7GB (DrBERT-FS)", f"copy: {copy}, 1.6 kB"]
    assert json.loads("\n".join(lines[2:])) == {"name": "Dr-BERT/DrBERT-7GB", "revision": COMMIT, "saved": "2026-01-31"}
    # By the path of its copy too
    assert model_command("info", copy) == lines

    assert model_command("info", "another/model") == [
        "another/model",
        f"no copy: it is read from the HuggingFace Hub. `python -m drbenchmark.model.cli download another/model` saves one in {repository}/models/pretrained/another/model",
    ]
    (repository / "my_model").mkdir()
    assert model_command("info", repository / "my_model") == ["my_model", f"a directory: {repository / 'my_model'}, 0 bytes"]


def test_remove_removes_copies(model_command, repository):
    first, second = copy_of(repository, "Dr-BERT/DrBERT-7GB"), copy_of(repository, "Dr-BERT/Other")
    alone = copy_of(repository, "some-model")

    assert model_command("remove", "drbert-fs", "some-model") == [
        f"{first}  1.6 kB  (the copy of Dr-BERT/DrBERT-7GB)", f"{alone}  1.6 kB  (the copy of some-model)",
        "2 copies to remove, 3.2 kB. Nothing was removed: give --yes to remove them.",
    ]
    assert first.is_dir() and alone.is_dir()
    assert model_command("remove", "drbert-fs", "some-model", "--yes")[-1] == "2 copies removed, 3.2 kB."
    # The copy of another model of the same organisation stays, and the directory that has the copies
    assert not first.exists() and not alone.exists() and second.is_dir()
    assert model_command("remove", "Dr-BERT/Other", "--yes")[-1] == "1 copy removed, 1.6 kB."
    assert sorted(path.name for path in (repository / "models" / "pretrained").iterdir()) == []


def test_remove_only_removes_copies(model_command, repository, tmp_path):
    """A directory that is given by its path is somebody's model, and a model without a copy has nothing to remove."""
    mine = tmp_path / "my_model"
    mine.mkdir()
    (mine / "config.json").write_text("{}")
    for name in (mine, "another/model", "camembert"):
        assert refused(model_command, "remove", name, "--yes") == (
            f"{name} has no copy in {repository}/models/pretrained: the copies are listed by `python -m drbenchmark.model.cli list`")
    assert mine.is_dir()
    # A copy that was made by hand is one, by its name or by its path: it is in the directory of the copies
    by_hand = copy_of(repository, "Other/model", revision=...)
    assert model_command("remove", by_hand)[-1] == "1 copy to remove, 1.5 kB. Nothing was removed: give --yes to remove them."
    assert model_command("remove", "Other/model", "--yes")[-1] == "1 copy removed, 1.5 kB." and not by_hand.exists()
    # Nothing is removed when one of the models cannot be
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    refused(model_command, "remove", "drbert-fs", "another/model", "--yes")
    assert copy.is_dir()


@pytest.mark.parametrize("arguments, expected", [
    (["list", "--task", "cas-pos"], "--task, --model and --all choose runs: they go with --fine-tuned"),
    (["remove", "drbert-fs", "--all"], "--task, --model and --all choose runs: they go with --fine-tuned"),
    (["remove"], "give the models whose copy is removed, or --fine-tuned for the models that the runs kept"),
    (["remove", "drbert-fs", "--fine-tuned"], "give the models whose copy is removed, or --fine-tuned for the models that the runs kept"),
    (["publish", "--repository", "org/name"], "give the model to publish: --task and --model, or --model-dir"),
    (["publish", "--repository", "org/name", "--task", "cas-pos"], "give the model to publish: --task and --model, or --model-dir"),
    (["publish", "--task", "cas-pos", "--model", "x"], "the following arguments are required: --repository"),
])
def test_options_that_do_not_go_together_are_refused(arguments, expected, repository, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cli", *arguments])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2 and expected in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------
# The models that the runs kept
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def kept_models(repository):
    """Runs that kept their models, in the repository of the test."""
    runs = Runs(repository)
    paths = {
        "first": runs.write(seed=0, validation=0.5),
        "best": runs.write(seed=1, validation=0.75),
        "few-shot": runs.write(seed=2, validation=0.875, fewshot=0.25),
        "not kept": runs.write(seed=3, validation=0.9, kept=None),
        "other task": runs.write(task="cas-cls", seed=0),
        "other model": runs.write(seed=0, model="another/model"),
    }
    for path in paths.values():
        if runs.model_dir(path).is_dir():
            (runs.model_dir(path) / "model.safetensors").write_bytes(b"0" * 1500)
    return runs, paths


def models_there(runs, paths):
    return sorted(name for name, path in paths.items() if runs.model_dir(path).is_dir())


def test_kept_models_are_listed(model_command, kept_models):
    runs, paths = kept_models
    lines = [line.split() for line in model_command("list", "--fine-tuned")]
    assert lines[0] == ["task", "model", "seed", "train", "validation", "size", "taken", "to", "predict", "directory"]
    # The runs that kept their model, with the one that the command that predicts takes for each task and each model
    assert [(line[0], line[1], line[2], line[3], line[-2]) for line in lines[1:]] == [
        ("cas-cls", MODEL, "0", "1", "yes"), ("cas-pos", MODEL, "0", "1", "no"), ("cas-pos", MODEL, "1", "1", "yes"),
        ("cas-pos", MODEL, "2", "0.25", "no"), ("cas-pos", "another/model", "0", "1", "yes"),
    ]
    assert lines[3][4:8] == ["0.7500", "(f1)", "1.5", "kB"]
    assert lines[3][-1] == f"models/fine_tuned/cas-pos/{paths['best'].stem}"

    assert [line.split()[2] for line in model_command("list", "--fine-tuned", "--task", "cas-pos", "--model", MODEL)[1:]] == ["0", "1", "2"]
    assert model_command("list", "--fine-tuned", "--task", "essai-pos") == [
        f"No run kept its model in {runs.repository}/models/fine_tuned/essai-pos for the task essai-pos."]


def test_models_that_are_not_taken_to_predict_are_listed(model_command, kept_models):
    runs, paths = kept_models
    assert model_command("remove", "--fine-tuned") == [
        f"{runs.model_dir(paths['first'])}  1.5 kB  (cas-pos, {MODEL}, seed 0)",
        f"{runs.model_dir(paths['few-shot'])}  1.5 kB  (cas-pos, {MODEL}, seed 2, 0.25 of the training set)",
        "2 models to remove, 3.0 kB: 3 models stay. Nothing was removed: give --yes to remove them.",
    ]
    # Nothing is removed without being asked
    assert models_there(runs, paths) == ["best", "few-shot", "first", "other model", "other task"]


def test_models_that_are_not_taken_to_predict_are_removed(model_command, kept_models):
    from drbenchmark.predict import predictor

    runs, paths = kept_models
    assert model_command("remove", "--fine-tuned", "--yes")[-1] == "2 models removed, 3.0 kB: 3 models stay."
    assert models_there(runs, paths) == ["best", "other model", "other task"]
    # The results of the runs are left
    assert all(path.is_file() for path in paths.values())

    # The model that the command that predicts takes is the same one, and nothing else is to remove
    assert predictor.chosen_run("cas-pos", MODEL)[0].path == str(paths["best"])
    assert model_command("remove", "--fine-tuned", "--yes") == ["No model to remove: 3 models stay."]


def test_only_the_directories_that_the_runs_save_are_removed(model_command, kept_models, repository):
    """Results that give another directory for their model, e.g. the model that was fine-tuned: it is left."""
    runs, paths = kept_models
    other = copy_of(repository, MODEL)
    results = read_json(paths["first"])
    results["model_name"] = "../../models/pretrained/Some-Org/Some-Model"
    paths["first"].write_text(json.dumps(results))

    assert model_command("remove", "--fine-tuned", "--all", "--yes")[-1] == "4 models removed, 6.0 kB: 0 models stay."
    assert (other / "config.json").is_file()
    # The model that the run really saved was not named by its results any more
    assert models_there(runs, paths) == ["first"]


def test_every_model_of_a_task_is_removed_when_it_is_asked(model_command, kept_models):
    runs, paths = kept_models
    lines = model_command("remove", "--fine-tuned", "--task", "cas-pos", "--model", MODEL, "--all", "--yes")
    assert lines[-1] == "3 models removed, 4.5 kB: 0 models stay."
    assert models_there(runs, paths) == ["other model", "other task"]
    assert model_command("remove", "--fine-tuned", "--task", "cas-cls") == ["No model to remove: 1 model stays."]


def test_sizes_are_written_for_a_reader():
    assert [fine_tuned.as_size(size) for size in (0, 999, 1000, 1_500_000, 445_300_000, 2_500_000_000)] == [
        "0 bytes", "999 bytes", "1.0 kB", "1.5 MB", "445.3 MB", "2.5 GB"]


# ---------------------------------------------------------------------------------------------
# A kept model is sent to the HuggingFace Hub
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def api(monkeypatch):
    """The HuggingFace Hub: the repositories that are created and the directories that are sent."""
    calls = []

    class Api:
        def create_repo(self, **arguments):
            calls.append(("create_repo", arguments))

        def upload_folder(self, **arguments):
            calls.append(("upload_folder", arguments))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    return calls


def test_nothing_is_published_unless_it_is_asked(model_command, kept_models, api):
    runs, paths = kept_models
    directory = runs.model_dir(paths["best"])
    assert model_command("publish", "--task", "cas-pos", "--model", MODEL, "--repository", "my-org/my-model") == [
        f"{MODEL} fine-tuned on cas-pos, seed 1: {directory}, 1.5 kB",
        "    config.json, model.safetensors",
        "To publish in https://huggingface.co/my-org/my-model (public). Nothing was published: give --yes to publish it.",
    ]
    assert api == []


def test_model_of_a_run_is_published(model_command, kept_models, api):
    """The model that the command that predicts takes, or the one of a seed: its directory, with what the run wrote in it."""
    runs, paths = kept_models
    lines = model_command("publish", "--task", "cas-pos", "--model", MODEL, "--repository", "my-org/my-model", "--private", "--yes")
    assert lines[-1] == "Published in https://huggingface.co/my-org/my-model (private)."
    assert api == [
        ("create_repo", {"repo_id": "my-org/my-model", "repo_type": "model", "private": True, "exist_ok": True}),
        ("upload_folder", {"folder_path": str(runs.model_dir(paths["best"])), "repo_id": "my-org/my-model", "repo_type": "model",
                           "commit_message": f"{MODEL} fine-tuned on cas-pos, seed 1, with DrBenchmark"}),
    ]

    api.clear()
    model_command("publish", "--task", "cas-pos", "--model", MODEL, "--seed", "0", "--repository", "my-org/other", "--yes")
    assert api[0][1]["private"] is False and api[1][1]["folder_path"] == str(runs.model_dir(paths["first"]))


def test_directory_of_a_kept_model_is_published(model_command, kept_models, api, tmp_path):
    """A model that was moved: what it was fine-tuned from is published with it, a path of this machine too."""
    runs, paths = kept_models
    moved = tmp_path / "my-model"
    shutil.copytree(runs.model_dir(paths["best"]), moved)
    (moved / "drbenchmark.json").write_text(json.dumps({"task": "cas-pos", "model": "/Users/someone/models/tiny"}))

    lines = model_command("publish", "--model-dir", moved, "--repository", "my-org/my-model")
    assert lines[0] == f"the model of {moved}: {moved}, 1.6 kB"
    assert lines[2] == "    drbenchmark.json names the model that was fine-tuned by its path on this machine, which is published with it: /Users/someone/models/tiny"
    model_command("publish", "--model-dir", moved, "--repository", "my-org/my-model", "--yes")
    assert api[1][1]["folder_path"] == str(moved) and api[1][1]["commit_message"] == f"The model of {moved}, with DrBenchmark"

    assert refused(model_command, "publish", "--model-dir", tmp_path, "--repository", "my-org/my-model") == (
        f"{tmp_path} is not the directory of a model: it has no config.json")


def test_what_cannot_be_published_is_said(model_command, kept_models, monkeypatch):
    runs, paths = kept_models
    # No run, or no model that was kept
    assert refused(model_command, "publish", "--task", "essai-pos", "--model", MODEL, "--repository", "o/n").startswith(f"No run of essai-pos for {MODEL} in ")
    assert refused(model_command, "publish", "--task", "cas-pos", "--model", MODEL, "--seed", "3", "--repository", "o/n").startswith(
        f"The model of the run of cas-pos for {MODEL} with the seed 3 is not kept")

    # The Hub refuses: no token, no network
    import huggingface_hub

    class Api:
        def create_repo(self, **arguments):
            raise OSError("401 Client Error: you are not logged in")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert refused(model_command, "publish", "--task", "cas-pos", "--model", MODEL, "--repository", "o/n", "--yes") == (
        "The model was not published in https://huggingface.co/o/n: 401 Client Error: you are not logged in")


# ---------------------------------------------------------------------------------------------
# The command, and a run that reads the copy of its model
# ---------------------------------------------------------------------------------------------

def test_command_says_why_it_stops(tmp_path):
    """As a command: the message, without the lines of Python that lead to it."""
    repository = tmp_path / "repository"
    repository.mkdir()
    copy_package(repository)
    (repository / "models.yaml").write_text("- one/model\n")
    completed = python_m("drbenchmark.model.cli", "list", repository=repository)
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr == f"{repository}/models.yaml: each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`\n"

    (repository / "models.yaml").write_text("Mine: one/model\n")
    completed = python_m("drbenchmark.model.cli", "remove", "mine", "--yes", repository=repository)
    assert completed.returncode == 1 and completed.stderr.startswith("mine has no copy in ")
    usage = python_m("drbenchmark.model.cli", "--help", repository=repository)
    assert usage.returncode == 0 and all(command in usage.stdout for command in ("download", "list", "info", "remove", "publish"))


@pytest.mark.e2e
def test_run_reads_the_copy_of_its_model_and_writes_its_revision(tiny_bert, synthetic_data, tmp_path):
    """A model that is given by its short name is trained from its copy, without the network: the results say which model and which corpus they are of."""
    repository = tmp_path / "repository"
    recipe = repository / "recipes" / "cas"
    recipe.mkdir(parents=True)
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    for name in ("scripts", "yaml"):
        shutil.copytree(RECIPES / "cas" / name, recipe / name, ignore=shutil.ignore_patterns("__pycache__"))
    os.symlink(synthetic_data, repository / "corpora")
    # The copy of a model of the Hub, as `download` saves it
    copy = repository / "models" / "pretrained" / "Tiny-Org" / "Tiny-BERT"
    shutil.copytree(tiny_bert, copy)
    (copy / "model.json").write_text(json.dumps({"name": "Tiny-Org/Tiny-BERT", "revision": COMMIT, "saved": "2026-01-31"}))
    (repository / "models.yaml").write_text("Tiny: Tiny-Org/Tiny-BERT\n")

    completed = python_m("drbenchmark.train.cli", "--tasks", "cas-pos", "--models", "tiny", "--epochs", "1", "--offline", "true", repository=repository, cwd=tmp_path)
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
    (results,) = (repository / "runs" / "cas-pos").glob("*.json")
    written = read_json(results)

    hyperparameters = written["hyperparameters"]
    assert (hyperparameters["model"], hyperparameters["hub_model_name"], hyperparameters["model_name"]) == (
        "Tiny-Org/Tiny-BERT", "Tiny-Org/Tiny-BERT", "models/pretrained/Tiny-Org/Tiny-BERT")
    manifest = read_json(synthetic_data / "cas" / "pos" / "corpus.json")
    assert written["sources"] == {
        "model": {"name": "Tiny-Org/Tiny-BERT", "revision": COMMIT},
        "corpus": {"corpus": "cas", "subset": "pos", "source": {"type": "synthetic"}, "fingerprint": manifest["fingerprint"], "saved": manifest["saved"]},
    }
    # The model that the run kept says the same, and its card names the model of the Hub
    kept = repository / "models" / "fine_tuned" / "cas-pos" / results.stem
    assert read_json(kept / "drbenchmark.json")["sources"] == written["sources"]
    assert "base_model: Tiny-Org/Tiny-BERT" in (kept / "README.md").read_text().splitlines()

    # The same run with the name of the model, with the network: it is not computed again
    again = python_m("drbenchmark.train.cli", "--tasks", "cas-pos", "--models", "Tiny-Org/Tiny-BERT", "--epochs", "1", "--offline", "false", repository=repository)
    assert "INFO::1 run(s): 0 computed, 1 already computed, 0 failed" in again.stderr
    # The commands find the run by the short name of its model
    listed = python_m("drbenchmark.model.cli", "list", "--fine-tuned", "--model", "TINY", repository=repository)
    assert listed.returncode == 0 and listed.stdout.splitlines()[1].split()[:3] == ["cas-pos", "Tiny-Org/Tiny-BERT", "0"]
