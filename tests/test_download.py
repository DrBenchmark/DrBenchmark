"""Tests of the command that saves the models where they are read without the network.

Nothing is downloaded: the functions that download are replaced by ones that record
where the models are saved. It has to be where the recipes read them, wherever the
command is run from.
"""

import datetime
import os
import sys
import types

import pytest

from helpers import MODELS_FILE, MODELS_OF_THE_FILE, REPO, Task, read_json, use_repository, use_stores

from drbenchmark.model import cli as model_cli, store as model_store
from drbenchmark.train import arguments as script_arguments


class Saved:
    """Stands for a model or a tokenizer: records the directories it is saved to."""

    def __init__(self):
        self.directories = []

    def save_pretrained(self, directory):
        os.makedirs(directory, exist_ok=True)
        self.directories.append(os.path.realpath(directory))


def test_models_to_download_are_the_ones_of_the_models_file(monkeypatch, tmp_path):
    """Neither the empty lines nor the comments of `models.txt` are models to download."""
    (tmp_path / "models.txt").write_text(MODELS_FILE)
    use_repository(monkeypatch, tmp_path)
    assert model_store.models_to_evaluate() == MODELS_OF_THE_FILE


@pytest.fixture
def download_models(monkeypatch, tmp_path):
    """Run `python -m drbenchmark.model.cli download` with arguments, in a repository that has a `models.txt`: the models it saves."""
    (tmp_path / "models.txt").write_text(MODELS_FILE)
    use_repository(monkeypatch, tmp_path)
    saved = []
    monkeypatch.setattr(model_cli, "save_locally", saved.append)

    def download(*arguments):
        saved.clear()
        monkeypatch.setattr(sys, "argv", ["cli", "download", *arguments])
        model_cli.main()
        return list(saved)

    return download


def test_models_of_the_models_file_are_saved_by_default(download_models):
    assert download_models() == MODELS_OF_THE_FILE


def test_models_given_on_the_command_line_are_saved(download_models):
    """Other models than the ones of `models.txt`."""
    assert download_models("Dr-BERT/DrBERT-7GB") == ["Dr-BERT/DrBERT-7GB"]
    assert download_models("another/model", "first/model") == ["another/model", "first/model"]


def test_models_are_needed(download_models, tmp_path):
    """Without `models.txt`, the command says how to give the models instead of failing on the file."""
    (tmp_path / "models.txt").unlink()
    with pytest.raises(SystemExit) as stopped:
        download_models()
    assert stopped.value.code == f"`models.txt` is not in {tmp_path}: give the models to save, `download <model> ...`."
    # The file is not needed when the models are given
    assert download_models("another/model") == ["another/model"]


def test_model_is_saved_where_the_recipes_read_it(monkeypatch, tmp_path):
    """Under its name: the organisation and the model are directories, as on the HuggingFace Hub."""
    saved = Saved()
    for name in ("AutoModel", "AutoTokenizer"):
        monkeypatch.setattr(f"transformers.{name}", types.SimpleNamespace(from_pretrained=lambda model_name: saved))
    use_stores(monkeypatch, tmp_path / "stores")
    monkeypatch.chdir(tmp_path)

    copy = tmp_path / "stores" / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    assert model_store.save_locally("Dr-BERT/DrBERT-7GB") == str(copy)
    assert saved.directories == [str(copy)] * 2
    # What the copy is: the runs of the model that is given by this directory are the ones of the model
    manifest = read_json(copy / "model.json")
    assert (manifest["name"], manifest["saved"]) == ("Dr-BERT/DrBERT-7GB", datetime.date.today().isoformat())
    assert [path.name for path in tmp_path.iterdir()] == ["stores"]

    # The scripts of the recipes read the model there, with or without the network
    task = Task("cas-pos")
    for offline in ("True", "False"):
        monkeypatch.setattr(sys, "argv", [task.script, f"--config={task.config_path}", "--model=Dr-BERT/DrBERT-7GB", "--offline", offline])
        args = script_arguments.parse_args()
        assert (args.model, args.model_name) == ("Dr-BERT/DrBERT-7GB", str(copy))


def test_copies_of_the_real_repository_are_in_its_models():
    assert model_store.local_copy("Dr-BERT/DrBERT-7GB") == str(REPO / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB")
