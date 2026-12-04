"""Tests of the models: the file that lists them, their copies, and the command that manages them and the models that the runs kept.

Nothing is downloaded and nothing is published: the HuggingFace Hub is replaced by objects that
record what they are asked for. The command that saves a model is run against a double of the
Hub, with the library that talks to it, in `test_download.py`.
"""

import datetime
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import types

import pytest

from helpers import (MODELS_FILE, MODELS_OF_THE_FILE, RECIPES, REPO, Runs, Task, copy_package, files_of, python_m, read_json, use_repository,
                     use_stores, write_manifest_of_a_copy)

from drbenchmark.model import cli, fine_tuned, store
from drbenchmark.train import arguments as script_arguments, run as run_module

MODEL = "Some-Org/Some-Model"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
HUB = "on a machine that has access to the HuggingFace Hub"


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """A repository that has the file of the models of the tests: the package that is imported reads and writes there."""
    root = tmp_path / "repository"
    root.mkdir()
    (root / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: almanach/camembert-base\n")
    use_repository(monkeypatch, root)
    # What a tool was already told of its copies is not kept from one test to the next
    monkeypatch.setattr(store, "TOLD", set())
    return root


@pytest.fixture
def model_command(repository, monkeypatch, capsys):
    """Run `python -m drbenchmark.model.cli` with arguments, in the repository of the test: the lines that it prints."""
    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["cli", *(str(argument) for argument in arguments)])
        capsys.readouterr()
        try:
            cli.main()
        except SystemExit as stopped:
            # The status of a command that says with it what it found
            run.status = stopped.code
        else:
            run.status = 0
        return capsys.readouterr().out.splitlines()

    return run


def refused(command, *arguments):
    with pytest.raises(cli.ModelError) as error:
        command(*arguments)
    return str(error.value)


def copy_of(repository, name, revision=COMMIT, weights=1500, earlier=False):
    """The copy of a model, as `download` saves it.

    `revision=...`: a model that was put there by hand, without a manifest. `earlier`: a copy
    that an earlier version saved, whose manifest does not list its files.
    """
    directory = repository / "models" / "pretrained" / name
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    (directory / "model.safetensors").write_bytes(b"0" * weights)
    if earlier:
        (directory / "model.json").write_text(json.dumps({"name": name, "revision": revision, "saved": "2026-01-31"}))
    elif revision is not ...:
        write_manifest_of_a_copy(directory, name, revision)
    return directory


def size_of(directory):
    """The size of a directory, as the command prints it."""
    return fine_tuned.as_size(fine_tuned.size_of(directory))


@pytest.fixture
def saved(monkeypatch):
    """The models that `download` saves, instead of the HuggingFace Hub: [(model, revision)]. A model whose name has `Unknown` is refused."""
    saved = []

    def save_locally(name, revision=None):
        if "Unknown" in name:
            raise store.CopyError(f"{name} is not a model of the HuggingFace Hub.")
        saved.append((name, revision))
        copy = store.local_copy(name)
        shutil.rmtree(copy, ignore_errors=True)
        os.makedirs(copy)
        with open(os.path.join(copy, "config.json"), "w") as f:
            f.write("{}")
        write_manifest_of_a_copy(copy, name, revision or COMMIT)
        return copy

    monkeypatch.setattr(store, "save_locally", save_locally)
    return saved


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


# The models that were added since the paper, as the HuggingFace Hub writes their names: its answers do not depend on their case, the copies and the runs do
ADDED_MODELS = {
    "DoctoBERT": "doctolib-lab/doctobert-fr-base", "DoctoModernBERT-base": "doctolib-lab/doctomodernbert-fr-base",
    "DoctoModernBERT-large": "doctolib-lab/doctomodernbert-fr-large", "ModernCamemBERT-BIO-base": "almanach/ModernCamemBERT-bio-base",
    "ModernCamemBERT-BIO-large": "almanach/ModernCamemBERT-bio-large", "ModernCamemBERT-BIO-v2-base": "almanach/ModernCamemBERT-bio-v2-base",
    "ModernCamemBERT-BIO-v2-large": "almanach/ModernCamemBERT-bio-v2-large", "ModernCamemBERT": "almanach/moderncamembert-base",
    "CamemBERTv2": "almanach/camembertv2-base", "ModernBERT-BIO": "almanach/ModernBERT-bio-base", "TransBERT-BIO": "jknafou/TransBERT-bio-fr",
    "AliBERT": "quinten-datalab/AliBERT-7GB", "EuroBERT-210m": "EuroBERT/EuroBERT-210m", "EuroBERT-610m": "EuroBERT/EuroBERT-610m",
    "ModernBERT": "answerdotai/ModernBERT-base", "BioClinical-ModernBERT": "thomas-sounack/BioClinical-ModernBERT-base",
}


def test_models_file_has_a_part_for_each_architecture(repository):
    """The encoders and the decoders: a model is the one of a part, which says its architecture, and it is still named by its short name."""
    (repository / "models.yaml").write_text(
        "# The models\nencoders:\n  # The ones of the paper\n  First: first/model\n\n  Second:   second/model  \n"
        "decoders:\n  Writer: writer/model\n  Mine: /a/directory\n")
    assert store.models_by_architecture() == {
        "encoder": {"First": "first/model", "Second": "second/model"}, "decoder": {"Writer": "writer/model", "Mine": "/a/directory"}}
    # The models of the file are the ones of its parts, in its order: what reads the file reads them as before
    assert store.models_file() == {"First": "first/model", "Second": "second/model", "Writer": "writer/model", "Mine": "/a/directory"}
    assert list(store.models_file()) == ["First", "Second", "Writer", "Mine"] and store.models_to_evaluate()[2:] == ["writer/model", "/a/directory"]
    assert store.model_of_short_name("writer") == "writer/model" and store.short_name("writer/model") == "Writer"
    # The architecture of a model, by its name or its short name, whatever their case: an encoder for a model that the file does not have
    assert [store.architecture_of(name) for name in ("First", "second/model", "WRITER", "Writer/Model", "/a/directory", "mine")] == [
        "encoder", "encoder", "decoder", "decoder", "decoder", "decoder"]
    assert store.architecture_of("another/model") == "encoder" and (store.ENCODER, store.DECODER) == ("encoder", "decoder")
    # The parts in another order, and a part that has no model or that is not there
    (repository / "models.yaml").write_text("decoders:\n  Writer: writer/model\nencoders:\n")
    assert store.models_by_architecture() == {"decoder": {"Writer": "writer/model"}, "encoder": {}} and list(store.models_file()) == ["Writer"]
    (repository / "models.yaml").write_text("encoders:\n  First: first/model\n")
    assert store.models_by_architecture() == {"encoder": {"First": "first/model"}, "decoder": {}}
    (repository / "models.yaml").write_text("encoders:\ndecoders:\n")
    assert store.models_by_architecture() == {"encoder": {}, "decoder": {}} and store.models_to_evaluate() == []


def test_models_file_without_parts_lists_encoders(repository):
    """The file as it was written before it had parts: one line for each model, which are all encoders."""
    (repository / "models.yaml").write_text(MODELS_FILE)
    assert store.models_by_architecture() == {"encoder": {"First": "first/model", "Second": "second/model"}, "decoder": {}}
    assert [store.architecture_of(name) for name in ("first", "second/model", "another/model")] == ["encoder"] * 3
    (repository / "models.yaml").write_text("# Nothing yet\n")
    assert store.models_by_architecture() == {"encoder": {}, "decoder": {}}
    # Without the file, a model is an encoder: what needs the file says that it is not there
    (repository / "models.yaml").unlink()
    assert store.architecture_of("first/model") == "encoder"
    with pytest.raises(FileNotFoundError):
        store.models_by_architecture()


@pytest.mark.parametrize("content, expected", [
    # A line out of the parts, a part that is not one of them, and a part that is not made of lines
    ("encoders:\n  First: first/model\nSecond: second/model\n", "each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`, in the part of the architecture of the model, `encoders:`, `decoders:`"),
    ("encoders:\n  First: first/model\nseq2seq:\n  Second: second/model\n", "each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`, in the part of the architecture of the model, `encoders:`, `decoders:`"),
    ("encoders:\n  - first/model\n", "each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`, in the part of the architecture of the model, `encoders:`, `decoders:`"),
    ("encoders:\n  First:\n    model: first/model\n", "each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`, in the part of the architecture of the model, `encoders:`, `decoders:`"),
    ("encoders: first/model\ndecoders:\n", "each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`, in the part of the architecture of the model, `encoders:`, `decoders:`"),
    # A short name stands for one model, and a model has one architecture
    ("encoders:\n  Same: first/model\ndecoders:\n  same: second/model\n", "same is the short name of two models, in `encoders:` and in `decoders:`"),
    ("encoders:\n  First: some/model\ndecoders:\n  Second: Some/Model\n", "Some/Model is a model of two architectures, in `encoders:` and in `decoders:`"),
])
def test_parts_of_the_models_file_that_cannot_be_read_are_said(content, expected, repository):
    (repository / "models.yaml").write_text(content)
    with pytest.raises(store.ModelsFileError) as error:
        store.models_by_architecture()
    assert str(error.value) == f"{repository}/models.yaml: {expected}"
    with pytest.raises(store.ModelsFileError):
        store.models_file()


def test_models_file_of_the_repository_has_the_models_of_the_paper():
    """The eight models of the paper, in its order, then the ones that were added since: they are its encoders."""
    parts = read_parts(REPO / "models.yaml")
    # A part for each architecture: the decoders have theirs, which has no model yet
    assert list(parts) == ["encoders", "decoders"] and parts["decoders"] is None
    models = read_models(REPO / "models.yaml")
    assert list(models)[:8] == ["CamemBERT", "CamemBERTa", "FlauBERT", "XLM-RoBERTa", "PubMedBERT", "DrBERT-FS", "DrBERT-CP", "CamemBERT-BIO"]
    assert models["DrBERT-FS"] == "Dr-BERT/DrBERT-7GB" and len(set(models.values())) == len(models) == 24
    assert dict(list(models.items())[8:]) == ADDED_MODELS and list(models)[8:] == list(ADDED_MODELS)
    # A short name does not look like the name of a repository of the Hub, nor like a path
    assert not any("/" in short or " " in short for short in models)
    # A model is named by its short name whatever its case, and by its name: none is taken for another one
    assert len({short.lower() for short in models}) == len({model.lower() for model in models.values()}) == 24
    assert not {short.lower() for short in models} & {model.lower() for model in models.values()}


def test_models_whose_code_may_be_executed_are_models_of_the_file():
    """`config.yaml` names the two EuroBERT models: the ones of the file that have the code of their own classes, before transformers 5."""
    import yaml

    named = yaml.safe_load((REPO / "config.yaml").read_text())["trust_remote_code"]
    assert named == ["EuroBERT/EuroBERT-210m", "EuroBERT/EuroBERT-610m"] and set(named) <= set(read_models(REPO / "models.yaml").values())


def read_parts(path):
    import yaml

    return yaml.safe_load(path.read_text())


def read_models(path):
    """The encoders of the file of the repository: the models that it had before it had parts."""
    return read_parts(path)["encoders"]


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


def test_name_of_a_model_of_the_file_is_the_one_of_the_file_whatever_its_case(repository, tmp_path, monkeypatch):
    """The HuggingFace Hub answers for `dr-bert/drbert-7gb` too: typed so, it is the model of the file, not a second one with a copy and runs of its own."""
    name, place = "Dr-BERT/DrBERT-7GB", str(repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB")
    for typed in ("Dr-BERT/DrBERT-7GB", "dr-bert/drbert-7gb", "DR-BERT/DRBERT-7GB", "Dr-Bert/DrBert-7GB", "drbert-fs"):
        assert store.resolve(typed) == store.Model(name, name, name)
        assert store.resolve(typed, offline=True) == store.Model(name, place, name)
        assert store.short_name(typed) == "DrBERT-FS"
    assert store.as_in_the_file("dr-bert/drbert-7gb") == name
    # A file that has a model under two cases keeps what it says of each, and its first one is the one of any other case
    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: almanach/camembert-base\nLower: dr-bert/drbert-7gb\n")
    assert [store.as_in_the_file(typed) for typed in (name, "dr-bert/drbert-7gb", "DR-BERT/DRBERT-7GB")] == [name, "dr-bert/drbert-7gb", name]
    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: almanach/camembert-base\n")
    # A model that the file does not have keeps the name that is typed
    assert store.resolve("another/Model") == store.Model("another/Model", "another/Model", "another/Model")
    assert store.as_in_the_file("another/Model") == "another/Model" and store.short_name("another/Model") == "another/Model"
    # A directory is the one that its path says, whatever the file has
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dr-bert" / "drbert-7gb").mkdir(parents=True)
    assert store.resolve("dr-bert/drbert-7gb") == store.Model(str(tmp_path / "dr-bert" / "drbert-7gb"), str(tmp_path / "dr-bert" / "drbert-7gb"), None)
    # From the current directory, or from the root of the repository
    (repository / "dr-bert" / "DrBERT-7GB").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    assert store.resolve("dr-bert/DrBERT-7GB") == store.Model("dr-bert/DrBERT-7GB", str(repository / "dr-bert" / "DrBERT-7GB"), None)
    # Without the file, a name is what it is
    (repository / "models.yaml").unlink()
    assert store.as_in_the_file("dr-bert/drbert-7gb") == "dr-bert/drbert-7gb" and store.resolve("dr-bert/drbert-7gb").name == "dr-bert/drbert-7gb"


def test_copy_that_was_saved_under_another_case_is_the_copy_of_the_model_of_the_file(repository):
    """As a copy that an earlier `download dr-bert/drbert-7gb` saved on a disk that does not tell the cases apart: its runs are the ones of the model of the file."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    write_manifest_of_a_copy(copy, "dr-bert/drbert-7gb")
    expected = store.Model("Dr-BERT/DrBERT-7GB", str(copy), "Dr-BERT/DrBERT-7GB")
    for reference in ("drbert-fs", "Dr-BERT/DrBERT-7GB", "dr-bert/drbert-7gb", str(copy)):
        assert store.resolve(reference) == store.resolve(reference, offline=True) == expected
    assert [name for name, _, _ in store.saved_copies()] == ["Dr-BERT/DrBERT-7GB"]
    # The copy of a model that the file does not have keeps the name of its manifest
    other = copy_of(repository, "Other/Model")
    write_manifest_of_a_copy(other, "other/model")
    assert store.resolve(str(other)) == store.Model("other/model", str(other), "other/model")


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
    # Or by its name in another case, for which the Hub answers too: the run is not the one of a second model
    for short in ("DrBERT-FS", "drbert-fs", "dr-bert/drbert-7gb"):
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
# The copies of the models: what a copy is
# ---------------------------------------------------------------------------------------------

def test_copy_of_a_model_is_under_its_name(repository):
    """The organisation and the model are directories, as on the HuggingFace Hub."""
    assert store.local_copy("Dr-BERT/DrBERT-7GB") == str(repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB")
    assert store.local_copy("some-model") == str(repository / "models" / "pretrained" / "some-model")
    # The copies of the real repository are in its models
    assert store.local_copy.__module__ == "drbenchmark.model.store"


TRAINING_STATE = ["optimizer.pt", "scaler.pt", "scheduler.pt", "trainer_state.json", "training_args.bin"] + [f"rng_state_{n}.pth" for n in range(128)]
# The files whose names begin with a dot, as the ones of Git that every repository has: none of them is copied
HIDDEN = [".gitattributes", ".gitignore", "runs/.gitkeep"]
# The files of repositories of models of `models.yaml`, as the HuggingFace Hub listed them in November 2026:
# (files, the ones that are not copied, besides the ones whose names begin with a dot)
REPOSITORIES = {
    # Only the weights of PyTorch that are a pickle, and what its training left: 887 MB of 1.3 GB
    "Dr-BERT/DrBERT-7GB": (
        [".gitattributes", "README.md", "config.json", "pytorch_model.bin", "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer.json",
         "tokenizer_config.json", "runs/1671910582.5292737/events.out.tfevents.1671910582.r7i6n5.3676856.1",
         "runs/events.out.tfevents.1671910582.r7i6n5.3676856.0", *TRAINING_STATE],
        ["runs/1671910582.5292737/events.out.tfevents.1671910582.r7i6n5.3676856.1", "runs/events.out.tfevents.1671910582.r7i6n5.3676856.0", *TRAINING_STATE],
    ),
    # Safetensors weights, which are read: the pickle is not, nor the weights of TensorFlow, nor the model that was compiled for another machine
    "almanach/camembert-bio-base": (
        [".gitattributes", ".gitignore", "README.md", "camembert-bio-logo.png", "config.json", "model.safetensors", "neuron/config.json",
         "neuron/model.neuron", "neuron/sentencepiece.bpe.model", "neuron/special_tokens_map.json", "neuron/tokenizer.json",
         "neuron/tokenizer_config.json", "pytorch_model.bin", "sentencepiece.bpe.model", "special_tokens_map.json", "tf_model.h5", "tokenizer.json",
         "tokenizer_config.json"],
        ["neuron/model.neuron", "pytorch_model.bin", "tf_model.h5"],
    ),
    # A checkpoint of TensorFlow, whose name is its own, and the logs of the training
    "almanach/camemberta-base": (
        [".gitattributes", "README.md", "added_tokens.json", "ckpt-3400.ckpt-137.data-00000-of-00001", "ckpt-3400.ckpt-137.index", "config.json",
         "model.safetensors", "pytorch_model.bin", "runs/.gitkeep", "runs/eval/events.out.tfevents.1658662619.nefgpu54.32602.453.v2",
         "runs/train/p1/events.out.tfevents.1658662619.nefgpu54.32602.461.v2", "runs/training_summary.txt", "special_tokens_map.json", "spm.model",
         "tokenizer.json", "tokenizer_config.json"],
        ["ckpt-3400.ckpt-137.data-00000-of-00001", "ckpt-3400.ckpt-137.index", "pytorch_model.bin",
         "runs/eval/events.out.tfevents.1658662619.nefgpu54.32602.453.v2", "runs/train/p1/events.out.tfevents.1658662619.nefgpu54.32602.461.v2"],
    ),
    "FacebookAI/xlm-roberta-base": (
        [".gitattributes", "README.md", "config.json", "flax_model.msgpack", "model.onnx", "model.safetensors", "pytorch_model.bin",
         "sentencepiece.bpe.model", "tf_model.h5", "tokenizer.json", "tokenizer_config.json"],
        ["flax_model.msgpack", "model.onnx", "pytorch_model.bin", "tf_model.h5"],
    ),
    # No tokenizer.json: the vocabulary is the only file of its tokenizer, with its licence next to it
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": (
        [".gitattributes", "LICENSE.md", "README.md", "config.json", "flax_model.msgpack", "pytorch_model.bin", "tokenizer_config.json", "vocab.txt"],
        ["flax_model.msgpack"],
    ),
    "flaubert/flaubert_base_uncased": ([".gitattributes", "README.md", "config.json", "merges.txt", "pytorch_model.bin", "tokenizer_config.json", "vocab.json"], []),
    # Models that were added since the paper, with two of the logs of a training that has thousands of them.
    # The logs of two stages of its training, and a logo
    "doctolib-lab/doctobert-fr-base": (
        [".gitattributes", "LICENSE", "README.md", "assets/logo_doctobert.png", "config.json", "model.safetensors", "pytorch_model.bin",
         "runs/stage1/events.out.tfevents.1781806019.jean-zay2.3226951.0", "runs/stage2/events.out.tfevents.1781806068.jean-zay2.3226951.1",
         "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"],
        ["pytorch_model.bin", "runs/stage1/events.out.tfevents.1781806019.jean-zay2.3226951.0", "runs/stage2/events.out.tfevents.1781806068.jean-zay2.3226951.1"],
    ),
    "almanach/ModernCamemBERT-bio-v2-large": (
        [".gitattributes", "README.md", "camembert-bio-logo.png", "config.json", "model.safetensors", "pareto_doc_ner.png", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json"],
        [],
    ),
    # 6,278 files: a checkpoint of 1.7 GB that its training left, under a name of its own, and 6,268 logs in two levels of directories
    "almanach/moderncamembert-base": (
        [".gitattributes", "README.md", "config.json", "model.safetensors", "p3_final_ckpt.pt", "pytorch_model.bin", "special_tokens_map.json",
         "summaries/camembertv3-base-p2/camembertv3-base-p2/events.out.tfevents.1740715213.jzxh001.3324161.52",
         "summaries/camembertv3-base-p2/camembertv3-base-p2/events.out.tfevents.1740715213.jzxh001.3324162.1", "tokenizer.json", "tokenizer_config.json", "vocab.txt"],
        ["p3_final_ckpt.pt", "pytorch_model.bin", "summaries/camembertv3-base-p2/camembertv3-base-p2/events.out.tfevents.1740715213.jzxh001.3324161.52",
         "summaries/camembertv3-base-p2/camembertv3-base-p2/events.out.tfevents.1740715213.jzxh001.3324162.1"],
    ),
    # The summary of its training is a text, which is copied
    "almanach/camembertv2-base": (
        [".gitattributes", "README.md", "config.json", "model.safetensors", "pytorch_model.bin", "special_tokens_map.json",
         "summaries/eval/p1/20240813-214605/events.out.tfevents.1723578365.jzxh279.203800.0.v2",
         "summaries/eval/p1/20240814-120817/events.out.tfevents.1723630097.jzxh033.1616687.0.v2", "summaries/training_summary.txt", "tf_model.h5",
         "tokenizer.json", "tokenizer_config.json"],
        ["pytorch_model.bin", "summaries/eval/p1/20240813-214605/events.out.tfevents.1723578365.jzxh279.203800.0.v2",
         "summaries/eval/p1/20240814-120817/events.out.tfevents.1723630097.jzxh033.1616687.0.v2", "tf_model.h5"],
    ),
    # The results and the log of its training are texts too
    "jknafou/TransBERT-bio-fr": (
        [".gitattributes", "README.md", "all_results.json", "assets/logo/transbert-dark.svg", "assets/logo/transbert.svg", "config.json", "french_log_final.out",
         "model.safetensors", "pytorch_model.bin", "sentencepiece.bpe.model", "special_tokens_map.json", "test_set_results.json", "tokenizer.json",
         "tokenizer_config.json", "training_args.bin"],
        ["pytorch_model.bin", "training_args.bin"],
    ),
    # Only weights that are a pickle
    "quinten-datalab/AliBERT-7GB": (
        [".gitattributes", "README.md", "config.json", "pytorch_model.bin", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"], []),
    # The code of its own classes is copied: it is what loads the model, when config.yaml names it
    "EuroBERT/EuroBERT-210m": (
        [".gitattributes", "README.md", "config.json", "configuration_eurobert.py", "img/banner.png", "img/code_math.png", "img/long_context.png",
         "img/multilingual.png", "model.safetensors", "modeling_eurobert.py", "pytorch_model.bin", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"],
        ["pytorch_model.bin"],
    ),
    # 1.9 GB of exports of the model
    "answerdotai/ModernBERT-base": (
        [".gitattributes", "README.md", "config.json", "model.safetensors", "onnx/model.onnx", "onnx/model_bnb4.onnx", "onnx/model_fp16.onnx", "onnx/model_int8.onnx",
         "onnx/model_q4.onnx", "onnx/model_q4f16.onnx", "onnx/model_quantized.onnx", "onnx/model_uint8.onnx", "pytorch_model.bin", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json"],
        ["onnx/model.onnx", "onnx/model_bnb4.onnx", "onnx/model_fp16.onnx", "onnx/model_int8.onnx", "onnx/model_q4.onnx", "onnx/model_q4f16.onnx",
         "onnx/model_quantized.onnx", "onnx/model_uint8.onnx", "pytorch_model.bin"],
    ),
}


@pytest.mark.parametrize("name", REPOSITORIES)
def test_copy_has_the_files_that_a_load_reads(name):
    """The weights that `from_pretrained` reads, and every file that a tokenizer may read: what no load of PyTorch reads is left out."""
    files, expected = REPOSITORIES[name]
    expected = expected + [file for file in HIDDEN if file in files]
    assert ".gitattributes" in expected
    copied, not_copied = store.selection(files)
    assert not_copied == sorted(expected) and copied == sorted(set(files) - set(expected))
    # A copy that is carried with `cp -r <copy>/* <there>/` is whole: none of its files is one that `*` leaves
    assert not [file for file in copied if any(part.startswith(".") for part in file.split("/"))]
    # One set of weights, the one that is read, and the configuration
    assert [file for file in copied if file in store.WEIGHTS] in (["model.safetensors"], ["pytorch_model.bin"]) and "config.json" in copied
    assert store.check_selection(name, COMMIT, copied, not_copied) is None


@pytest.mark.parametrize("files, not_copied", [
    # The weights of PyTorch that are a pickle are the ones that are read, unless safetensors ones are at the root
    (["config.json", "pytorch_model.bin"], []),
    (["config.json", "model.safetensors", "pytorch_model.bin"], ["pytorch_model.bin"]),
    (["config.json", "model.fp16.safetensors", "pytorch_model.bin"], []),
    (["config.json", "exports/model.safetensors", "sub/model.safetensors", "pytorch_model.bin"], []),
    (["config.json", "adapter_model.safetensors", "pytorch_model.bin"], []),
    # Weights in several files, with the file that lists them
    (["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
      "pytorch_model.bin.index.json", "pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"],
     ["pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin", "pytorch_model.bin.index.json"]),
    (["config.json", "pytorch_model.bin.index.json", "pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"], []),
    # A pickle that is not at the root is not the one that is read: it is not known, and copied
    (["config.json", "model.safetensors", "sub/pytorch_model.bin"], []),
    # Exports, at the root or in their directories, checkpoints of a training, and code that a directory would run
    (["config.json", "model.safetensors", "model.onnx", "onnx/model_quantized.onnx", "onnx/config.json", "openvino/openvino_model.bin",
      "openvino_model.xml", "coreml/model.mlpackage/Manifest.json", "model.tflite", "model.gguf", "rust_model.ot", "checkpoint-500/model.safetensors",
      "checkpoint-500/config.json", "custom_generate/generate.py", "model.mlmodel"],
     ["checkpoint-500/config.json", "checkpoint-500/model.safetensors", "coreml/model.mlpackage/Manifest.json", "custom_generate/generate.py", "model.gguf",
      "model.mlmodel", "model.onnx", "model.tflite", "onnx/config.json", "onnx/model_quantized.onnx", "openvino/openvino_model.bin", "openvino_model.xml", "rust_model.ot"]),
    # What a training left, whatever its name: the checkpoint of 1.7 GB of almanach/moderncamembert-base, the states of a training in a directory
    (["config.json", "model.safetensors", "pytorch_model.bin", "p3_final_ckpt.pt", "vocab.txt", "last.pth", "states/optimizer.pt", "states/rng_state_3.pth",
      "summaries/p2/events.out.tfevents.1740715213.jzxh001.3324161.52", "summaries/training_summary.txt"],
     ["last.pth", "p3_final_ckpt.pt", "pytorch_model.bin", "states/optimizer.pt", "states/rng_state_3.pth", "summaries/p2/events.out.tfevents.1740715213.jzxh001.3324161.52"]),
    # The files of the tokenizers are never chosen by their names: whatever looks like one is copied
    (["config.json", "model.safetensors", "vocab.bin", "vocab.pkl", "spm.model", "tokenizer.model", "bpe.codes", "dict.txt", "source.spm", "merges.txt",
      "chat_template.jinja", "additional_chat_templates/tool.jinja", "generation_config.json", "1_Pooling/config.json", "sub/tf_model.h5", "MODEL.ONNX"], []),
    # A file that has the name of the manifest would be taken for it: in any case, a disk may not tell `Model.json` from it
    (["config.json", "model.safetensors", "model.json"], ["model.json"]),
    (["config.json", "model.safetensors", "Model.json", "MODEL.JSON", "sub/Model.json", "model.json.txt"], ["MODEL.JSON", "Model.json"]),
    # The files and the directories whose names begin with a dot, at the root and in the directories: the ones of Git, and what tools leave.
    # Not a file whose name only has a dot in it
    (["config.json", "model.safetensors", ".gitattributes", ".gitignore", "runs/.gitkeep", "a/b/.gitattributes", ".github/workflows/check.yml",
      ".DS_Store", ".mdl", "sub/.hidden/vocab.txt", "legit.json", "sub/legit.json", "gitattributes", "tokenizer.git.json", "a.b/c.d.json", "sub/a..b"],
     [".DS_Store", ".gitattributes", ".github/workflows/check.yml", ".gitignore", ".mdl", "a/b/.gitattributes", "runs/.gitkeep", "sub/.hidden/vocab.txt"]),
])
def test_what_is_left_out_of_a_copy(files, not_copied):
    assert store.selection(files) == (sorted(set(files) - set(not_copied)), not_copied)


def test_no_file_that_a_tokenizer_reads_is_left_out():
    """Whatever the tokenizer of a model: the vocabulary files of every class of the library that is installed are copied.

    A tokenizer that does not find one of its files seldom says so: it is built from another
    one, and gives other tokens.
    """
    from transformers.models.auto.tokenization_auto import TOKENIZER_MAPPING_NAMES, tokenizer_class_from_name

    names = set()
    for classes in TOKENIZER_MAPPING_NAMES.values():
        for name in classes if isinstance(classes, (tuple, list)) else (classes,):
            try:
                tokenizer = tokenizer_class_from_name(name) if name else None
            except Exception:
                # A class that needs a library that is not installed
                continue
            names.update(getattr(tokenizer, "vocab_files_names", {}).values())
    assert {"vocab.txt", "tokenizer.json", "sentencepiece.bpe.model", "spm.model", "merges.txt", "vocab.json"} <= names and len(names) > 20
    # With the weights that make the other ones of PyTorch useless, and the files that every tokenizer reads
    files = sorted(names | {"config.json", "model.safetensors", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"})
    assert store.selection(files) == (files, [])


@pytest.mark.parametrize("files, expected", [
    (["README.md", "pytorch_model.bin"], f"{MODEL} has no config.json at the commit {COMMIT}: it is not a model that `transformers` loads. Nothing was saved."),
    (["config.json", "tf_model.h5", "flax_model.msgpack", "README.md"],
     f"{MODEL} has no weights that PyTorch loads at the commit {COMMIT}, neither model.safetensors nor pytorch_model.bin: only flax_model.msgpack, tf_model.h5. Nothing was saved."),
    (["config.json", "vocab.txt"], f"{MODEL} has no weights that PyTorch loads at the commit {COMMIT}, neither model.safetensors nor pytorch_model.bin. Nothing was saved."),
    # Weights that are elsewhere than where `from_pretrained` reads them
    (["config.json", "sub/model.safetensors"], f"{MODEL} has no weights that PyTorch loads at the commit {COMMIT}, neither model.safetensors nor pytorch_model.bin. Nothing was saved."),
    (["config.json", "model.safetensors", "../../elsewhere.txt"], f"{MODEL} has a file whose name is not one of a file of a repository, '../../elsewhere.txt': nothing was saved."),
    (["config.json", "model.safetensors", "/etc/elsewhere"], f"{MODEL} has a file whose name is not one of a file of a repository, '/etc/elsewhere': nothing was saved."),
    (["config.json", "model.safetensors", "sub\\..\\elsewhere"], f"{MODEL} has a file whose name is not one of a file of a repository, 'sub\\\\..\\\\elsewhere': nothing was saved."),
    (["config.json", "model.safetensors", ""], f"{MODEL} has a file whose name is not one of a file of a repository, '': nothing was saved."),
    # A file that has the name of the manifest, in any case, is not named among the weights of the other libraries
    (["config.json", "tf_model.h5", "Model.json", "model.json"],
     f"{MODEL} has no weights that PyTorch loads at the commit {COMMIT}, neither model.safetensors nor pytorch_model.bin: only tf_model.h5. Nothing was saved."),
])
def test_repository_that_is_not_a_model_is_refused(files, expected):
    """Before anything is downloaded: its copy could not be loaded."""
    with pytest.raises(store.CopyError) as error:
        store.check_selection(MODEL, COMMIT, *store.selection(files))
    assert str(error.value) == expected


def test_file_that_is_not_copied_may_be_named_as_windows_names_them():
    """The logs of a training that was sent from Windows, `runs\\<day>\\events.out.tfevents.<n>`: no load reads them, and the model is saved without them."""
    log = "runs\\May12_10-20-30_DESKTOP\\events.out.tfevents.1715509230.DESKTOP.1"
    copied, not_copied = store.selection(["config.json", "model.safetensors", log])
    assert (copied, not_copied) == (["config.json", "model.safetensors"], [log]) and store.check_selection(MODEL, COMMIT, copied, not_copied) is None


@pytest.mark.parametrize("files", [
    ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    ["config.json", "pytorch_model.bin.index.json", "pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"],
])
def test_weights_in_several_files_are_a_model(files):
    """`from_pretrained` reads the file that lists them: the repository is not refused as one without weights."""
    copied, not_copied = store.selection(files)
    assert (copied, not_copied) == (sorted(files), []) and store.check_selection(MODEL, COMMIT, copied, not_copied) is None


def test_copies_that_are_saved_are_found(repository):
    assert store.saved_copies() == []
    with_organisation = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    # A model of the Hub that has no organisation, and a copy that `download` did not save: a model in a directory
    alone = copy_of(repository, "some-model")
    by_hand = copy_of(repository, "Other/model", revision=...)
    (repository / "models" / "pretrained" / ".gitignore").write_text("*")
    (repository / "models" / "pretrained" / "Empty").mkdir()
    # What an interrupted download left next to a copy
    left = repository / "models" / "pretrained" / "Dr-BERT" / ".saving-DrBERT-7GB.0123"
    left.mkdir()
    (left / "config.json").write_text("{}")
    (repository / "models" / "fine_tuned" / "cas-pos" / "DrBenchmark-run").mkdir(parents=True)

    found = {name: (directory, manifest) for name, directory, manifest in store.saved_copies()}
    assert sorted(found) == ["Dr-BERT/DrBERT-7GB", "Other/model", "some-model"]
    assert found["Dr-BERT/DrBERT-7GB"] == (str(with_organisation), read_json(with_organisation / "model.json"))
    assert found["Dr-BERT/DrBERT-7GB"][1]["revision"] == COMMIT
    assert found["some-model"][0] == str(alone) and found["Other/model"] == (str(by_hand), None)


def test_many_files_are_not_all_named_to_a_reader(model_command, repository, hub, caplog):
    """A repository that has what its training left: more than a hundred files, which the manifest lists and a line of the command does not."""
    state = [f"rng_state_{number}.pth" for number in range(128)]
    hub.files.update({name: b"state" for name in state})
    with caplog.at_level(logging.INFO):
        copy = store.save_locally("Dr-BERT/DrBERT-7GB")
    not_copied = sorted(["optimizer.pt", "pytorch_model.bin", "tf_model.h5", *state])
    assert read_json(os.path.join(copy, "model.json"))["not_copied"] == not_copied
    assert caplog.messages[1].endswith(". Not copied, no load of PyTorch reads them: optimizer.pt, pytorch_model.bin, rng_state_0.pth, rng_state_1.pth, rng_state_10.pth, and 126 more")
    printed = json.loads("\n".join(model_command("info", "drbert-fs")[2:]))
    assert printed["not_copied"] == not_copied[:5] + ["and 126 more"] and printed["files"] == read_json(os.path.join(copy, "model.json"))["files"]
    # A few names are all given
    assert store.some_of(["a", "b", "c", "d", "e", "f"]) == ["a", "b", "c", "d", "e", "f"] and store.some_of(iter("abcdefg")) == ["a", "b", "c", "d", "e", "and 2 more"]


def test_what_a_directory_is_as_a_copy(repository):
    """A copy that is whole has the files of its manifest, with their sizes: a file that is cut or missing makes a damaged one."""
    whole = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    assert store.state_of(whole) == (store.WHOLE, None) and store.is_copy(whole)
    assert store.state_of(copy_of(repository, "Other/by-hand", revision=...)) == (store.BY_HAND, None)
    assert store.state_of(copy_of(repository, "Other/earlier", earlier=True)) == (store.EARLIER, None)
    assert store.state_of(copy_of(repository, "Other/moved", revision=None, earlier=True)) == (store.EARLIER, None)

    # Not copies: nothing, an empty directory, the one of an organisation, and what is not a directory
    for path in (repository / "nothing", repository / "models" / "pretrained" / "Other", whole / "config.json"):
        assert store.state_of(path) == (None, None) and not store.is_copy(path)
    (repository / "empty").mkdir()
    assert store.state_of(repository / "empty") == (None, None)

    (whole / "model.safetensors").write_bytes(b"0" * 700)
    assert store.state_of(whole) == (store.DAMAGED, "model.safetensors has 700 bytes instead of 1500")
    (whole / "model.safetensors").unlink()
    assert store.state_of(whole) == (store.DAMAGED, "model.safetensors is missing")
    # The same number of bytes is not looked at further: `verify` reads the files
    (whole / "model.safetensors").write_bytes(b"1" * 1500)
    assert store.state_of(whole) == (store.WHOLE, None)
    # A manifest that was cut, or that is not one
    for content in ('{"format": 1, "name": "Dr-BERT/DrB', "[]", ""):
        (whole / "model.json").write_text(content)
        assert store.state_of(whole) == (store.DAMAGED, "its manifest, model.json, cannot be read")
        assert store.manifest_of(whole) == {}


@pytest.mark.parametrize("files", [
    {"config.json": 2}, {"config.json": None}, {"config.json": [2, "digest"]}, {"config.json": {"size": "2"}}, {"config.json": {}},
    # One file among files that are described as `download` describes them
    {"config.json": {"size": 2}, "model.safetensors": 1500},
])
def test_manifest_that_download_does_not_write_is_one_that_cannot_be_read(files, repository):
    """Files that are not described with their sizes, in a manifest that somebody wrote: the copy is a damaged one, for what reads it and for `verify`."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (copy / "model.json").write_text(json.dumps({"format": 1, "name": "Dr-BERT/DrBERT-7GB", "revision": COMMIT, "saved": "2026-01-31", "files": files}))
    assert store.state_of(copy) == (store.DAMAGED, "its manifest, model.json, cannot be read")
    assert store.verify(copy) == ["its manifest, model.json, cannot be read"]
    assert store.damaged(store.resolve("drbert-fs")).startswith(f"The copy of Dr-BERT/DrBERT-7GB in {copy} is damaged: its manifest, model.json, cannot be read.\n")


def test_manifest_that_cannot_be_opened_is_one_that_cannot_be_read(repository, monkeypatch):
    """A file without the right to read it: the copy is a damaged one, not an error of Python."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    opened = open

    def refuse(file, *arguments, **options):
        # What the system answers for such a file. Its rights are not removed: root reads a file whatever they are
        if str(file) == str(copy / "model.json"):
            raise PermissionError(errno.EACCES, "Permission denied", str(file))
        return opened(file, *arguments, **options)

    monkeypatch.setattr("builtins.open", refuse)
    assert store.manifest_of(copy) == {} and store.state_of(copy) == (store.DAMAGED, "its manifest, model.json, cannot be read")


def test_files_of_the_directories_of_a_copy_are_looked_at(repository):
    """As `neuron/tokenizer.json` of almanach/camembert-bio-base: a copy that lost it, or where it was cut, is damaged."""
    copy = copy_of(repository, "almanach/camembert-bio-base", revision=...)
    (copy / "neuron").mkdir()
    (copy / "neuron" / "tokenizer.json").write_text("{}")
    write_manifest_of_a_copy(copy, "almanach/camembert-bio-base")
    assert store.state_of(copy) == (store.WHOLE, None)
    (copy / "neuron" / "tokenizer.json").write_text("{")
    assert store.state_of(copy) == (store.DAMAGED, "neuron/tokenizer.json has 1 bytes instead of 2")
    (copy / "neuron" / "tokenizer.json").unlink()
    assert store.state_of(copy) == (store.DAMAGED, "neuron/tokenizer.json is missing")


def test_directory_that_is_not_a_copy_is_not_read_as_one(repository):
    """An empty directory, or the one of an organisation, where the copy of a model would be: the model is read from the Hub, or is missing."""
    (repository / "models" / "pretrained" / "Some-Org" / "Some-Model").mkdir(parents=True)
    copy_of(repository, "almanach/camembert-base")
    for name in (MODEL, "almanach"):
        copy = str(repository / "models" / "pretrained" / name)
        assert store.resolve(name) == store.Model(name, name, name)
        offline = store.resolve(name, offline=True)
        assert offline == store.Model(name, copy, name)
        assert store.missing(offline, True).startswith(f"The model {name} is not a directory, and its copy is not in {copy}, where it is read in offline mode.\n")
        assert store.missing(store.resolve(name), False) is None
    # The copy is read, with or without the network
    assert store.resolve("camembert").location == str(repository / "models" / "pretrained" / "almanach" / "camembert-base")
    assert store.missing(store.resolve("camembert", offline=True), True) is None


def test_directory_that_somebody_filled_is_said(repository):
    """Files that are not a model, where the copy of a model would be: `download` only replaces them with `--force`, which the message gives."""
    place = repository / "models" / "pretrained" / "Some-Org" / "Some-Model"
    place.mkdir(parents=True)
    # What a file browser leaves in a directory that it showed is nothing
    (place / ".DS_Store").write_bytes(b"\0")
    assert not store.is_filled(place)
    assert store.missing(store.resolve(MODEL, offline=True), True).endswith(f"\nSave it with `python -m drbenchmark.model.cli download {MODEL}`, {HUB}.")
    (place / "tokenizer.json").write_text("{}")
    assert store.is_filled(place) and not store.is_copy(place)
    assert store.missing(store.resolve(MODEL, offline=True), True) == (
        f"The model {MODEL} is not a directory, and its copy is not in {place}, where it is read in offline mode: this directory has neither config.json nor model.json.\n"
        f"`python -m drbenchmark.model.cli download {MODEL} --force` replaces this directory, and what it has, by the copy of the model, {HUB}.")
    # Neither a copy, nor the directory of an organisation, whatever it has next to the copies of its models, nor a directory that is not there
    (place / "config.json").write_text("{}")
    (place.parent / "NOTES.txt").write_text("mine")
    assert not store.is_filled(place) and not store.is_filled(place.parent) and not store.is_filled(repository / "nothing")


def test_place_that_cannot_be_listed_is_said_in_a_sentence(model_command, repository, hub):
    """The copy that somebody else saved for themselves, in a repository that is shared: a directory that is there, and that this user cannot list."""
    place = copy_of(repository, MODEL)
    place.chmod(0)
    try:
        if os.access(place, os.R_OK):
            pytest.skip("this user reads every directory")
        assert not store.is_filled(place) and not store.is_copy(place)
        # What reads the model in offline mode, a run or a tool, says that its copy is not there
        expected = (f"The model {MODEL} is not a directory, and its copy is not in {place}, where it is read in offline mode.\n"
                    f"Save it with `python -m drbenchmark.model.cli download {MODEL}`, {HUB}.")
        assert store.missing(store.resolve(MODEL, offline=True), True) == expected
        with pytest.raises(SystemExit) as stopped:
            store.local_model(MODEL, offline=True)
        assert stopped.value.code == expected.replace("in offline mode", "with --offline") + " Or do not give --offline."
        # And `download` says what stops it, with or without `--force`
        for options in ([], ["--force"]):
            said = refused(model_command, "download", MODEL, *options)
            # The path as Python writes it in the error: between other quotes when it has an apostrophe, as the temporary directory may
            assert said.startswith(f"{MODEL} was not saved: ") and said.endswith(f"Permission denied: {str(place)!r}.")
    finally:
        place.chmod(0o755)


def test_directory_that_cannot_be_listed_is_neither_filled_nor_emptied_whoever_runs_the_tests(repository, monkeypatch):
    """A directory that the system refuses to list, whoever runs the tests: the place of a copy is not said to be filled, and nothing is removed next to it."""
    place = repository / "models" / "pretrained" / "Some-Org" / "Some-Model"
    place.mkdir(parents=True)
    (place / "NOTES.txt").write_text("mine")
    # What a download that was killed left next to the place two hours ago: it is removed whenever its directory is listed
    left, old = place.parent / ".saving-Some-Model.aaaa", time.time() - 2 * 3600
    left.mkdir()
    os.utime(left, (old, old))
    assert store.is_filled(place)
    listed = os.listdir

    def refuse(path="."):
        # What the system answers for the directory of somebody else. Its rights are not removed: root lists a directory whatever they are
        if str(path) in (str(place), str(place.parent)):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return listed(path)

    monkeypatch.setattr(os, "listdir", refuse)
    assert not store.is_filled(place) and store.remove_leftovers(str(place)) is None and left.is_dir()


def test_copy_that_is_not_whole_is_said(repository, caplog):
    """A copy is read whenever it is there: one that lost a file stops what reads it, and one of an earlier version is said."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    model = store.resolve("drbert-fs")
    assert store.damaged(model) is None and store.earlier(model) is None
    with caplog.at_level(logging.WARNING):
        assert store.local_model("drbert-fs", offline=True) == str(copy)
    assert caplog.messages == []

    (copy / "model.safetensors").unlink()
    # Without `--force`, which saves the last commit: a damaged copy is saved again as the commit that it was
    expected = (f"The copy of Dr-BERT/DrBERT-7GB in {copy} is damaged: model.safetensors is missing.\n"
                f"`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB` saves it again, {HUB}.")
    assert store.damaged(model) == expected and store.earlier(model) is None
    for offline in (True, False):
        with pytest.raises(SystemExit) as stopped:
            store.local_model("drbert-fs", offline)
        assert stopped.value.code == expected

    earlier = copy_of(repository, "almanach/camembert-base", earlier=True)
    model = store.resolve("camembert")
    said = (f"The copy of almanach/camembert-base in {earlier} was saved by an earlier version of the toolkit: it may not be the files that the "
            f"HuggingFace Hub has for this model (see docs/model.md). `python -m drbenchmark.model.cli download almanach/camembert-base --force` saves it again, {HUB}.")
    assert store.earlier(model) == said and store.damaged(model) is None
    with caplog.at_level(logging.WARNING):
        # A tool reads each of its models several times: it is told once
        for _ in range(3):
            assert store.local_model("camembert", offline=False) == str(earlier)
    assert caplog.messages == [said]

    # Neither a model that is read from the Hub, nor a directory of one's own, nor a model that was copied by hand
    by_hand = copy_of(repository, "Other/model", revision=...)
    (repository / "mine").mkdir()
    for other in (store.resolve("another/model"), store.resolve(str(repository / "mine")), store.resolve("Other/model")):
        assert store.damaged(other) is None and store.earlier(other) is None
    assert store.resolve("Other/model").location == str(by_hand)


def test_copy_that_is_elsewhere_is_not_said_to_be_saved_again_by_the_command(repository, tmp_path):
    """`download` only writes the copy of a model in its place: of a copy that is in another directory and is given by its path, the message says so."""
    elsewhere = tmp_path / "shared" / "Some-Model"
    shutil.copytree(copy_of(repository, MODEL), elsewhere)
    shutil.rmtree(repository / "models" / "pretrained" / "Some-Org")
    model = store.resolve(str(elsewhere))
    assert model == store.Model(MODEL, str(elsewhere), MODEL) and store.is_elsewhere(model) and store.damaged(model) is None

    def how(options=""):
        return (f"`download` saves the copy of {MODEL} in {repository}/models/pretrained/Some-Org/Some-Model, not in this directory: carry the copy again from where it was saved, "
                f"or save one with `python -m drbenchmark.model.cli download {MODEL}{options}`, {HUB}, and give the model by its name.")

    (elsewhere / "model.safetensors").write_bytes(b"0" * 10)
    # As the commit that the copy was: the runs of the model read the same files before and after
    assert store.damaged(model) == f"The copy of {MODEL} in {elsewhere} is damaged: model.safetensors has 10 bytes instead of 1500.\n{how(f' --revision {COMMIT}')}"
    # A manifest that somebody wrote, where the revision is not a text: no commit is given
    manifest = read_json(elsewhere / "model.json")
    for revision in (1234567, ["a", "list"], "", None):
        (elsewhere / "model.json").write_text(json.dumps({**manifest, "revision": revision}))
        assert store.damaged(model) == f"The copy of {MODEL} in {elsewhere} is damaged: model.safetensors has 10 bytes instead of 1500.\n{how()}"
    # A copy of an earlier version is replaced by the files that the Hub has now, whatever the commit that it was
    for revision in (None, COMMIT):
        (elsewhere / "model.json").write_text(json.dumps({"name": MODEL, "revision": revision, "saved": None}))
        assert store.earlier(model).endswith(f"(see docs/model.md). {how()}")

    # The copy that is where the copies are, however its path is written: the command saves it again
    here = copy_of(repository, MODEL)
    os.symlink(repository / "models", tmp_path / "link")
    for path in (here, tmp_path / "link" / "pretrained" / "Some-Org" / "Some-Model"):
        assert not store.is_elsewhere(store.resolve(str(path)))
    # A model that has no copy is not a copy that is elsewhere
    assert not store.is_elsewhere(store.resolve("another/model"))
    # A copy that is kept next to the one of the model, under another name: it is in the directory of the copies, and not where the command saves the model
    aside = here.parent / "Some-Model-kept"
    shutil.copytree(elsewhere, aside)
    kept = store.resolve(str(aside))
    assert kept == store.Model(MODEL, str(aside), MODEL) and store.is_elsewhere(kept) and store.earlier(kept).endswith(f"(see docs/model.md). {how()}")


def test_command_that_is_given_for_a_damaged_copy_that_is_elsewhere_does_not_leave_another_commit(repository, tmp_path):
    """A model that is saved is not downloaded again without `--force`, whatever `--revision` asks for: the message does not give a command that would save nothing.

    When the model has a copy in its place that is not the commit of the damaged copy, the message says so, and gives the command that replaces it.
    """
    other = "f" * 40
    here = copy_of(repository, MODEL)
    elsewhere = tmp_path / "shared" / "Some-Model"
    shutil.copytree(here, elsewhere)
    (elsewhere / "model.safetensors").write_bytes(b"0" * 10)
    model = store.resolve(str(elsewhere))
    assert model == store.Model(MODEL, str(elsewhere), MODEL) and store.is_elsewhere(model)
    where = (f"The copy of {MODEL} in {elsewhere} is damaged: model.safetensors has 10 bytes instead of 1500.\n"
             f"`download` saves the copy of {MODEL} in {here}, not in this directory: carry the copy again from where it was saved, or ")
    saves = f"save one with `python -m drbenchmark.model.cli download {MODEL} --revision {COMMIT}`, {HUB}, and give the model by its name."
    replaces = f"`python -m drbenchmark.model.cli download {MODEL} --revision {COMMIT} --force` replaces it by the commit of this copy, {HUB}."

    # The copy that the model has in its place is this commit: the command says that the model is saved, and its name gives this commit
    assert store.damaged(model) == where + saves
    # It is another commit: the command would leave it without `--force`, and the name would give it
    write_manifest_of_a_copy(here, MODEL, other)
    assert store.damaged(model) == where + f"give the model by its name. Its copy there is another commit, {other}: {replaces}"
    # A copy whose manifest names no commit, a model that was put there by hand, then a copy of an earlier version, whatever commit its manifest has:
    # they are not replaced without `--force` either, and nothing says that they are the files of this commit
    unknown = where + f"give the model by its name. Nothing says that its copy there has the same files: {replaces}"
    write_manifest_of_a_copy(here, MODEL, None)
    assert store.state_of(str(here))[0] == store.WHOLE and store.damaged(model) == unknown
    (here / "model.json").unlink()
    assert store.state_of(str(here))[0] == store.BY_HAND and store.damaged(model) == unknown
    (here / "model.json").write_text(json.dumps({"name": MODEL, "revision": COMMIT, "saved": "2026-01-31"}))
    assert store.state_of(str(here))[0] == store.EARLIER and store.damaged(model) == unknown
    # A copy that lost a file too is saved again by the command, as the commit that is asked for: as when nothing is there
    write_manifest_of_a_copy(here, MODEL, other)
    (here / "config.json").unlink()
    assert store.state_of(str(here))[0] == store.DAMAGED and store.damaged(model) == where + saves
    shutil.rmtree(here)
    assert store.damaged(model) == where + saves
    # A command that names no commit, as the one of a damaged copy whose manifest has none, does not say that it saves one: it is as it was
    copy_of(repository, MODEL, revision=other)
    (elsewhere / "model.json").write_text(json.dumps({**read_json(elsewhere / "model.json"), "revision": 1234567}))
    assert store.damaged(model) == where + f"save one with `python -m drbenchmark.model.cli download {MODEL}`, {HUB}, and give the model by its name."


def test_copy_whose_manifest_cannot_be_read_is_not_read_as_a_directory(repository, tmp_path):
    """Given by its path, it would be a model named by this path, with runs of its own. Its place among the copies says which model it is; elsewhere, nothing does."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    elsewhere = tmp_path / "shared" / "DrBERT-7GB"
    shutil.copytree(copy, elsewhere)
    for directory in (copy, elsewhere):
        (directory / "model.json").write_text('{"format": 1, "name": "Dr-BERT/DrB')
    assert store.resolve(str(copy)) == store.resolve("drbert-fs") == store.Model("Dr-BERT/DrBERT-7GB", str(copy), "Dr-BERT/DrBERT-7GB")
    assert store.damaged(store.resolve(str(copy))) == (
        f"The copy of Dr-BERT/DrBERT-7GB in {copy} is damaged: its manifest, model.json, cannot be read.\n"
        f"`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB` saves it again, {HUB}.")
    # However its path is written: through a link, it is the same directory among the copies
    os.symlink(repository / "models", tmp_path / "link")
    through = str(tmp_path / "link" / "pretrained" / "Dr-BERT" / "DrBERT-7GB")
    assert store.resolve(through) == store.Model("Dr-BERT/DrBERT-7GB", through, "Dr-BERT/DrBERT-7GB")

    model = store.resolve(str(elsewhere))
    assert model == store.Model(str(elsewhere), str(elsewhere), None)
    expected = unreadable(elsewhere)
    assert store.damaged(model) == expected
    for offline in (True, False):
        with pytest.raises(SystemExit) as stopped:
            store.local_model(str(elsewhere), offline)
        assert stopped.value.code == expected
    # A directory of one's own whose model.json is a file of its model, not a manifest: it is read as it is
    (elsewhere / "model.json").write_text('{"format": "layers-model"}')
    assert store.damaged(store.resolve(str(elsewhere))) is None and store.local_model(str(elsewhere), True) == str(elsewhere)
    # Such a file that is not what a manifest is, a list or nothing, is not told from a manifest that was cut: the sentence says what to do of it too
    for content in ('["layers", "of", "my", "model"]', ""):
        (elsewhere / "model.json").write_text(content)
        assert store.damaged(store.resolve(str(elsewhere))) == expected and "If it is a model of your own, give this file another name." in expected


def unreadable(directory):
    """What is said of a directory that is not where the copies are, and whose model.json cannot be read: by a run, a tool and the command of the models."""
    return (f"{directory} has a file model.json that cannot be read: it is taken for the manifest of the copy of a model, and nothing says which model it is.\n"
            f"If this directory is the copy of a model, carry it again from where it was saved, or save one with `python -m drbenchmark.model.cli download <model>`, {HUB}, "
            "and give the model by its name. If it is a model of your own, give this file another name.")


def test_command_says_of_a_directory_whose_manifest_cannot_be_read_what_a_run_says(model_command, repository, saved, caplog, tmp_path):
    """`info`, `verify` and `download` do not call it a directory that is read where it is: a run stops on it."""
    elsewhere = tmp_path / "shared" / "DrBERT-7GB"
    shutil.copytree(copy_of(repository, "Dr-BERT/DrBERT-7GB"), elsewhere)
    shutil.rmtree(repository / "models" / "pretrained")
    (elsewhere / "model.json").write_text('{"format": 1, "name": "Dr-BERT/DrB')
    expected = unreadable(elsewhere)
    assert store.damaged(store.resolve(str(elsewhere))) == expected

    assert model_command("info", elsewhere) == [str(elsewhere), f"a directory: {elsewhere}, {size_of(elsewhere)}", *expected.splitlines()]
    assert refused(model_command, "verify", elsewhere) == expected
    with caplog.at_level(logging.INFO):
        model_command("download", elsewhere)
    assert saved == [] and caplog.messages == [f">> {expected}"] and caplog.records[0].levelname == "WARNING"

    # A copy that lost a file, somewhere else: it is not read where it is either, and `download` says how to save its commit
    write_manifest_of_a_copy(elsewhere, "Dr-BERT/DrBERT-7GB", COMMIT)
    (elsewhere / "model.safetensors").unlink()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        model_command("download", elsewhere)
    assert saved == [] and caplog.messages == [f">> {store.damaged(store.resolve(str(elsewhere)))}"]
    assert f"download Dr-BERT/DrBERT-7GB --revision {COMMIT}`" in caplog.messages[0]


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
    earlier = copy_of(repository, "Old/model", revision=None, earlier=True)
    assert store.revision_of(store.Model("Old/model", str(earlier), "Old/model"), loaded) is None


# ---------------------------------------------------------------------------------------------
# A model is saved: the two calls of the HuggingFace Hub are replaced
# ---------------------------------------------------------------------------------------------

def git_name(content):
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


class Hub:
    """Stands for the HuggingFace Hub: what `model_info` says of a model, and the files that `hf_hub_download` puts in its cache.

    `files` are the ones of the repository, {path: content}, and `received` the ones that a
    download gives instead, as a transfer that went wrong: once for each, unless `always`.
    """

    def __init__(self, cache, files, commit=COMMIT):
        self.cache, self.files, self.commit = cache, files, commit
        self.asked, self.downloads, self.received, self.always, self.error = [], [], {}, False, None
        # The versions of the library before 0.23 do not download again a file that they have for a commit, even when it is asked for
        self.keeps_what_it_has = False

    def model_info(self, name, revision=None, files_metadata=False, timeout=None):
        self.asked.append((name, revision, files_metadata, timeout))
        if self.error is not None:
            raise self.error
        siblings = []
        for file, content in sorted(self.files.items()):
            # The weights are files of Git LFS, whose SHA-256 the Hub gives: the other ones have the name that Git gives them
            lfs = {"sha256": hashlib.sha256(content).hexdigest(), "size": len(content), "pointer_size": 134} if len(content) >= 1000 else None
            # Git has the pointer of a file of Git LFS, not its content: the Hub gives the identifier of the pointer
            pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(content).hexdigest()}\nsize {len(content)}\n".encode()
            siblings.append(types.SimpleNamespace(rfilename=file, size=len(content), blob_id=git_name(pointer if lfs else content), lfs=lfs))
        return types.SimpleNamespace(id=name, sha=self.commit, siblings=siblings)

    def hf_hub_download(self, name, file, revision=None, force_download=False):
        self.downloads.append((file, revision, force_download))
        blob = self.cache / "blobs" / file.replace("/", "__")
        if (force_download and not self.keeps_what_it_has) or not blob.exists():
            content = self.received[file] if file in self.received else self.files[file]
            if not self.always:
                self.received.pop(file, None)
            blob.parent.mkdir(parents=True, exist_ok=True)
            if blob.exists():
                blob.unlink()
            blob.write_bytes(content)
            # The cache keeps its files for the user alone, and gives links to them
            blob.chmod(0o400)
        link = self.cache / "snapshots" / revision / file
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(blob)
        return str(link)


FILES = {
    "config.json": b'{"model_type": "bert"}', "model.safetensors": b"weights" * 300, "vocab.txt": b"[PAD]\n[UNK]\n", "tokenizer_config.json": b"{}",
    "README.md": b"# A model\n", "sub/special.json": b"{}", "tf_model.h5": b"tensorflow" * 300, "pytorch_model.bin": b"pickle" * 300, "optimizer.pt": b"state" * 300,
}
COPIED = ["README.md", "config.json", "model.safetensors", "sub/special.json", "tokenizer_config.json", "vocab.txt"]


@pytest.fixture
def hub(repository, tmp_path, monkeypatch):
    """The HuggingFace Hub, with a model: `save_locally` asks it what the model is made of, and downloads its files."""
    import huggingface_hub

    hub = Hub(tmp_path / "cache", dict(FILES))
    # What a test changes of the Hub is what the next call finds
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: types.SimpleNamespace(model_info=hub.model_info))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *arguments, **options: hub.hf_hub_download(*arguments, **options))
    return hub


def entries(directory):
    return sorted(path.name for path in directory.iterdir())


def test_model_is_saved_as_the_hub_has_it(repository, hub, tmp_path, caplog):
    """The files of one commit, byte for byte: the weights with every head, and the files of the tokenizer as they are."""
    os.chdir(tmp_path)
    copy = repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    before = datetime.date.today().isoformat()
    with caplog.at_level(logging.INFO):
        assert store.save_locally("Dr-BERT/DrBERT-7GB") == str(copy)
    after = datetime.date.today().isoformat()

    # What the Hub says of the last commit of the main branch, with the sizes and the digests of its files
    assert hub.asked == [("Dr-BERT/DrBERT-7GB", None, True, store.HUB_TIMEOUT)]
    saved = files_of(copy, but=("model.json",))
    assert saved == {file: FILES[file] for file in COPIED}
    # Neither the links of the cache nor its rights: the copy is read by others, and carried to another machine
    mask = os.umask(0)
    os.umask(mask)
    for file in COPIED:
        assert not (copy / file).is_symlink() and (copy / file).stat().st_mode & 0o777 == 0o666 & ~mask
    manifest = read_json(copy / "model.json")
    # The day of the copy: midnight may pass while the tests run
    assert manifest.pop("saved") in (before, after)
    assert manifest == {
        "format": 1, "name": "Dr-BERT/DrBERT-7GB", "revision": COMMIT,
        "files": {file: {"size": len(FILES[file]), "sha256": hashlib.sha256(FILES[file]).hexdigest()} for file in COPIED},
        "not_copied": ["optimizer.pt", "pytorch_model.bin", "tf_model.h5"],
    }
    assert store.state_of(copy) == (store.WHOLE, None) and store.verify(copy) == []
    # Each file is asked at the commit, never at a branch that may move: first all of them, then one by one to copy them
    assert hub.downloads == [(file, COMMIT, False) for file in COPIED] * 2
    assert caplog.messages == [
        ">> Downloading Dr-BERT/DrBERT-7GB",
        f">> Dr-BERT/DrBERT-7GB at the commit {COMMIT}: 6 files, 2.1 kB. Not copied, no load of PyTorch reads them: optimizer.pt, pytorch_model.bin, tf_model.h5",
        f">> Dr-BERT/DrBERT-7GB is saved in {copy}: the commit {COMMIT}, 6 files",
    ]
    # Nothing else is written: neither where the command is run, nor next to the copy
    assert entries(tmp_path) == ["cache", "repository"] and entries(copy.parent) == ["DrBERT-7GB"]


def test_revision_of_a_model_is_saved(repository, hub, caplog):
    """A branch, a tag or a commit is asked for: the copy says which commit it is, and its files are the ones of this commit."""
    with caplog.at_level(logging.INFO):
        store.save_locally(MODEL, "v1.0")
    assert hub.asked == [(MODEL, "v1.0", True, store.HUB_TIMEOUT)] and caplog.messages[0] == f">> Downloading {MODEL} (revision v1.0)"
    assert {revision for _, revision, _ in hub.downloads} == {COMMIT}
    assert read_json(repository / "models" / "pretrained" / "Some-Org" / "Some-Model" / "model.json")["revision"] == COMMIT


def test_copy_is_named_as_the_model_is_asked(repository, hub):
    """The Hub answers a model that was renamed under its new name: the copy keeps the name of `models.yaml`, where it is looked for."""
    hub.model_info = lambda name, **options: types.SimpleNamespace(id="New-Org/New-Name", sha=COMMIT, siblings=Hub.model_info(hub, name, **options).siblings)
    copy = store.save_locally(MODEL)
    assert copy == str(repository / "models" / "pretrained" / "Some-Org" / "Some-Model") and read_json(os.path.join(copy, "model.json"))["name"] == MODEL
    assert store.resolve(MODEL) == store.Model(MODEL, copy, MODEL)


def test_name_that_the_hub_writes_in_another_case_is_said(repository, hub, caplog):
    """Of a model that the file does not have: its copy keeps the name that is asked for, and the download says how the Hub writes it."""
    described = Hub.model_info

    def as_the_hub_names_it(written):
        hub.model_info = lambda name, **options: types.SimpleNamespace(id=written, sha=COMMIT, siblings=described(hub, name, **options).siblings)

    as_the_hub_names_it("Some-Org/Some-Model")
    with caplog.at_level(logging.WARNING):
        copy = store.save_locally("some-org/some-model")
    assert caplog.messages == [">> some-org/some-model is written Some-Org/Some-Model on the HuggingFace Hub: its copy, and its runs, have the name "
                               "that is asked for, some-org/some-model"]
    assert read_json(os.path.join(copy, "model.json"))["name"] == "some-org/some-model"
    # Neither of the name as the Hub writes it, nor of a repository that was renamed: its former name is the one of its runs
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        store.save_locally("Some-Org/Some-Model")
        as_the_hub_names_it("New-Org/New-Name")
        store.save_locally("Some-Org/Some-Model")
    assert caplog.messages == []


def test_copy_that_was_there_is_replaced_by_the_new_one(repository, hub):
    """Whole: none of its files is left, and nothing next to it."""
    copy = copy_of(repository, MODEL, revision="an earlier commit")
    (copy / "stale.bin").write_bytes(b"of the earlier copy")
    store.save_locally(MODEL)
    assert sorted(files_of(copy)) == sorted(COPIED + ["model.json"]) and read_json(copy / "model.json")["revision"] == COMMIT
    assert entries(copy.parent) == ["Some-Model"]


@pytest.mark.parametrize("keeps_what_it_has", [False, True], ids=["library that downloads again", "library that keeps what it has"])
@pytest.mark.parametrize("file", ["model.safetensors", "vocab.txt"])
def test_file_that_is_not_the_one_of_the_hub_is_downloaded_again(file, keeps_what_it_has, repository, hub, caplog):
    """A file of the cache that was cut, or whose bytes are not the ones of the Hub: by its size, or by its digest.

    It is removed from the cache: an earlier version of the library would give it again.
    """
    hub.keeps_what_it_has = keeps_what_it_has
    for received, problem in ((FILES[file][:-3], f"it has {len(FILES[file]) - 3} bytes instead of {len(FILES[file])}"),
                              (b"?" * len(FILES[file]), None)):
        hub.received, hub.downloads = {file: received}, []
        shutil.rmtree(hub.cache, ignore_errors=True)
        with caplog.at_level(logging.WARNING):
            copy = repository / "models" / "pretrained" / "Some-Org" / "Some-Model"
            assert store.save_locally(MODEL) == str(copy)
        assert (file, COMMIT, True) in hub.downloads and [name for name, _, again in hub.downloads if again] == [file]
        assert (copy / file).read_bytes() == FILES[file] and store.verify(copy) == []
        assert caplog.messages[-1].startswith(f">> {file} is not the file of {MODEL} at the commit {COMMIT}: ") and caplog.messages[-1].endswith(". It is downloaded again")
        if problem:
            assert problem in caplog.messages[-1]
    # The digest that the Hub gives for the weights is the SHA-256 of their content, and the name that Git gives to the other files
    assert ("SHA-256" in caplog.messages[-1]) == (file == "model.safetensors") and ("Git names its content" in caplog.messages[-1]) == (file == "vocab.txt")


def test_file_that_stays_wrong_stops_the_download(repository, hub):
    """Downloaded twice: nothing is saved, and the copy that was there is left as it was."""
    before = copy_of(repository, MODEL, revision="an earlier commit")
    content = files_of(before)
    hub.received, hub.always = {"model.safetensors": b"?" * len(FILES["model.safetensors"])}, True
    with pytest.raises(store.CopyError) as error:
        store.save_locally(MODEL)
    assert str(error.value).startswith(f"model.safetensors of {MODEL} was downloaded twice, and is not the file that the HuggingFace Hub describes at the commit {COMMIT}: its SHA-256 is ")
    assert str(error.value).endswith(". Nothing was saved.")
    assert files_of(before) == content and entries(before.parent) == ["Some-Model"]


def test_nothing_is_downloaded_of_a_repository_that_is_not_a_model(repository, hub):
    hub.files = {"config.json": b"{}", "tf_model.h5": b"tensorflow"}
    with pytest.raises(store.CopyError) as error:
        store.save_locally(MODEL)
    assert "has no weights that PyTorch loads" in str(error.value) and hub.downloads == []
    assert not (repository / "models" / "pretrained").exists()


def test_model_is_not_saved_in_the_place_of_other_copies(repository, hub):
    """A model that has the name of the directory of an organisation: the copies of its models are not replaced."""
    kept = copy_of(repository, "almanach/camembert-base")
    with pytest.raises(store.CopyError) as error:
        store.save_locally("almanach")
    assert str(error.value) == f"{kept.parent} has the copies of other models: almanach cannot be saved in their place."
    assert hub.downloads == [] and store.state_of(kept) == (store.WHOLE, None)


def hub_errors():
    from huggingface_hub.utils import (
        FileMetadataError, GatedRepoError, HFValidationError, HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled, RepositoryNotFoundError, RevisionNotFoundError)

    import requests

    # An answer as the library gets them: it reads more of it than its status
    refused = requests.Response()
    refused.status_code, refused._content = 401, b""
    not_found = LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local cache.")
    not_found.__cause__ = ConnectionError("Connection   refused\nby the peer")
    # The same error of the library, whose cause is one of its own: what a proxy that removes the headers of the Hub gives
    not_the_hub = LocalEntryNotFoundError("An error happened while trying to locate the file on the Hub and we cannot find the requested files in the local cache.")
    not_the_hub.__cause__ = FileMetadataError("Distant resource does not seem to be on huggingface.co.")
    # A file that the library could not download again: it only says so, and its cause is what the Hub answered
    forced = ValueError("Force download failed due to the above error.")
    forced.__cause__ = HfHubHTTPError("429 Client Error: Too Many Requests")
    # An answer of the Hub has its reason: its cause, the error of the request, only has its status
    disabled = HfHubHTTPError("403 Forbidden: Access to this resource is disabled.")
    disabled.__cause__ = requests.HTTPError("403 Client Error: Forbidden for url: https://huggingface.co/api/models/x")
    address = f"https://huggingface.co/{MODEL}"
    return [
        (HFValidationError("Repo id must be in the form 'repo_name' or 'namespace/repo_name'"),
         f"{MODEL} is neither a directory of this machine, nor the name of a model of the HuggingFace Hub, `<organisation>/<model>`."),
        (OfflineModeIsEnabled("Cannot reach the Hub: offline mode is enabled."),
         f"{MODEL} was not downloaded: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE forbids the network in this shell. Unset it, {HUB}."),
        (GatedRepoError("403 Client Error"), f"{MODEL} is a model whose access is asked for: ask for it on {address}, then log in with `huggingface-cli login`."),
        (RepositoryNotFoundError("404 Client Error"),
         f"{MODEL} is not a model of the HuggingFace Hub, or it is a private one: check its name on {address}, or log in with `huggingface-cli login`."),
        (RevisionNotFoundError("404 Client Error"), f"{MODEL} has no revision v9: a revision is a branch, a tag or a whole commit of {address}."),
        (HfHubHTTPError("401 Client Error: Invalid credentials in Authorization header", response=refused),
         f"{MODEL} was not downloaded: the HuggingFace Hub refuses the token of this machine. Log in again with `huggingface-cli login`, or unset HF_TOKEN."),
        (HfHubHTTPError("503 Server Error: Service Unavailable"),
         f"{MODEL} was not downloaded from the HuggingFace Hub: 503 Server Error: Service Unavailable. A model is downloaded {HUB}."),
        # The library only says that it did not find the files: what stopped it is its cause
        (not_found, f"{MODEL} was not downloaded from the HuggingFace Hub: Connection refused by the peer. A model is downloaded {HUB}."),
        (ConnectionError("Connection refused"), f"{MODEL} was not downloaded from the HuggingFace Hub: Connection refused. A model is downloaded {HUB}."),
        (OSError(28, "No space left on device"), f"{MODEL} was not saved: [Errno 28] No space left on device."),
        (ValueError("Fast download using 'hf_transfer' is enabled but 'hf_transfer' package is not available"),
         f"{MODEL} was not saved: Fast download using 'hf_transfer' is enabled but 'hf_transfer' package is not available."),
        # What the compiled code of the library raises
        (RuntimeError("Data processing error: the transfer was interrupted"), f"{MODEL} was not saved: Data processing error: the transfer was interrupted."),
        (TimeoutError("The read operation timed out"), f"{MODEL} was not downloaded from the HuggingFace Hub: The read operation timed out. A model is downloaded {HUB}."),
        # An error that says nothing is told by its class
        (ConnectionError(), f"{MODEL} was not downloaded from the HuggingFace Hub: ConnectionError. A model is downloaded {HUB}."),
        (forced, f"{MODEL} was not downloaded from the HuggingFace Hub: 429 Client Error: Too Many Requests. A model is downloaded {HUB}."),
        (disabled, f"{MODEL} was not downloaded from the HuggingFace Hub: 403 Forbidden: Access to this resource is disabled. A model is downloaded {HUB}."),
        (not_the_hub, f"{MODEL} was not downloaded from the HuggingFace Hub: Distant resource does not seem to be on huggingface.co. A model is downloaded {HUB}."),
    ]


@pytest.mark.parametrize("number", range(17))
def test_what_stops_a_download_is_said(number, repository, hub):
    """In a sentence, with what to do: the Hub does not know the model, the network is not there, the disk is full."""
    error, expected = hub_errors()[number]
    before = copy_of(repository, MODEL, revision="an earlier commit")
    content = files_of(before)
    # When the Hub is asked what the model is made of, then when a file is downloaded
    hub.error = error
    for _ in range(2):
        with pytest.raises(store.CopyError) as stopped:
            store.save_locally(MODEL, "v9")
        assert str(stopped.value) == expected and stopped.value.__cause__ is error
        assert files_of(before) == content and entries(before.parent) == ["Some-Model"]
        hub.error, hub.hf_hub_download = None, lambda *arguments, **options: (_ for _ in ()).throw(error)


def test_errors_of_the_library_are_all_told():
    assert len(hub_errors()) == 17


def test_error_that_is_not_one_of_a_download_is_not_hidden(repository, hub):
    """A mistake of the code is not a model that cannot be saved: it keeps the lines that lead to it."""
    hub.model_info = lambda *arguments, **options: (_ for _ in ()).throw(KeyError("siblings"))
    with pytest.raises(KeyError):
        store.save_locally(MODEL)


def test_new_copy_takes_the_place_of_the_one_that_was_there(tmp_path):
    """At once, and whole: the copy that it replaces stays when the new one cannot be put there."""
    copy, new = tmp_path / "Org" / "Model", tmp_path / "Org" / ".saving-Model.0123"
    for directory, content in ((copy, "old"), (new, "new")):
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(content)
    (copy / "stale.txt").write_text("old")
    store.install(str(new), str(copy))
    assert files_of(copy) == {"config.json": b"new"} and entries(tmp_path / "Org") == ["Model"]

    # No copy yet
    new.mkdir()
    store.install(str(new), str(tmp_path / "Org" / "Other"))
    assert entries(tmp_path / "Org") == ["Model", "Other"]

    # The new copy is not there any more when it should take its place
    with pytest.raises(OSError):
        store.install(str(new), str(copy))
    assert files_of(copy) == {"config.json": b"new"} and entries(tmp_path / "Org") == ["Model", "Other"]

    # A file where the copy would be is replaced as a directory is: nothing of it is left next to the new copy
    (tmp_path / "Org" / "File").write_text("not a directory")
    new.mkdir()
    store.install(str(new), str(tmp_path / "Org" / "File"))
    assert entries(tmp_path / "Org") == ["File", "Model", "Other"] and (tmp_path / "Org" / "File").is_dir()


def test_what_interrupted_downloads_left_is_removed(repository, hub):
    """By the next download of the same model, once it is old enough not to be the directory of a download that is running."""
    organisation = repository / "models" / "pretrained" / "Some-Org"
    old = time.time() - 2 * 3600
    for name, age in ((".saving-Some-Model.aaaa", old), (".replaced-Some-Model.bbbb", old), (".saving-Some-Model.cccc", None),
                      (".saving-Some-Model-v2.dddd", old), (".saving-Other.eeee", old)):
        (organisation / name).mkdir(parents=True)
        (organisation / name / "model.safetensors").write_bytes(b"0" * 100)
        if age is not None:
            os.utime(organisation / name, (age, age))
    store.save_locally(MODEL)
    # What is recent may be another download of this model, and the rest is of other models
    assert entries(organisation) == [".saving-Other.eeee", ".saving-Some-Model-v2.dddd", ".saving-Some-Model.cccc", "Some-Model"]
    # None of them is a copy
    assert [name for name, _, _ in store.saved_copies()] == [MODEL]


def test_leftover_that_is_a_link_does_not_stop_a_download(repository, hub, tmp_path, monkeypatch):
    """What stayed next to a copy is a link that leads nowhere, or an entry that another download removes meanwhile: the model is saved."""
    organisation = repository / "models" / "pretrained" / "Some-Org"
    organisation.mkdir(parents=True)
    old = time.time() - 2 * 3600
    for name in (".replaced-Some-Model.aaaa", ".saving-Some-Model.bbbb"):
        (organisation / name).symlink_to(tmp_path / "not there")
        os.utime(organisation / name, (old, old), follow_symlinks=False)
    (organisation / ".saving-Some-Model.cccc").write_text("a file, not a directory")
    os.utime(organisation / ".saving-Some-Model.cccc", (old, old))
    # What another download of the model left, and removes once this one has listed it
    gone, listdir = organisation / ".saving-Some-Model.dddd", os.listdir
    gone.mkdir()

    def list_then_lose(path="."):
        names = listdir(path)
        if str(path) == str(organisation) and gone.is_dir():
            gone.rmdir()
        return names

    monkeypatch.setattr(os, "listdir", list_then_lose)
    store.save_locally(MODEL)
    assert entries(organisation) == ["Some-Model"]


def test_link_that_is_removed_is_not_followed(tmp_path):
    """What is left of a copy that was a link: the link is removed, the directory that it leads to stays."""
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / "config.json").write_text("{}")
    (tmp_path / "link").symlink_to(kept)
    store.remove_entry(str(tmp_path / "link"))
    assert entries(tmp_path) == ["kept"] and (kept / "config.json").is_file()
    store.remove_entry(str(kept))
    store.remove_entry(str(kept))
    assert entries(tmp_path) == []


def test_copy_that_is_a_link_is_saved_where_the_link_leads(repository, hub, tmp_path):
    """A copy that is kept on another disk, with a link in its place: the new copy is on that disk, and the link stays."""
    copy = repository / "models" / "pretrained" / "Some-Org" / "Some-Model"
    elsewhere = tmp_path / "other disk" / "Some-Model"
    copy.parent.mkdir(parents=True)
    elsewhere.mkdir(parents=True)
    (elsewhere / "config.json").write_text("{}")
    (elsewhere / "stale.bin").write_bytes(b"of the copy that is replaced")
    copy.symlink_to(elsewhere)
    assert store.place_of(str(copy)) == os.path.realpath(elsewhere) and store.place_of(str(elsewhere)) == str(elsewhere)
    for _ in range(2):
        assert store.save_locally(MODEL) == str(copy)
        assert copy.is_symlink() and sorted(files_of(elsewhere)) == sorted(COPIED + ["model.json"])
        # Nothing is left next to the link, nor next to the directory that it leads to
        assert entries(copy.parent) == ["Some-Model"] and entries(elsewhere.parent) == ["Some-Model"]
        assert store.state_of(copy) == (store.WHOLE, None) and store.verify(copy) == []
        # The directory that the link leads to is not there any more: it is made again
        shutil.rmtree(elsewhere)

    # The directory that had it is not there either, as when the other disk is not: nothing is asked from the Hub, and nothing is made
    shutil.rmtree(elsewhere.parent)
    hub.asked.clear()
    with pytest.raises(store.CopyError) as stopped:
        store.save_locally(MODEL)
    assert str(stopped.value) == (f"{copy} is a link to {os.path.realpath(elsewhere)}, and {os.path.realpath(elsewhere.parent)} is not there: is the disk of this link there? "
                                  "Make this directory, or remove the link, then save the model again.")
    assert hub.asked == [] and not elsewhere.parent.exists() and copy.is_symlink()


def test_copy_that_is_a_link_is_written_on_the_disk_that_the_link_leads_to(repository, hub, tmp_path, monkeypatch):
    """Under another name than the link: nothing goes from one disk to the other, and what a killed download leaves there is removed."""
    copy = repository / "models" / "pretrained" / "Some-Org" / "Some-Model"
    elsewhere = tmp_path / "other disk" / "copies" / "some-model-of-the-team"
    copy.parent.mkdir(parents=True)
    elsewhere.parent.mkdir(parents=True)
    copy.symlink_to(elsewhere)
    rename, fetch, written = os.rename, store.fetch, set()

    def rename_on_one_disk(source, target):
        # What the system answers between two disks: here, between the directory of the link and the one that it leads to
        if os.path.realpath(os.path.dirname(source)) != os.path.realpath(os.path.dirname(target)):
            raise OSError(errno.EXDEV, "Cross-device link")
        rename(source, target)

    def fetch_and_look(*arguments, **options):
        # What is next to the link, and next to its directory, while the files are copied
        written.update(entries(copy.parent) + entries(elsewhere.parent))
        return fetch(*arguments, **options)

    monkeypatch.setattr(os, "rename", rename_on_one_disk)
    monkeypatch.setattr(store, "fetch", fetch_and_look)
    assert store.save_locally(MODEL) == str(copy)
    assert copy.is_symlink() and sorted(files_of(elsewhere)) == sorted(COPIED + ["model.json"])
    assert entries(copy.parent) == ["Some-Model"] and entries(elsewhere.parent) == ["some-model-of-the-team"]

    # A download that is killed leaves the directory that it was writing: the next one removes it, once it is old enough
    (temporary,) = written - {"Some-Model"}
    (elsewhere.parent / temporary).mkdir()
    old = time.time() - 2 * 3600
    os.utime(elsewhere.parent / temporary, (old, old))
    store.save_locally(MODEL)
    assert entries(copy.parent) == ["Some-Model"] and entries(elsewhere.parent) == ["some-model-of-the-team"]


def test_files_that_the_hub_does_not_describe_are_said(repository, hub, caplog):
    """A service that gives the names of the files only: nothing can be compared, and the download says so."""
    described = Hub.model_info
    hub.model_info = lambda name, **options: types.SimpleNamespace(id=name, sha=COMMIT, siblings=[
        types.SimpleNamespace(rfilename=sibling.rfilename, size=None, blob_id=None, lfs=None) for sibling in described(hub, name, **options).siblings])
    with caplog.at_level(logging.WARNING):
        store.save_locally(MODEL)
    assert caplog.messages == [">> The HuggingFace Hub does not give the digest of 6 of these files (README.md, config.json, model.safetensors, "
                               "sub/special.json, tokenizer_config.json, vocab.txt): their content is saved as it is received, and is not compared with anything"]
    # A size without a digest is not enough: the same number of other bytes would be saved
    caplog.clear()
    hub.model_info = lambda name, **options: types.SimpleNamespace(id=name, sha=COMMIT, siblings=[
        types.SimpleNamespace(rfilename=sibling.rfilename, size=sibling.size, blob_id=None if sibling.rfilename == "vocab.txt" else sibling.blob_id, lfs=sibling.lfs)
        for sibling in described(hub, name, **options).siblings])
    with caplog.at_level(logging.WARNING):
        store.save_locally(MODEL)
    assert caplog.messages == [">> The HuggingFace Hub does not give the digest of 1 of these files (vocab.txt): "
                               "their content is saved as it is received, and is not compared with anything"]
    # A digest without a size is enough: the files are compared with it, and nothing is said of them
    caplog.clear()
    hub.model_info = lambda name, **options: types.SimpleNamespace(id=name, sha=COMMIT, siblings=[
        types.SimpleNamespace(rfilename=sibling.rfilename, size=None, blob_id=sibling.blob_id, lfs=sibling.lfs) for sibling in described(hub, name, **options).siblings])
    hub.received = {"vocab.txt": b"?" * len(FILES["vocab.txt"])}
    shutil.rmtree(hub.cache)
    with caplog.at_level(logging.WARNING):
        copy = store.save_locally(MODEL)
    assert len(caplog.messages) == 1 and caplog.messages[0].startswith(f">> vocab.txt is not the file of {MODEL} at the commit {COMMIT}: Git names its content ")
    assert files_of(copy, but=("model.json",)) == {file: FILES[file] for file in COPIED}


def test_revision_that_is_not_found_is_named(repository, hub):
    """When none was asked: the commit that the Hub gave for the model, or its main branch."""
    from huggingface_hub.utils import RevisionNotFoundError

    error = RevisionNotFoundError("404 Client Error")
    hub.hf_hub_download = lambda *arguments, **options: (_ for _ in ()).throw(error)
    with pytest.raises(store.CopyError) as stopped:
        store.save_locally(MODEL)
    assert str(stopped.value).startswith(f"{MODEL} has no revision {COMMIT}: a revision is ")
    hub.error = error
    with pytest.raises(store.CopyError) as stopped:
        store.save_locally(MODEL)
    assert str(stopped.value).startswith(f"{MODEL} has no revision main: a revision is ")


def test_digests_are_the_ones_of_the_whole_file(tmp_path):
    """A file is read block by block: the weights of a model are hundreds of blocks."""
    content = bytes(range(256)) * 10_000
    (tmp_path / "weights").write_bytes(content)
    assert len(content) > 2 * (1 << 20)
    assert store.digests_of(tmp_path / "weights") == (len(content), hashlib.sha256(content).hexdigest(), git_name(content))


def test_copy_is_compared_with_its_manifest(repository):
    """`verify` reads every file: one that was changed without its size, one that is missing, one that was added."""
    copy = copy_of(repository, MODEL)
    (copy / "sub").mkdir()
    (copy / "sub" / "vocab.txt").write_text("a\nb\n")
    write_manifest_of_a_copy(copy, MODEL)
    assert store.verify(copy) == []
    # What a file browser leaves is not a file of the model
    (copy / ".DS_Store").write_bytes(b"\0")
    assert store.verify(copy) == []

    (copy / "model.safetensors").write_bytes(b"1" * 1500)
    (copy / "sub" / "vocab.txt").write_text("a\n")
    (copy / "config.json").unlink()
    (copy / "tokenizer.model").write_text("added")
    (copy / "sub" / "more.txt").write_text("added")
    assert store.verify(copy) == [
        "config.json is missing",
        f"model.safetensors has another content: its SHA-256 is {hashlib.sha256(b'1' * 1500).hexdigest()} instead of {hashlib.sha256(b'0' * 1500).hexdigest()}",
        "sub/more.txt was added",
        "sub/vocab.txt has 2 bytes instead of 4",
        "tokenizer.model was added",
    ]
    # A copy whose files are not listed cannot be compared with anything
    for other in (copy_of(repository, "Other/earlier", earlier=True), copy_of(repository, "Other/by-hand", revision=...)):
        assert store.verify(other) == ["its files are not listed: it was not saved by this version of `download`, and cannot be compared with anything"]


# ---------------------------------------------------------------------------------------------
# The command: download, list, info, verify, remove
# ---------------------------------------------------------------------------------------------

def test_download_saves_the_models_of_the_file(model_command, repository, saved):
    model_command("download")
    assert saved == [("Dr-BERT/DrBERT-7GB", None), ("almanach/camembert-base", None)]
    assert (repository / "models" / "pretrained" / "almanach" / "camembert-base" / "model.json").is_file()
    # What is saved is not downloaded again, unless it is asked for
    saved.clear()
    model_command("download")
    assert saved == []
    model_command("download", "camembert", "--force")
    assert saved == [("almanach/camembert-base", None)]


def test_download_saves_the_models_that_are_given(model_command, repository, saved):
    """By their short names or their names on the Hub: other models than the ones of the file too."""
    model_command("download", "drbert-fs", "another/model")
    assert saved == [("Dr-BERT/DrBERT-7GB", None), ("another/model", None)]
    assert sorted(name for name, _, _ in store.saved_copies()) == ["Dr-BERT/DrBERT-7GB", "another/model"]
    # The name of a model of the file in another case is this model: it is saved, and already saved, under the name of the file
    model_command("download", "almanach/CamemBERT-Base", "dr-bert/drbert-7gb")
    assert saved[2:] == [("almanach/camembert-base", None)]

    # One revision of one model
    model_command("download", "another/model", "--revision", "v2", "--force")
    assert saved[-1] == ("another/model", "v2")
    assert refused(model_command, "download", "--revision", "v2") == "--revision is the revision of one model: give this model"


def test_download_does_not_save_a_directory(model_command, repository, saved, caplog, tmp_path):
    (repository / "my_model").mkdir()
    (repository / "models.yaml").write_text("Mine: my_model\nDrBERT-FS: Dr-BERT/DrBERT-7GB\n")
    with caplog.at_level("INFO"):
        model_command("download")
    assert saved == [("Dr-BERT/DrBERT-7GB", None)]
    assert f">> my_model is a directory: it is read where it is, {repository / 'my_model'}" in caplog.messages

    # The copy of a model that was carried somewhere else, given by its path: it is not saved again in the copies
    elsewhere = tmp_path / "elsewhere" / "DrBERT-7GB"
    shutil.copytree(repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB", elsewhere)
    saved.clear()
    with caplog.at_level("INFO"):
        model_command("download", elsewhere, "--force")
    assert saved == [] and caplog.messages[-1] == f">> {elsewhere} is a directory: it is read where it is, {elsewhere}"
    # By the path of the copy where the copies are, it is the model: however this path is written
    model_command("download", repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB", "--force")
    assert saved == [("Dr-BERT/DrBERT-7GB", None)]
    os.symlink(repository / "models" / "pretrained", tmp_path / "link")
    model_command("download", tmp_path / "link" / "Dr-BERT" / "DrBERT-7GB", "--force")
    assert saved == [("Dr-BERT/DrBERT-7GB", None)] * 2


def test_download_needs_models(model_command, repository, saved):
    """Without `models.yaml`, the command says how to give the models instead of failing on the file."""
    (repository / "models.yaml").unlink()
    assert refused(model_command, "download") == f"`models.yaml` is not in {repository}: give the models to save, `download <model> ...`."
    model_command("download", "another/model")
    assert saved == [("another/model", None)]


def test_models_that_are_not_saved_do_not_stop_the_other_ones(model_command, repository, saved, caplog):
    """The command ends with an error that names them, once the other models are saved."""
    (repository / "models.yaml").write_text("First: First/Unknown\nDrBERT-FS: Dr-BERT/DrBERT-7GB\nLast: Last/Unknown\n")
    with caplog.at_level(logging.ERROR):
        assert refused(model_command, "download") == "2 of the 3 models were not saved: First/Unknown, Last/Unknown"
    assert saved == [("Dr-BERT/DrBERT-7GB", None)]
    assert caplog.messages == [">> First/Unknown is not a model of the HuggingFace Hub.", ">> Last/Unknown is not a model of the HuggingFace Hub."]
    # One model: what stopped it is the error of the command
    assert refused(model_command, "download", "Some/Unknown") == "Some/Unknown is not a model of the HuggingFace Hub."


def test_copy_of_an_earlier_version_is_not_replaced_without_being_asked(model_command, repository, saved, caplog):
    """The runs of a model do not all start from the same weights before and after: the command says what the copy is, and how to replace it."""
    earlier = copy_of(repository, "Dr-BERT/DrBERT-7GB", earlier=True)
    by_hand = copy_of(repository, "almanach/camembert-base", revision=...)
    with caplog.at_level(logging.INFO):
        model_command("download")
    assert saved == []
    assert caplog.messages == [
        f">> The copy of Dr-BERT/DrBERT-7GB in {earlier} was saved by an earlier version of the toolkit: it may not be the files that the HuggingFace Hub "
        f"has for this model (see docs/model.md). `python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB --force` saves it again, {HUB}.",
        f">> almanach/camembert-base is saved in {by_hand}",
    ]
    assert caplog.records[0].levelname == "WARNING"
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model_command("download", "--force")
    assert saved == [("Dr-BERT/DrBERT-7GB", None), ("almanach/camembert-base", None)]
    assert store.state_of(earlier) == (store.WHOLE, None)
    # The runs that read the earlier copy stay, and are not computed again: it is said once the copy is replaced, and
    # not of the model that was put there by hand
    assert caplog.messages == [
        ">> The runs of Dr-BERT/DrBERT-7GB that read its earlier copy are kept: the command that trains does not compute again a run whose "
        "results are in runs/. To compute them from the new copy, move their results away (see docs/model.md)"]
    # A download that fails replaces nothing: the earlier copy is still the one that the runs read, and nothing is said of them
    not_replaced = copy_of(repository, "Some/Unknown", earlier=True)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert refused(model_command, "download", "Some/Unknown", "--force") == "Some/Unknown is not a model of the HuggingFace Hub."
    assert caplog.messages == [] and store.state_of(not_replaced) == (store.EARLIER, None)


def test_copy_that_is_not_whole_is_saved_again(model_command, repository, saved, caplog):
    """A copy that lost a file, and a directory that an earlier download left without a model: without `--force`."""
    damaged = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (damaged / "model.safetensors").unlink()
    (repository / "models" / "pretrained" / "almanach" / "camembert-base").mkdir(parents=True)
    with caplog.at_level(logging.INFO):
        model_command("download")
    # As the commit that it was, not the last one: the runs of the model read the same files before and after
    assert saved == [("Dr-BERT/DrBERT-7GB", COMMIT), ("almanach/camembert-base", None)]
    assert caplog.messages == [f">> The copy of Dr-BERT/DrBERT-7GB in {damaged} is damaged, model.safetensors is missing: it is saved again, as the commit that it was, {COMMIT}"]


@pytest.mark.parametrize("options, revision", [([], "1" * 40), (["--revision", "v2"], "v2"), (["--force"], None), (["--force", "--revision", "v2"], "v2")])
def test_damaged_copy_is_saved_again_as_the_commit_that_it_was(options, revision, model_command, repository, saved, caplog):
    """Unless another revision is asked, or the last one with `--force`: the command that a run gives for a damaged copy has neither."""
    damaged = copy_of(repository, "Dr-BERT/DrBERT-7GB", revision="1" * 40)
    (damaged / "model.safetensors").unlink()
    with caplog.at_level(logging.INFO):
        model_command("download", "drbert-fs", *options)
    assert saved == [("Dr-BERT/DrBERT-7GB", revision)]
    assert caplog.messages == [f">> The copy of Dr-BERT/DrBERT-7GB in {damaged} is damaged, model.safetensors is missing: it is saved again"
                               + (f", as the commit that it was, {'1' * 40}" if not options else "")]


def test_damaged_copy_whose_manifest_cannot_be_read_is_saved_again_as_the_last_commit(model_command, repository, saved, caplog):
    """Nothing says which commit it was."""
    damaged = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (damaged / "model.json").write_text('{"format": 1, "name": "Dr-BERT/DrB')
    with caplog.at_level(logging.INFO):
        # By its name, or by its path: its place says which model it is the copy of
        model_command("download", damaged)
    assert saved == [("Dr-BERT/DrBERT-7GB", None)]
    assert caplog.messages == [f">> The copy of Dr-BERT/DrBERT-7GB in {damaged} is damaged, its manifest, model.json, cannot be read: it is saved again"]


@pytest.mark.parametrize("revision", [1234567, ["1" * 40], True, {"commit": "1" * 40}, ""])
def test_damaged_copy_whose_manifest_names_no_commit_is_saved_again_as_the_last_commit(revision, model_command, repository, saved, caplog):
    """A manifest that somebody wrote may have anything where the commit is: only a text is asked from the Hub as a revision."""
    damaged = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (damaged / "model.json").write_text(json.dumps({**read_json(damaged / "model.json"), "revision": revision}))
    (damaged / "model.safetensors").unlink()
    with caplog.at_level(logging.INFO):
        model_command("download", "drbert-fs")
    assert saved == [("Dr-BERT/DrBERT-7GB", None)]
    assert caplog.messages == [f">> The copy of Dr-BERT/DrBERT-7GB in {damaged} is damaged, model.safetensors is missing: it is saved again"]


def test_damaged_copy_whose_manifest_cannot_be_read_and_names_a_commit_is_saved_again_as_this_commit(model_command, repository, saved, caplog):
    """A manifest that somebody wrote, whose files are not described as `download` describes them: it still says which commit the copy was."""
    damaged = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (damaged / "model.json").write_text(json.dumps({**read_json(damaged / "model.json"), "files": {"config.json": 2, "model.safetensors": 1500}}))
    assert store.state_of(damaged) == (store.DAMAGED, "its manifest, model.json, cannot be read")
    with caplog.at_level(logging.INFO):
        model_command("download", "drbert-fs")
    assert saved == [("Dr-BERT/DrBERT-7GB", COMMIT)]
    assert caplog.messages == [f">> The copy of Dr-BERT/DrBERT-7GB in {damaged} is damaged, its manifest, model.json, cannot be read: it is saved again, as the commit that it was, {COMMIT}"]
    # The page of the models says what decides, a manifest that names no commit: the commands say of this one too that it cannot be read
    (page,) = [line for line in (REPO / "docs" / "model.md").read_text(encoding="utf-8").splitlines() if line.startswith("- **A copy that lost a file**")]
    assert "The last commit is saved when the manifest names no commit" in page and "the manifest itself cannot be read" not in page


def test_damaged_copy_whose_commit_the_hub_does_not_have_any_more(model_command, repository, hub, caplog):
    """The history of a repository may be rewritten: the command that a run gives for a damaged copy then says how to save the last commit instead."""
    from huggingface_hub.utils import RevisionNotFoundError

    damaged = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (damaged / "model.safetensors").unlink()
    copy_of(repository, "almanach/camembert-base")
    hub.error = RevisionNotFoundError("404 Client Error")
    no_revision = f"Dr-BERT/DrBERT-7GB has no revision {COMMIT}: a revision is a branch, a tag or a whole commit of https://huggingface.co/Dr-BERT/DrBERT-7GB."
    instead = " It is the commit of the damaged copy: `python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB --force` saves the last commit of the main branch instead."
    assert refused(model_command, "download", "drbert-fs") == no_revision + instead
    assert hub.asked == [("Dr-BERT/DrBERT-7GB", COMMIT, True, store.HUB_TIMEOUT)]
    # With the other models, which are saved
    with caplog.at_level(logging.ERROR):
        assert refused(model_command, "download") == "1 of the 2 models were not saved: Dr-BERT/DrBERT-7GB"
    assert caplog.messages == [f">> {no_revision}{instead}"]
    # A revision that is asked for and is not found is not the commit of the copy: nothing more is said of it
    assert refused(model_command, "download", "drbert-fs", "--revision", "v9") == no_revision.replace(COMMIT, "v9")
    assert refused(model_command, "download", "drbert-fs", "--force") == no_revision.replace(COMMIT, "main")
    # The command that is given saves the last commit, once the Hub has one
    hub.error = None
    model_command(*instead.split("`")[1].split()[3:])
    assert store.state_of(damaged) == (store.WHOLE, None) and hub.asked[-1] == ("Dr-BERT/DrBERT-7GB", None, True, store.HUB_TIMEOUT)


def test_what_else_stops_the_download_of_a_damaged_copy_is_not_said_to_be_its_commit(model_command, repository, hub):
    """What else stops the download of a damaged copy is said as it is of any model: `--force` would not save it either, from a repository that is gone or without the network."""
    from huggingface_hub.utils import RepositoryNotFoundError

    damaged = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (damaged / "model.safetensors").unlink()
    # An answer of the Hub, as the one of a revision that is not found: the repository itself is not there any more
    hub.error = RepositoryNotFoundError("404 Client Error")
    assert refused(model_command, "download", "drbert-fs") == (
        "Dr-BERT/DrBERT-7GB is not a model of the HuggingFace Hub, or it is a private one: "
        "check its name on https://huggingface.co/Dr-BERT/DrBERT-7GB, or log in with `huggingface-cli login`.")
    # The network, when nothing answers
    hub.error = ConnectionError("Connection refused")
    assert refused(model_command, "download", "drbert-fs") == f"Dr-BERT/DrBERT-7GB was not downloaded from the HuggingFace Hub: Connection refused. A model is downloaded {HUB}."
    # The commit of the copy was asked both times
    assert hub.asked == [("Dr-BERT/DrBERT-7GB", COMMIT, True, store.HUB_TIMEOUT)] * 2


BY_HAND = ("by hand: a model that was put there without `download`. Nothing says which revision it is, nor lists its files. "
           "`download <model> --force` replaces it by the files of the HuggingFace Hub.")
EARLIER = "earlier version: a copy that may not be the files of the HuggingFace Hub, see docs/model.md. `download <model> --force` saves it again."
DAMAGED = "damaged: a file of the copy is missing or was cut, `info <model>` says which one. `download <model>` saves the copy again."


def test_download_removes_what_a_killed_download_left(model_command, repository, saved):
    """Next to a copy that is whole, which is not saved again: what a download that was killed left an hour ago or more is removed all the same."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    old = time.time() - 2 * 3600
    for name, age in ((".saving-DrBERT-7GB.aaaa", old), (".replaced-DrBERT-7GB.bbbb", old), (".saving-DrBERT-7GB.cccc", None), (".saving-Other.dddd", old)):
        (copy.parent / name).mkdir()
        (copy.parent / name / "model.safetensors").write_bytes(b"0" * 100)
        if age is not None:
            os.utime(copy.parent / name, (age, age))
    model_command("download", "drbert-fs")
    # What is recent may be a download that is running, and the rest is of another model
    assert saved == [] and entries(copy.parent) == [".saving-DrBERT-7GB.cccc", ".saving-Other.dddd", "DrBERT-7GB"]
    # `remove` leaves nothing of the model either
    os.utime(copy.parent / ".saving-DrBERT-7GB.cccc", (old, old))
    model_command("remove", "drbert-fs", "--yes")
    assert entries(copy.parent) == [".saving-Other.dddd"]


def test_download_removes_what_a_killed_download_left_where_a_link_leads(model_command, repository, saved, tmp_path):
    """The copy is a link to another disk: what was left is next to the directory that the link leads to, or next to the link when the copy was moved since."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    elsewhere = tmp_path / "other disk" / "DrBERT-7GB"
    elsewhere.parent.mkdir()
    shutil.move(copy, elsewhere)
    copy.symlink_to(elsewhere)
    old = time.time() - 2 * 3600
    for directory in (copy.parent, elsewhere.parent):
        (directory / ".saving-DrBERT-7GB.aaaa").mkdir()
        os.utime(directory / ".saving-DrBERT-7GB.aaaa", (old, old))
    model_command("download", "drbert-fs")
    assert saved == [] and entries(copy.parent) == ["DrBERT-7GB"] and entries(elsewhere.parent) == ["DrBERT-7GB"]


def test_directory_that_cannot_be_listed_does_not_stop_the_command(model_command, repository, saved, caplog, tmp_path):
    """A copy that is a link into the directory of somebody else, which this user crosses and cannot list: nothing is removed there, and the models are looked at."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    theirs = tmp_path / "of somebody else"
    theirs.mkdir()
    shutil.move(copy, theirs / "DrBERT-7GB")
    copy.symlink_to(theirs / "DrBERT-7GB")
    theirs.chmod(0o111)
    try:
        if os.access(theirs, os.R_OK):
            pytest.skip("this user lists every directory")
        assert store.remove_leftovers(store.place_of(str(copy))) is None
        with caplog.at_level(logging.INFO):
            model_command("download")
        # The copy is whole, and the model that follows it in the file is saved
        assert caplog.messages == [f">> Dr-BERT/DrBERT-7GB is saved in {copy}"] and saved == [("almanach/camembert-base", None)]
    finally:
        theirs.chmod(0o755)
    # Nor a directory that is not there, or not there any more
    assert store.remove_leftovers(str(tmp_path / "not there" / "DrBERT-7GB")) is None


def test_directory_that_is_not_a_copy_is_not_replaced_without_being_asked(model_command, repository, saved, caplog):
    """What somebody put where the copy of a model would be, and is not a model: the command says how to replace it."""
    place = repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    place.mkdir(parents=True)
    (place / "NOTES.txt").write_text("mine")
    expected = (f"{place} is not the copy of a model, it has neither config.json nor model.json, and it is not empty: "
                "`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB --force` replaces this directory, and what it has, by the copy of Dr-BERT/DrBERT-7GB.")
    assert refused(model_command, "download", "drbert-fs") == expected
    assert saved == [] and (place / "NOTES.txt").read_text() == "mine"
    # The other models are saved
    with caplog.at_level(logging.ERROR):
        assert refused(model_command, "download") == "1 of the 2 models were not saved: Dr-BERT/DrBERT-7GB"
    assert saved == [("almanach/camembert-base", None)] and caplog.messages == [f">> {expected}"]
    assert (place / "NOTES.txt").read_text() == "mine"
    model_command("download", "drbert-fs", "--force")
    assert saved[-1] == ("Dr-BERT/DrBERT-7GB", None) and not (place / "NOTES.txt").exists()


def test_file_that_is_where_a_copy_would_be_does_not_stop_the_other_models(model_command, repository, saved, caplog):
    """A file that somebody put where the copy of a model would be: `download` leaves it, says how to replace it, and saves the models that follow it in the file."""
    place = repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    place.parent.mkdir(parents=True)
    place.write_text("mine")
    with caplog.at_level(logging.ERROR):
        assert refused(model_command, "download") == "1 of the 2 models were not saved: Dr-BERT/DrBERT-7GB"
    assert saved == [("almanach/camembert-base", None)] and place.read_text() == "mine"
    assert caplog.messages == [f">> {place} is a file, not the copy of a model: "
                               "`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB --force` replaces it by the copy of Dr-BERT/DrBERT-7GB."]


def test_list_shows_the_models_and_their_copies(model_command, repository):
    (repository / "my_model").mkdir()
    (repository / "my_model" / "config.json").write_text("{}")
    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: almanach/camembert-base\nMine: my_model\n")
    whole = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    copy_of(repository, "Other/model", revision=...)

    lines = model_command("list")
    assert [line.split() for line in lines[:5]] == [
        ["short", "name", "model", "copy", "revision", "saved", "size"],
        ["DrBERT-FS", "Dr-BERT/DrBERT-7GB", "yes", "0123456", "2026-01-31", *size_of(whole).split()],
        ["CamemBERT", "almanach/camembert-base", "no", "-", "-", "-"],
        ["Mine", "my_model", "a", "directory", "-", "-", "2", "bytes"],
        # A copy of a model that is not in the file, which `download` did not save
        ["-", "Other/model", "by", "hand", "unknown", "unknown", "1.5", "kB"],
    ]
    # What `by hand` is, under the table
    assert lines[5:] == [BY_HAND]
    (repository / "models.yaml").unlink()
    assert [line.split()[:2] for line in model_command("list")[1:3]] == [["-", "Dr-BERT/DrBERT-7GB"], ["-", "Other/model"]]


def test_list_shows_every_copy_of_a_model(model_command, repository, tmp_path):
    """The copy of its place, one that is kept next to it under another name, and one that the file gives by its path: each has its row, with its directory."""
    whole = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    kept = whole.parent / "DrBERT-7GB-earlier"
    shutil.copytree(whole, kept)
    (kept / "model.json").write_text(json.dumps({"name": "Dr-BERT/DrBERT-7GB", "revision": None, "saved": None}))
    elsewhere = tmp_path / "shared" / "camembert-base"
    shutil.copytree(copy_of(repository, "almanach/camembert-base"), elsewhere)
    shutil.rmtree(repository / "models" / "pretrained" / "almanach")
    (elsewhere / "model.safetensors").unlink()
    (repository / "models.yaml").write_text(f"DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: {elsewhere}\nAgain: Dr-BERT/DrBERT-7GB\n")

    lines = model_command("list")
    assert [re.split(r"  +", line)[:3] for line in lines[1:5]] == [
        ["DrBERT-FS", "Dr-BERT/DrBERT-7GB", "yes"],
        # The copy that the model is read from, which is not where the copies are: a run stops on it when it is damaged
        ["CamemBERT", f"almanach/camembert-base ({elsewhere})", "damaged"],
        # A second short name for a model
        ["Again", "Dr-BERT/DrBERT-7GB", "yes"],
        ["-", "Dr-BERT/DrBERT-7GB (models/pretrained/Dr-BERT/DrBERT-7GB-earlier)", "earlier version"],
    ]
    assert lines[5:] == [EARLIER, DAMAGED]
    # `verify` tells them apart too
    assert model_command("verify") == [
        "Dr-BERT/DrBERT-7GB: as it was saved",
        "Dr-BERT/DrBERT-7GB (models/pretrained/Dr-BERT/DrBERT-7GB-earlier): cannot be compared, nothing lists its files: an earlier version saved it",
        "2 copies, 0 not as they were saved, 1 that cannot be compared",
    ]


def test_list_says_which_copies_are_not_whole(model_command, repository):
    """A copy of an earlier version, and a copy that lost a file: the table says it, and a line under it what to do."""
    copy_of(repository, "Dr-BERT/DrBERT-7GB", earlier=True)
    copy_of(repository, "Old/moved", revision=None, earlier=True)
    damaged = copy_of(repository, "almanach/camembert-base")
    (damaged / "model.safetensors").unlink()
    lines = model_command("list")
    assert [line.split()[:5] for line in lines[1:4]] == [
        ["DrBERT-FS", "Dr-BERT/DrBERT-7GB", "earlier", "version", "0123456"],
        ["CamemBERT", "almanach/camembert-base", "damaged", "0123456", "2026-01-31"],
        ["-", "Old/moved", "earlier", "version", "unknown"],
    ]
    assert lines[4:] == [EARLIER, DAMAGED]
    # Nothing is said under the table of copies that are whole
    shutil.rmtree(repository / "models" / "pretrained")
    copy_of(repository, "Dr-BERT/DrBERT-7GB")
    assert len(model_command("list")) == 3


def test_list_says_it_of_a_copy_that_is_not_in_the_file(model_command, repository):
    damaged = copy_of(repository, "Other/model")
    (damaged / "model.safetensors").unlink()
    lines = model_command("list")
    assert lines[3].split()[:3] == ["-", "Other/model", "damaged"]
    assert lines[4:] == [DAMAGED]


def test_info_says_what_the_copy_of_a_model_is(model_command, repository):
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    lines = model_command("info", "drbert-fs")
    assert lines[:2] == ["Dr-BERT/DrBERT-7GB (DrBERT-FS)", f"copy: {copy}, {size_of(copy)}"]
    described = json.loads("\n".join(lines[2:]))
    assert described == read_json(copy / "model.json") and (described["format"], described["revision"], sorted(described["files"])) == (1, COMMIT, ["config.json", "model.safetensors"])
    # By the path of its copy too
    assert model_command("info", copy) == lines

    assert model_command("info", "another/model") == [
        "another/model",
        f"no copy: it is read from the HuggingFace Hub. `python -m drbenchmark.model.cli download another/model` saves one in {repository}/models/pretrained/another/model",
    ]
    (repository / "my_model").mkdir()
    assert model_command("info", repository / "my_model") == ["my_model", f"a directory: {repository / 'my_model'}, 0 bytes"]


def test_info_says_what_is_wrong_with_a_copy(model_command, repository):
    command = "`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB"
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB", earlier=True)
    lines = model_command("info", "drbert-fs")
    assert lines[2] == (f"saved by an earlier version: it may not be the files that the HuggingFace Hub has for this model, see docs/model.md. "
                        f"{command} --force` saves it again, {HUB}.")
    assert json.loads("\n".join(lines[3:])) == {"name": "Dr-BERT/DrBERT-7GB", "revision": COMMIT, "saved": "2026-01-31"}

    write_manifest_of_a_copy(copy, "Dr-BERT/DrBERT-7GB")
    (copy / "model.safetensors").write_bytes(b"0" * 10)
    assert model_command("info", "drbert-fs")[2] == f"damaged: model.safetensors has 10 bytes instead of 1500. {command}` saves it again, {HUB}."
    # A manifest that was cut: by the name of the model, or by the path of its copy
    (copy / "model.json").write_text('{"format": 1, "name": "Dr-BERT/DrB')
    for reference in ("drbert-fs", copy):
        assert model_command("info", reference)[:3] == [
            "Dr-BERT/DrBERT-7GB (DrBERT-FS)", f"copy: {copy}, {size_of(copy)}", f"damaged: its manifest, model.json, cannot be read. {command}` saves it again, {HUB}."]

    by_hand = copy_of(repository, "Other/model", revision=...)
    lines = model_command("info", "Other/model")
    assert lines[:3] == ["Other/model", f"copy: {by_hand}, 1.5 kB", "copied by hand: it has no manifest, and nothing says which revision of the model it is."]
    assert json.loads("\n".join(lines[3:])) == {"name": "Other/model", "revision": None, "saved": None}


def test_info_does_not_give_a_command_that_download_refuses(model_command, repository, saved):
    """What somebody put where the copy of a model would be is only replaced with `--force`: `info` gives the command that `download` gives."""
    place = repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    place.mkdir(parents=True)
    # An empty directory is replaced without being asked
    assert model_command("info", "drbert-fs")[1] == f"no copy: it is read from the HuggingFace Hub. `python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB` saves one in {place}"
    (place / "NOTES.txt").write_text("mine")
    command = "`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB --force`"
    assert model_command("info", "drbert-fs") == [
        "Dr-BERT/DrBERT-7GB (DrBERT-FS)",
        f"no copy: it is read from the HuggingFace Hub. {place} has neither config.json nor model.json: {command} replaces this directory, and what it has, by the copy of the model",
    ]
    # The command without `--force` is refused, with the same command instead: the one that `info` gives is not
    assert command in refused(model_command, "download", "drbert-fs") and saved == []
    model_command(*command.strip("`").split()[3:])
    assert saved == [("Dr-BERT/DrBERT-7GB", None)] and not (place / "NOTES.txt").exists()


def test_file_that_is_where_a_copy_would_be_is_said(model_command, repository, hub):
    """An archive or a note that has the name of the model: `download` only replaces it with `--force`, and what reads the model gives this command."""
    place = repository / "models" / "pretrained" / "Dr-BERT" / "DrBERT-7GB"
    place.parent.mkdir(parents=True)
    place.write_text("not a directory")
    command = "`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB --force`"
    assert not store.is_filled(place) and not store.is_copy(place)
    expected = (f"The model Dr-BERT/DrBERT-7GB is not a directory, and its copy is not in {place}, where it is read in offline mode: a file is there, not the copy of a model.\n"
                f"{command} replaces it by the copy of the model, {HUB}.")
    assert store.missing(store.resolve("drbert-fs", offline=True), True) == expected
    with pytest.raises(SystemExit) as stopped:
        store.local_model("drbert-fs", offline=True)
    assert stopped.value.code == expected.replace("in offline mode", "with --offline") + " Or do not give --offline."
    assert model_command("info", "drbert-fs") == [
        "Dr-BERT/DrBERT-7GB (DrBERT-FS)",
        f"no copy: it is read from the HuggingFace Hub. {place} is a file, not the copy of a model: {command} replaces it by the copy of the model"]
    # The command without `--force` is refused, with the same command instead: the file stays
    assert refused(model_command, "download", "drbert-fs") == f"{place} is a file, not the copy of a model: {command} replaces it by the copy of Dr-BERT/DrBERT-7GB."
    assert place.read_text() == "not a directory" and hub.asked == []
    # The command that is given, as it is printed, saves the model in the place of the file
    model_command(*command.strip("`").split()[3:])
    assert store.state_of(place) == (store.WHOLE, None) and entries(place.parent) == ["DrBERT-7GB"]


def test_info_says_what_is_wrong_with_a_copy_that_is_elsewhere(model_command, repository, tmp_path):
    """Given by its path: the command that saves a copy again does not write there, and a manifest that cannot be read does not name the model."""
    elsewhere = tmp_path / "shared" / "DrBERT-7GB"
    shutil.copytree(copy_of(repository, "Dr-BERT/DrBERT-7GB"), elsewhere)
    (elsewhere / "model.safetensors").write_bytes(b"0" * 10)
    assert model_command("info", elsewhere)[:3] == [
        "Dr-BERT/DrBERT-7GB (DrBERT-FS)", f"copy: {elsewhere}, {size_of(elsewhere)}",
        f"damaged: model.safetensors has 10 bytes instead of 1500. `download` saves the copy of Dr-BERT/DrBERT-7GB in {repository}/models/pretrained/Dr-BERT/DrBERT-7GB, "
        f"not in this directory: carry the copy again from where it was saved, or save one with `python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB --revision {COMMIT}`, "
        f"{HUB}, and give the model by its name."]
    (elsewhere / "model.json").write_text('{"format": 1, "name": "Dr-BERT/DrB')
    assert model_command("info", elsewhere) == [str(elsewhere), f"a directory: {elsewhere}, {size_of(elsewhere)}", *unreadable(elsewhere).splitlines()]
    # A directory of one's own
    (elsewhere / "model.json").unlink()
    assert model_command("info", elsewhere) == [str(elsewhere), f"a directory: {elsewhere}, {size_of(elsewhere)}"]


def test_verify_compares_the_copies_with_what_was_saved(model_command, repository):
    first, second = copy_of(repository, "Dr-BERT/DrBERT-7GB"), copy_of(repository, "almanach/camembert-base")
    assert model_command("verify") == ["Dr-BERT/DrBERT-7GB: as it was saved", "almanach/camembert-base: as it was saved", "2 copies, 0 not as they were saved"]
    assert model_command.status == 0

    # The same number of bytes, which only reading the file tells from the ones that were saved
    (second / "model.safetensors").write_bytes(b"1" * 1500)
    lines = model_command("verify")
    assert lines[:2] == ["Dr-BERT/DrBERT-7GB: as it was saved", "almanach/camembert-base: NOT AS IT WAS SAVED"]
    assert lines[2].startswith("    model.safetensors has another content: its SHA-256 is ")
    # What saves it again, as the commit that it was: its files have their sizes, and a plain `download` would take it for a copy that is whole
    assert lines[3:] == [f"    `python -m drbenchmark.model.cli download almanach/camembert-base --force --revision {COMMIT}` saves it again, {HUB}.",
                         "2 copies, 1 not as they were saved"]
    assert model_command.status == 1

    # The copies that are given, by their short names, their names or their paths
    assert model_command("verify", "drbert-fs", first) == ["Dr-BERT/DrBERT-7GB: as it was saved"] * 2 + ["2 copies, 0 not as they were saved"]
    assert model_command("verify", "camembert")[-1] == "1 copy, 1 not as it was saved" and model_command.status == 1
    assert refused(model_command, "verify", "another/model") == (
        f"another/model has no copy in {repository}/models/pretrained: the copies are listed by `python -m drbenchmark.model.cli list`")
    assert first.is_dir()


def test_verify_prints_every_problem_of_a_copy(model_command, repository):
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    (copy / "model.safetensors").write_bytes(b"1" * 1500)
    (copy / "added.txt").write_text("added")
    lines = model_command("verify")
    assert lines[:2] == ["Dr-BERT/DrBERT-7GB: NOT AS IT WAS SAVED", "    added.txt was added"]
    assert lines[2].startswith("    model.safetensors has another content: ") and lines[3].startswith("    `python -m drbenchmark.model.cli download ")
    assert lines[4:] == ["1 copy, 1 not as it was saved"]


def test_verify_says_what_saves_a_copy_again(model_command, repository, saved, tmp_path):
    """The command that it gives, as it is printed, makes the copy what it was: the same commit, for the runs of the model."""
    command = "`python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB"
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB", revision="1" * 40)

    def how():
        lines = model_command("verify", "drbert-fs")
        assert lines[0] == "Dr-BERT/DrBERT-7GB: NOT AS IT WAS SAVED" and lines[-1] == "1 copy, 1 not as it was saved" and model_command.status == 1
        return lines[-2]

    # Other bytes of the same number: `download` takes the copy for one that is whole, and only `--force` replaces it, by the commit that is given
    (copy / "model.safetensors").write_bytes(b"1" * 1500)
    assert how() == f"    {command} --force --revision {'1' * 40}` saves it again, {HUB}."
    model_command("download", "drbert-fs")
    assert saved == []
    model_command(*how().split("`")[1].split()[3:])
    assert saved == [("Dr-BERT/DrBERT-7GB", "1" * 40)] and model_command("verify", "drbert-fs")[0] == "Dr-BERT/DrBERT-7GB: as it was saved"
    # A file that was added, in a copy whose manifest names no commit: the last one
    write_manifest_of_a_copy(copy, "Dr-BERT/DrBERT-7GB", None)
    (copy / "added.txt").write_text("added")
    assert how() == f"    {command} --force` saves it again, {HUB}."
    # A copy that lost a file is saved again by a plain `download`, as the commit that it was
    write_manifest_of_a_copy(copy, "Dr-BERT/DrBERT-7GB", "1" * 40)
    (copy / "added.txt").unlink()
    (copy / "config.json").unlink()
    assert how() == f"    {command}` saves it again, {HUB}."
    model_command(*how().split("`")[1].split()[3:])
    assert saved[-1] == ("Dr-BERT/DrBERT-7GB", "1" * 40)
    # A copy that is somewhere else is not the one that the command saves
    elsewhere = tmp_path / "shared" / "DrBERT-7GB"
    shutil.copytree(copy_of(repository, "almanach/camembert-base", revision="2" * 40), elsewhere)
    (elsewhere / "model.safetensors").write_bytes(b"1" * 1500)
    shutil.rmtree(repository / "models" / "pretrained" / "almanach")
    lines = model_command("verify", elsewhere)
    assert lines[2] == (f"    `download` saves the copy of almanach/camembert-base in {repository}/models/pretrained/almanach/camembert-base, not in this directory: "
                        f"carry the copy again from where it was saved, or save one with `python -m drbenchmark.model.cli download almanach/camembert-base "
                        f"--revision {'2' * 40}`, {HUB}, and give the model by its name.")


def test_verify_does_not_say_that_a_copy_changed_when_nothing_lists_its_files(model_command, repository):
    """A model that was put there by hand, and a copy of an earlier version: they cannot be compared, which is not a copy that changed."""
    copy_of(repository, "Dr-BERT/DrBERT-7GB")
    copy_of(repository, "Other/by-hand", revision=...)
    copy_of(repository, "Other/earlier", earlier=True)
    assert model_command("verify") == [
        "Dr-BERT/DrBERT-7GB: as it was saved",
        "Other/by-hand: cannot be compared, nothing lists its files: it was put there by hand",
        "Other/earlier: cannot be compared, nothing lists its files: an earlier version saved it",
        "3 copies, 0 not as they were saved, 2 that cannot be compared",
    ]
    assert model_command.status == 0
    assert model_command("verify", "Other/by-hand")[-1] == "1 copy, 0 not as it was saved, 1 that cannot be compared" and model_command.status == 0


def test_verify_says_that_a_manifest_cannot_be_read(model_command, repository):
    """As `list`, `info` and a run say it: this version saved the copy, and its manifest was cut."""
    cut = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    for content in ('{"format": 1, "name": "Dr-BERT/DrB', "[]", ""):
        (cut / "model.json").write_text(content)
        assert store.verify(cut) == ["its manifest, model.json, cannot be read"]
    assert model_command("verify") == [
        "Dr-BERT/DrBERT-7GB: NOT AS IT WAS SAVED", "    its manifest, model.json, cannot be read",
        # Nothing says which commit it was: the last one is saved
        f"    `python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB` saves it again, {HUB}.",
        "1 copy, 1 not as it was saved",
    ]
    assert model_command.status == 1


def test_verify_reads_a_copy_that_is_given_by_its_path_wherever_it_is(model_command, repository, tmp_path):
    """A copy that was carried somewhere else is read by the runs: its files are compared with its manifest too."""
    elsewhere = tmp_path / "shared" / "DrBERT-7GB"
    here = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    shutil.copytree(here, elsewhere)
    # Its line has its directory: the copy of the same model that is where the copies are is another one, and may not say the same
    (elsewhere / "model.safetensors").write_bytes(b"1" * 1500)
    lines = model_command("verify", "drbert-fs", elsewhere, here)
    assert lines[:2] == ["Dr-BERT/DrBERT-7GB: as it was saved", f"Dr-BERT/DrBERT-7GB ({elsewhere}): NOT AS IT WAS SAVED"]
    assert lines[4:] == ["Dr-BERT/DrBERT-7GB: as it was saved", "3 copies, 1 not as they were saved"] and model_command.status == 1
    shutil.rmtree(repository / "models" / "pretrained")
    assert model_command("verify", elsewhere)[0] == f"Dr-BERT/DrBERT-7GB ({elsewhere}): NOT AS IT WAS SAVED" and model_command.status == 1
    (elsewhere / "model.safetensors").write_bytes(b"0" * 1500)
    assert model_command("verify", elsewhere) == [f"Dr-BERT/DrBERT-7GB ({elsewhere}): as it was saved", "1 copy, 0 not as it was saved"] and model_command.status == 0
    # A directory of one's own is not the copy of a model, with a model.json either: it is then a file of its model
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "config.json").write_text("{}")
    assert refused(model_command, "verify", mine).startswith(f"{mine} has no copy in ")
    (mine / "model.json").write_text('{"format": "layers-model"}')
    assert refused(model_command, "verify", mine).startswith(f"{mine} has no copy in ")


def test_verify_names_a_copy_by_hand_that_is_given_by_its_path_once(model_command, repository):
    """Only the copy of a model of the Hub that is elsewhere has its directory in its line: a model that was put by hand where the copies are, and is given by its path, is named by this path alone."""
    by_hand = copy_of(repository, "Other/by-hand", revision=...)
    said = "cannot be compared, nothing lists its files: it was put there by hand"
    assert model_command("verify", "Other/by-hand")[0] == f"Other/by-hand: {said}"
    # By its path, whole or from the root of the repository: the line has this path, and not its directory after it
    for path in (by_hand, "models/pretrained/Other/by-hand"):
        assert model_command("verify", path) == [f"models/pretrained/Other/by-hand: {said}", "1 copy, 0 not as it was saved, 1 that cannot be compared"]
        assert model_command.status == 0


def test_remove_removes_copies(model_command, repository):
    first, second = copy_of(repository, "Dr-BERT/DrBERT-7GB"), copy_of(repository, "Dr-BERT/Other")
    alone = copy_of(repository, "some-model")
    size, size_of_the_second = fine_tuned.size_of(first) + fine_tuned.size_of(alone), size_of(second)

    assert model_command("remove", "drbert-fs", "some-model") == [
        f"{first}  {size_of(first)}  (the copy of Dr-BERT/DrBERT-7GB)", f"{alone}  {size_of(alone)}  (the copy of some-model)",
        f"2 copies to remove, {fine_tuned.as_size(size)}. Nothing was removed: give --yes to remove them.",
    ]
    assert first.is_dir() and alone.is_dir()
    assert model_command("remove", "drbert-fs", "some-model", "--yes")[-1] == f"2 copies removed, {fine_tuned.as_size(size)}."
    # The copy of another model of the same organisation stays, and the directory that has the copies
    assert not first.exists() and not alone.exists() and second.is_dir()
    assert model_command("remove", "Dr-BERT/Other", "--yes")[-1] == f"1 copy removed, {size_of_the_second}."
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


def test_copy_that_is_a_link_is_not_removed(model_command, repository, tmp_path):
    """The directory that the link leads to may be the copy of other people: the command says it, and removes nothing."""
    copy = copy_of(repository, "Dr-BERT/DrBERT-7GB")
    other = copy_of(repository, "almanach/camembert-base")
    elsewhere = tmp_path / "other disk" / "DrBERT-7GB"
    elsewhere.parent.mkdir()
    shutil.move(copy, elsewhere)
    copy.symlink_to(elsewhere)
    for options in ([], ["--yes"]):
        assert refused(model_command, "remove", "camembert", "drbert-fs", *options) == (
            f"{copy} is a link, to {os.path.realpath(elsewhere)}: `remove` does not follow it. Remove the link, or the directory that it leads to, by hand.")
    assert copy.is_symlink() and (elsewhere / "config.json").is_file() and other.is_dir()


def test_directory_of_an_organisation_is_not_removed_as_a_copy(model_command, repository):
    """`remove Dr-BERT` names no model: the copies of the models of the organisation stay."""
    first, second = copy_of(repository, "Dr-BERT/DrBERT-7GB"), copy_of(repository, "Dr-BERT/Other")
    (repository / "models" / "pretrained" / "Empty").mkdir()
    for name in ("Dr-BERT", "Empty", repository / "models" / "pretrained" / "Dr-BERT"):
        assert refused(model_command, "remove", name, "--yes").startswith(f"{name} has no copy in ")
    assert first.is_dir() and second.is_dir()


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
        "part": runs.write(seed=2, validation=0.875, train_ratio=0.25),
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
        f"{runs.model_dir(paths['part'])}  1.5 kB  (cas-pos, {MODEL}, seed 2, 0.25 of the training set)",
        "2 models to remove, 3.0 kB: 3 models stay. Nothing was removed: give --yes to remove them.",
    ]
    # Nothing is removed without being asked
    assert models_there(runs, paths) == ["best", "first", "other model", "other task", "part"]


def test_model_of_a_try_is_not_the_one_that_is_taken(model_command, kept_models):
    """A run that was given a number of examples, with the best score on the 3 examples of its validation set: the model of the real run stays."""
    runs, paths = kept_models
    tried = runs.write(seed=4, validation=0.99, max_train_samples=8, max_val_samples=3)
    (runs.model_dir(tried) / "model.safetensors").write_bytes(b"0" * 1500)
    assert model_command("remove", "--fine-tuned") == [
        f"{runs.model_dir(paths['first'])}  1.5 kB  (cas-pos, {MODEL}, seed 0)",
        f"{runs.model_dir(paths['part'])}  1.5 kB  (cas-pos, {MODEL}, seed 2, 0.25 of the training set)",
        f"{runs.model_dir(tried)}  1.5 kB  (cas-pos, {MODEL}, seed 4, max examples: train 8, validation 3)",
        "3 models to remove, 4.5 kB: 3 models stay. Nothing was removed: give --yes to remove them.",
    ]
    lines = [re.split(r"  +", line) for line in model_command("list", "--fine-tuned", "--task", "cas-pos", "--model", MODEL)]
    assert lines[0] == ["task", "model", "seed", "train", "max examples", "validation", "size", "taken to predict", "directory"]
    assert [(line[2], line[3], line[4], line[7]) for line in lines[1:]] == [
        ("0", "1", "-", "no"), ("1", "1", "-", "yes"), ("2", "0.25", "-", "no"), ("4", "1", "train 8, validation 3", "no")]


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


def with_what_decoders_kept(runs):
    """Two runs of a decoder that kept the small matrices of `lora`, and one that kept all the weights that it trained: {name: results}."""
    paths = {}
    for name, seed, validation, method in (("matrices", 0, 0.9, "lora"), ("better matrices", 1, 0.4, "lora"), ("whole", 0, 0.7, "full_finetuning")):
        paths[name] = runs.write(seed=seed, validation=validation, metric="loss", model="some/decoder", architecture="decoder", method=method, keep_model=True)
        directory = runs.model_dir(paths[name])
        if method == "lora":
            (directory / "config.json").rename(directory / "adapter_config.json")
        (directory / ("adapter_model.safetensors" if method == "lora" else "model.safetensors")).write_bytes(b"0" * 500)
    return paths


def test_what_decoders_kept_is_listed_and_stays(model_command, kept_models):
    """What the run of a decoder kept of its training is listed with the kept models, under what the run did. No command chooses among them: they stay, unless everything is removed."""
    from drbenchmark.predict import predictor

    runs, paths = kept_models
    decoders = with_what_decoders_kept(runs)
    lines = [re.split(r"  +", line) for line in model_command("list", "--fine-tuned", "--model", "some/decoder")]
    assert lines[0] == ["task", "model", "seed", "validation", "size", "taken to predict", "directory"]
    assert [line[:6] for line in lines[1:]] == [
        ["cas-pos", "some/decoder [full_finetuning]", "0", "0.7000 (loss)", "502 bytes", "no"],
        ["cas-pos", "some/decoder [lora]", "0", "0.9000 (loss)", "502 bytes", "no"],
        ["cas-pos", "some/decoder [lora]", "1", "0.4000 (loss)", "502 bytes", "no"]]

    # The models of the encoders that the command which predicts does not take are to remove, and what the decoders kept stays
    assert model_command("remove", "--fine-tuned") == [
        f"{runs.model_dir(paths['first'])}  1.5 kB  (cas-pos, {MODEL}, seed 0)",
        f"{runs.model_dir(paths['part'])}  1.5 kB  (cas-pos, {MODEL}, seed 2, 0.25 of the training set)",
        "2 models to remove, 3.0 kB: 6 models stay, 3 of them the weights that a decoder trained (--all removes them too). "
        "Nothing was removed: give --yes to remove them.",
    ]
    assert model_command("remove", "--fine-tuned", "--model", "some/decoder", "--yes") == [
        "No model to remove: 3 models stay, 3 of them the weights that a decoder trained (--all removes them too)."]
    assert all(runs.model_dir(path).is_dir() for path in decoders.values())
    # The directory of small matrices is published as the one of a model is: what would be sent is shown first
    matrices = runs.model_dir(decoders["matrices"])
    assert model_command("publish", "--model-dir", matrices, "--repository", "my-org/my-matrices") == [
        f"the model of {matrices}: {matrices}, 502 bytes", "    adapter_config.json, adapter_model.safetensors",
        "To publish in https://huggingface.co/my-org/my-matrices (public). Nothing was published: give --yes to publish it."]
    # Everything is removed when it is asked
    removed = model_command("remove", "--fine-tuned", "--model", "some/decoder", "--all", "--yes")
    assert removed[0] == f"{runs.model_dir(decoders['whole'])}  502 bytes  (cas-pos, some/decoder [full_finetuning], seed 0)"
    assert removed[-1] == "3 models removed, 1.5 kB: 0 models stay." and not any(runs.model_dir(path).is_dir() for path in decoders.values())

    # Once it is removed, the command that predicts says that the runs kept nothing
    with pytest.raises(predictor.PredictError) as refused:
        predictor.chosen_run("cas-pos", "some/decoder")
    assert str(refused.value) == ("The runs of cas-pos for some/decoder are the ones of a decoder: the command that predicts takes the model of a run "
                                  "that fine-tuned an encoder.\nThey kept nothing of a training.")


def test_command_that_predicts_says_where_what_a_decoder_kept_is(kept_models, repository):
    """The runs of a decoder are listed with what they kept, and are not taken to predict: the error says where their weights are."""
    from drbenchmark.predict import predictor

    runs, _ = kept_models
    decoders = with_what_decoders_kept(runs)
    with pytest.raises(predictor.PredictError) as refused:
        predictor.chosen_run("cas-pos", "some/decoder")
    said = str(refused.value).splitlines()
    assert said[0] == "The runs of cas-pos for some/decoder are the ones of a decoder: the command that predicts takes the model of a run that fine-tuned an encoder."
    assert said[1] == ("What they kept of their training is in " + ", ".join(sorted(str(runs.model_dir(path)) for path in decoders.values()))
                       + ": drbenchmark.json and README.md say there how it is loaded.")
    lines = [re.split(r"  +", line) for line in predictor.list_runs("cas-pos", "some/decoder").splitlines()[1:4]]
    assert [line[-1] for line in lines] == ["yes", "yes", "yes"] and [line[3] for line in lines] == ["0.7000 (loss)", "0.9000 (loss)", "0.4000 (loss)"]
    # The directory of what a decoder kept is not the one of a model that predicts
    for name, said in (("matrices", "has the small matrices that a decoder trained (adapter_config.json)"), ):
        with pytest.raises(predictor.PredictError, match="takes the model of a run that fine-tuned an encoder") as refused:
            predictor.load(model_dir=str(runs.model_dir(decoders[name])))
        assert said in str(refused.value)
    whole = runs.model_dir(decoders["whole"])
    (whole / "drbenchmark.json").write_text(json.dumps({"task": "cas-pos", "architecture": "decoder", "method": "full_finetuning"}))
    with pytest.raises(predictor.PredictError) as refused:
        predictor.load(model_dir=str(whole))
    assert str(refused.value) == (f"{whole} has the weights of a decoder that a run trained (full_finetuning): the command that predicts takes the model of a run "
                                  "that fine-tuned an encoder. README.md says there how they are loaded.")
    # A model that has runs as an encoder and as a decoder predicts with the model of its runs as an encoder, whatever the seed that is asked
    encoder = runs.write(seed=0, validation=0.6, model="some/decoder")
    assert predictor.chosen_run("cas-pos", "some/decoder")[0].path == str(encoder) == predictor.chosen_run("cas-pos", "some/decoder", seed=0)[0].path
    with pytest.raises(predictor.PredictError, match="No run of cas-pos for some/decoder has the seed 1: the seeds of its runs are 0."):
        predictor.chosen_run("cas-pos", "some/decoder", seed=1)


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

    # The model of a try, which only its directory gives: its card has the scores of a few examples
    (moved / "drbenchmark.json").write_text(json.dumps({"task": "cas-pos", "model": MODEL, "hyperparameters": {"epochs": 1, "max_train_samples": 8, "max_test_samples": 3}}))
    lines = model_command("publish", "--model-dir", moved, "--repository", "my-org/my-model")
    assert lines[2:] == [
        "    drbenchmark.json says that it is the model of a try, which was given a number of examples (train 8, test 3): "
        "its scores, which are published with it, are not the ones of its task",
        "To publish in https://huggingface.co/my-org/my-model (public). Nothing was published: give --yes to publish it."]
    # Nothing is said of the model of another run
    (moved / "drbenchmark.json").write_text(json.dumps({"task": "cas-pos", "model": MODEL, "hyperparameters": {"epochs": 1, "max_train_samples": None}}))
    assert len(model_command("publish", "--model-dir", moved, "--repository", "my-org/my-model")) == 3

    assert refused(model_command, "publish", "--model-dir", tmp_path, "--repository", "my-org/my-model") == (
        f"{tmp_path} is not the directory of a model: it has neither config.json nor adapter_config.json")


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
    assert completed.stderr == f"{repository}/models.yaml: each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`, in the part of the architecture of the model, `encoders:`, `decoders:`\n"

    (repository / "models.yaml").write_text("Mine: one/model\n")
    completed = python_m("drbenchmark.model.cli", "remove", "mine", "--yes", repository=repository)
    assert completed.returncode == 1 and completed.stderr.startswith("mine has no copy in ")
    usage = python_m("drbenchmark.model.cli", "--help", repository=repository)
    assert usage.returncode == 0 and all(command in usage.stdout for command in ("download", "list", "info", "remove", "publish"))


def test_help_of_download_says_what_force_replaces():
    """A copy that is whole, by the last commit, and what is not a copy where one would be: a plain `download` replaces neither."""
    completed = python_m("drbenchmark.model.cli", "download", "--help")
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert ("--force Save again the models that are saved, as the last commit of their main branch, and replace what is where a copy would be."
            in " ".join(completed.stdout.split()))


def test_help_of_download_says_which_commit_is_saved():
    """The last commit of the main branch, but for a copy that lost a file: a plain `download` saves the commit that it was."""
    completed = python_m("drbenchmark.model.cli", "download", "--help")
    assert completed.returncode == 0, completed.stderr[-3000:]
    # On one line, whatever the width of the terminal
    assert ("--revision REVISION Branch, tag or commit to save of one model (default: the last commit of its main branch; "
            "for a copy that lost a file, the commit that it was).") in " ".join(completed.stdout.split())


@pytest.mark.e2e
def test_run_reads_the_copy_of_its_model_and_writes_its_revision(tiny_bert, synthetic_data, tmp_path):
    """A model that is given by its short name is trained from its copy, without the network: the results say which model and which corpus they are of."""
    repository = tmp_path / "repository"
    recipe = repository / "recipes" / "fr" / "cas"
    recipe.mkdir(parents=True)
    copy_package(repository)
    shutil.copy(REPO / "config.yaml", repository)
    for name in ("scripts", "yaml"):
        shutil.copytree(RECIPES / "cas" / name, recipe / name, ignore=shutil.ignore_patterns("__pycache__"))
    os.symlink(synthetic_data, repository / "corpora")
    # The copy of a model of the Hub, as `download` saves it
    copy = repository / "models" / "pretrained" / "Tiny-Org" / "Tiny-BERT"
    shutil.copytree(tiny_bert, copy)
    write_manifest_of_a_copy(copy, "Tiny-Org/Tiny-BERT", COMMIT)
    (repository / "models.yaml").write_text("Tiny: Tiny-Org/Tiny-BERT\n")

    completed = python_m("drbenchmark.train.cli", "--tasks", "cas-pos", "--models", "tiny", "--epochs", "1", "--offline", "true", repository=repository, cwd=tmp_path)
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-3000:]
    # Nothing is said of a copy that is whole
    assert "The copy of Tiny-Org/Tiny-BERT" not in completed.stdout + completed.stderr
    (results,) = (repository / "runs" / "cas-pos").glob("*.json")
    written = read_json(results)

    hyperparameters = written["hyperparameters"]
    assert (hyperparameters["model"], hyperparameters["hub_model_name"], hyperparameters["model_name"]) == (
        "Tiny-Org/Tiny-BERT", "Tiny-Org/Tiny-BERT", "models/pretrained/Tiny-Org/Tiny-BERT")
    manifest = read_json(synthetic_data / "cas" / "pos" / "corpus.json")
    assert written["sources"] == {
        "model": {"name": "Tiny-Org/Tiny-BERT", "revision": COMMIT},
        "corpus": {"corpus": "cas", "subset": "pos", "language": "fr", "source": {"type": "synthetic"}, "fingerprint": manifest["fingerprint"], "saved": manifest["saved"]},
    }
    # The model that the run kept says the same, and its card names the model of the Hub
    kept = repository / "models" / "fine_tuned" / "cas-pos" / results.stem
    assert read_json(kept / "drbenchmark.json")["sources"] == written["sources"]
    assert "base_model: Tiny-Org/Tiny-BERT" in (kept / "README.md").read_text().splitlines()

    # The same run with the name of the model, with the network: it is not computed again
    # The libraries cannot ask the Hub for anything, whatever the run is told
    without_the_hub = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    again = python_m("drbenchmark.train.cli", "--tasks", "cas-pos", "--models", "Tiny-Org/Tiny-BERT", "--epochs", "1", "--offline", "false", repository=repository, **without_the_hub)
    assert "INFO::1 run(s): 0 computed, 1 already computed, 0 failed" in again.stderr
    # The commands find the run by the short name of its model
    listed = python_m("drbenchmark.model.cli", "list", "--fine-tuned", "--model", "TINY", repository=repository)
    assert listed.returncode == 0 and listed.stdout.splitlines()[1].split()[:3] == ["cas-pos", "Tiny-Org/Tiny-BERT", "0"]

    # A copy that lost a file stops a run before it loads anything, with the network too: a copy is read whenever it is there
    (copy / "tokenizer.json").unlink()
    stopped = python_m("drbenchmark.train.cli", "--tasks", "cas-pos", "--models", "tiny", "--epochs", "1", "--seed", "1", "--offline", "false", repository=repository, **without_the_hub)
    assert stopped.returncode == 1 and "Traceback" not in stopped.stdout + stopped.stderr
    assert f"The copy of Tiny-Org/Tiny-BERT in {copy} is damaged: tokenizer.json is missing.\n`python -m drbenchmark.model.cli download Tiny-Org/Tiny-BERT` saves it again" in stopped.stdout + stopped.stderr
    assert len(list((repository / "runs" / "cas-pos").glob("*.json"))) == 1
