"""Tests of `python -m drbenchmark.model.cli download` with the library that talks to the HuggingFace Hub.

The command is the real one, in a process of its own, and `huggingface_hub` is the one that is
installed, with a cache of its own: only the Hub is replaced, by a double on this machine
(`fake_hub.py`). What a copy has is compared with what the double serves, byte for byte.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys

import pytest

import fake_hub
from helpers import copy_package, files_of, python_m, read_json

MODEL = "Tiny-Org/Tiny-MLM"
FIRST, SECOND = "1" * 40, "2" * 40
HUB = "on a machine that has access to the HuggingFace Hub"
# What a repository has next to its model, and no load of PyTorch reads: weights of other libraries, what a training left, code
NOT_READ = {
    "tf_model.h5": b"tensorflow" * 500, "onnx/model.onnx": b"onnx" * 2000, "optimizer.pt": b"state" * 1000, "rng_state_0.pth": b"state",
    "runs/events.out.tfevents.1671910582.host.1": b"log" * 10, "custom_generate/generate.py": b"raise SystemExit('the code of a repository is not run')\n",
}


@pytest.fixture
def hub(tmp_path):
    hub = fake_hub.Hub(tmp_path / "hub")
    yield hub
    hub.close()


@pytest.fixture
def repository(tmp_path):
    """A repository whose `models.yaml` has the model of the tests, under a short name."""
    repository = tmp_path / "repository"
    repository.mkdir()
    copy_package(repository)
    (repository / "models.yaml").write_text(f"Tiny: {MODEL}\n")
    return repository


@pytest.fixture
def environ(hub, tmp_path):
    """The variables of a process for which the Hub is the double, with a cache of its own and no token."""
    return {
        "HF_ENDPOINT": hub.url, "HF_HOME": str(tmp_path / "home"), "HF_HUB_CACHE": str(tmp_path / "home" / "hub"),
        "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_TOKEN": "", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0",
        # Nothing else than this machine is reached: a request to the real Hub would fail at once
        "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1,localhost",
        "https_proxy": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9", "no_proxy": "127.0.0.1,localhost",
    }


@pytest.fixture
def command(repository, environ):
    """Run the command of the models in the repository of the test: the process that ended."""
    def run(*arguments, **variables):
        return python_m("drbenchmark.model.cli", *arguments, repository=repository, timeout=120, **{**environ, **variables})

    return run


@pytest.fixture
def model(tiny_masked_lm):
    """The files of a model as the Hub has them: a tiny BERT with its head, and the files of its tokenizer."""
    return {name: tiny_masked_lm / name for name in sorted(os.listdir(tiny_masked_lm))}


def copy_in(repository, name=MODEL):
    return repository / "models" / "pretrained" / name


def downloaded(hub, repository=MODEL):
    """The files of a repository whose content was asked from the Hub since the last time."""
    return sorted({path.split("/resolve/")[1].split("/", 1)[1] for path in hub.asked("GET") if path.startswith(f"/{repository}/resolve/")})


def last_line(completed):
    assert "Traceback" not in completed.stderr, completed.stderr[-3000:]
    return completed.stderr.splitlines()[-1]


def tensors_of(directory):
    from transformers import AutoModelForMaskedLM

    loaded, said = AutoModelForMaskedLM.from_pretrained(directory, output_loading_info=True)
    return {name: tensor.clone() for name, tensor in loaded.state_dict().items()}, said


# ---------------------------------------------------------------------------------------------
# What a copy is
# ---------------------------------------------------------------------------------------------

@pytest.mark.e2e
def test_copy_is_the_files_that_the_hub_has(command, hub, repository, model, tmp_path):
    """File for file, at one commit: only what no load of PyTorch reads is neither downloaded nor copied."""
    files = {**model, "README.md": b"# A tiny model\n", "LICENSE.md": b"A licence\n", "sub/more.json": b"{}", "pytorch_model.bin": b"pickle" * 1000, **NOT_READ}
    hub.add(MODEL, FIRST, files)
    completed = command("download")
    assert completed.returncode == 0, completed.stderr[-3000:]

    copy = copy_in(repository)
    copied = sorted([*model, "README.md", "LICENSE.md", "sub/more.json"])
    assert sorted(files_of(copy)) == sorted(copied + ["model.json"])
    for name in copied:
        assert (copy / name).read_bytes() == (hub.path_of(MODEL, FIRST, name) and open(hub.path_of(MODEL, FIRST, name), "rb").read()), name
        # A file of its own, which another machine reads: the cache of the Hub gives links
        assert not (copy / name).is_symlink()
    manifest = read_json(copy / "model.json")
    assert (manifest["format"], manifest["name"], manifest["revision"]) == (1, MODEL, FIRST)
    assert sorted(manifest["files"]) == copied and manifest["files"]["config.json"]["size"] == (copy / "config.json").stat().st_size
    # The pickle is not read when the model has safetensors weights
    assert manifest["not_copied"] == sorted([*NOT_READ, "pytorch_model.bin"])

    # The Hub was asked once what the model is made of, with the sizes and the digests, then for the files that are copied and no other
    asked = hub.asked()
    assert [path for path in asked if path.startswith("/api/")] == [f"/api/models/{MODEL}?blobs=True"]
    hub.requests = [("GET", path) for path in asked]
    assert downloaded(hub) == copied
    assert f">> {MODEL} is saved in {copy}: the commit {FIRST}, {len(copied)} files" in completed.stderr

    # The copy does not need the cache: it is as it was saved without it
    shutil.rmtree(tmp_path / "home")
    verified = command("verify")
    assert verified.returncode == 0 and verified.stdout.splitlines() == [f"{MODEL}: as it was saved", "1 copy, 0 not as it was saved"]
    # What is saved is not asked from the Hub again
    again = command("download")
    assert again.returncode == 0 and f">> {MODEL} is saved in {copy}" in again.stderr and hub.asked() == []
    listed = command("list").stdout.splitlines()
    assert listed[1].split()[:5] == ["Tiny", MODEL, "yes", FIRST[:7], manifest["saved"]] and len(listed) == 2


@pytest.mark.e2e
def test_model_of_a_copy_has_its_head_and_nothing_more(command, hub, repository, model, tiny_masked_lm, tmp_path):
    """What the earlier copies lost: the head that predicts masked words. And what they added: a pooler drawn at random."""
    from safetensors import safe_open
    from transformers import AutoModel

    hub.add(MODEL, FIRST, model)
    assert command("download").returncode == 0
    copy = copy_in(repository)

    expected, _ = tensors_of(tiny_masked_lm)
    tensors, said = tensors_of(copy)
    assert said["missing_keys"] == [] and said["unexpected_keys"] == []
    assert sorted(tensors) == sorted(expected) and all((tensors[name] == expected[name]).all() for name in expected)
    with safe_open(str(copy / "model.safetensors"), "pt") as weights:
        names = sorted(weights.keys())
    assert any(name.startswith("cls.predictions.") for name in names) and not any("pooler" in name for name in names)

    # The copy of an earlier version, as `AutoModel` saved it: the test tells one from the other
    earlier = tmp_path / "earlier"
    AutoModel.from_pretrained(tiny_masked_lm).save_pretrained(earlier)
    _, said = tensors_of(earlier)
    assert any(name.startswith("cls.predictions.") for name in said["missing_keys"])
    with safe_open(str(earlier / "model.safetensors"), "pt") as weights:
        assert any("pooler" in name for name in weights.keys())


@pytest.mark.e2e
def test_tool_that_fills_masks_predicts_from_a_copy_what_the_model_predicts(command, hub, repository, model, tiny_masked_lm, tmp_path, environ):
    """`probe-biases-with-mask-filling --offline` reads the copy: its words are the ones of the model, not the ones of a head drawn at random."""
    hub.add(MODEL, FIRST, model)
    assert command("download").returncode == 0

    def words(*arguments):
        # The libraries of the tool cannot ask anything, neither from the double nor from the Hub: what it predicts is read from the copy
        completed = python_m("drbenchmark.tools.cli", "probe-biases-with-mask-filling", *arguments, repository=repository, cwd=tmp_path, timeout=300,
                             **{**environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        assert completed.returncode == 0, completed.stderr[-3000:]
        (predicted,) = {tuple(tuple(words) for words in of_models.values()) for of_models in [{kind: of_models[name] for kind, of_models in read_json(repository / "reports" / "bias.json").items()} for name in read_json(repository / "reports" / "bias.json")["gender"]]}
        return predicted, completed.stdout + completed.stderr

    of_the_model, _ = words("--models", tiny_masked_lm)
    of_the_copy, said = words("--offline")
    assert of_the_copy == of_the_model and len(of_the_copy) == 3 and all(len(kind) == 15 for kind in of_the_copy)
    # Every weight of the head was read: none was drawn
    assert "newly initialized" not in said and f">> {MODEL}" in said


@pytest.mark.e2e
def test_weights_that_are_a_pickle_are_copied_when_the_model_has_no_other(command, hub, repository, model, tiny_masked_lm, tmp_path):
    """As four models of the paper on the Hub: `from_pretrained` reads their pytorch_model.bin, with the network as from the copy."""
    from transformers import AutoModelForMaskedLM

    pickled = tmp_path / "pickled"
    AutoModelForMaskedLM.from_pretrained(tiny_masked_lm).save_pretrained(pickled, safe_serialization=False)
    files = {name: path for name, path in model.items() if name != "model.safetensors"}
    hub.add(MODEL, FIRST, {**files, "pytorch_model.bin": pickled / "pytorch_model.bin", "flax_model.msgpack": b"flax" * 1000})
    completed = command("download")
    assert completed.returncode == 0, completed.stderr[-3000:]

    copy = copy_in(repository)
    assert sorted(files_of(copy)) == sorted([*files, "pytorch_model.bin", "model.json"])
    assert (copy / "pytorch_model.bin").read_bytes() == (pickled / "pytorch_model.bin").read_bytes()
    assert read_json(copy / "model.json")["not_copied"] == ["flax_model.msgpack"]
    expected, _ = tensors_of(tiny_masked_lm)
    tensors, said = tensors_of(copy)
    assert said["missing_keys"] == [] and all((tensors[name] == expected[name]).all() for name in expected)


def test_revision_that_is_asked_is_the_one_that_is_saved(command, hub, repository, model):
    """A tag, a branch or a commit: the copy is the files of this commit, and says which one it is."""
    hub.add(MODEL, FIRST, {**model, "only_in_the_first.txt": b"first\n"}, refs=("v1.0",))
    hub.add(MODEL, SECOND, {**model, "vocab.txt": b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nother\n"})
    copy = copy_in(repository)

    assert command("download", "tiny", "--revision", "v1.0").returncode == 0
    assert read_json(copy / "model.json")["revision"] == FIRST and (copy / "only_in_the_first.txt").read_bytes() == b"first\n"
    assert f"/api/models/{MODEL}/revision/v1.0?blobs=True" in hub.asked()

    # The last commit of the main branch, once it is asked for: nothing of the copy that it replaces is left
    assert command("download").returncode == 0 and read_json(copy / "model.json")["revision"] == FIRST
    assert command("download", "--force").returncode == 0
    assert read_json(copy / "model.json")["revision"] == SECOND and not (copy / "only_in_the_first.txt").exists()
    assert (copy / "vocab.txt").read_bytes().endswith(b"other\n") and os.listdir(copy.parent) == ["Tiny-MLM"]
    assert command("verify").returncode == 0
    # A whole commit, as `info` prints it
    assert command("download", "tiny", "--revision", FIRST, "--force").returncode == 0 and read_json(copy / "model.json")["revision"] == FIRST


def test_name_in_another_case_is_the_model_of_the_file(command, hub, repository, model):
    """The Hub answers for a name whatever its case: typed in lower case, the model of `models.yaml` is saved under its name, not as a second model."""
    hub.add(MODEL, FIRST, model)
    completed = command("download", MODEL.lower())
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert os.listdir(repository / "models" / "pretrained") == ["Tiny-Org"] and os.listdir(repository / "models" / "pretrained" / "Tiny-Org") == ["Tiny-MLM"]
    assert read_json(copy_in(repository) / "model.json")["name"] == MODEL
    assert command("list").stdout.splitlines()[1:] == [command("list").stdout.splitlines()[1]] and command("list").stdout.splitlines()[1].split()[:3] == ["Tiny", MODEL, "yes"]
    # It is saved: the same name, in any case, is not downloaded again
    hub.asked()
    assert command("download", MODEL.upper()).returncode == 0 and hub.asked() == []


def test_copy_keeps_the_name_that_was_asked(command, hub, repository, model):
    """The Hub answers a repository that was renamed under its new name: the copy is where the model of `models.yaml` is looked for."""
    hub.add(MODEL, FIRST, model)
    hub.renamed[MODEL] = "New-Org/New-Name"
    assert command("download").returncode == 0
    assert read_json(copy_in(repository) / "model.json")["name"] == MODEL and os.listdir(repository / "models" / "pretrained") == ["Tiny-Org"]
    assert command("list").stdout.splitlines()[1].split()[:3] == ["Tiny", MODEL, "yes"]


def test_damaged_copy_is_saved_again_as_the_commit_that_it_was(command, hub, repository, model):
    """A copy of another revision than the last one that lost a file: `download`, which a run gives for it, saves the same commit again."""
    hub.add(MODEL, FIRST, model, refs=("v1.0",))
    hub.add(MODEL, SECOND, {**model, "README.md": b"# Another commit\n"})
    copy = copy_in(repository)
    assert command("download", "tiny", "--revision", "v1.0").returncode == 0 and read_json(copy / "model.json")["revision"] == FIRST

    (copy / "model.safetensors").write_bytes((copy / "model.safetensors").read_bytes()[:4096])
    assert command("list").stdout.splitlines()[1].split()[:4] == ["Tiny", MODEL, "damaged", FIRST[:7]]
    completed = command("download")
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert f": it is saved again, as the commit that it was, {FIRST}" in completed.stderr
    assert read_json(copy / "model.json")["revision"] == FIRST and command("verify").returncode == 0
    # A copy that is whole is only replaced when it is asked, by the last commit: as a damaged one with `--force`
    (copy / "model.safetensors").write_bytes(b"cut")
    assert command("download", "--force").returncode == 0 and read_json(copy / "model.json")["revision"] == SECOND


def test_command_that_is_given_for_a_damaged_copy_that_is_elsewhere_saves_its_commit(command, hub, repository, model, tmp_path):
    """A copy of another revision than the last one, carried somewhere else and given by its path, lost a file: the command of the message, as it is printed, saves its commit.

    With or without a copy of the model in its place: a copy that is there, of another commit, is not replaced without `--force`, which the message then has.
    """
    hub.add(MODEL, FIRST, model, refs=("v1.0",))
    hub.add(MODEL, SECOND, {**model, "README.md": b"# Another commit\n"})
    copy, elsewhere = copy_in(repository), tmp_path / "shared" / "Tiny-MLM"
    assert command("download", "tiny", "--revision", "v1.0").returncode == 0
    elsewhere.parent.mkdir()
    shutil.move(copy, elsewhere)
    (elsewhere / "tokenizer.json").unlink()
    where = f"damaged: tokenizer.json is missing. `download` saves the copy of {MODEL} in {copy}, not in this directory: carry the copy again from where it was saved, or "

    def followed():
        """The line of `info` for the copy that is elsewhere, once the command that it gives is run as it is printed."""
        said = command("info", elsewhere).stdout.splitlines()[2]
        assert command(*said.split("`")[3].split()[3:]).returncode == 0
        return said

    # The model has no copy in its place: the command saves one
    saves = where + f"save one with `python -m drbenchmark.model.cli download {MODEL} --revision {FIRST}`, {HUB}, and give the model by its name."
    said = followed()
    assert read_json(copy / "model.json")["revision"] == FIRST and command("verify", "tiny").returncode == 0
    assert said == saves

    # The model has a copy of the last commit in its place: a model that is saved is not downloaded again without `--force`, whatever `--revision` asks for
    assert command("download", "tiny", "--force").returncode == 0 and read_json(copy / "model.json")["revision"] == SECOND
    said = followed()
    assert read_json(copy / "model.json")["revision"] == FIRST and command("verify", "tiny").returncode == 0
    assert said == where + (f"give the model by its name. Its copy there is another commit, {SECOND}: "
                            f"`python -m drbenchmark.model.cli download {MODEL} --revision {FIRST} --force` replaces it by the commit of this copy, {HUB}.")
    # The copy that the model has there is now this commit: the command says that the model is saved, and asks nothing from the Hub
    hub.asked()
    assert followed() == saves and read_json(copy / "model.json")["revision"] == FIRST and hub.asked() == []


def test_copy_that_is_carried_without_its_dot_files_is_whole(command, hub, repository, model, tmp_path):
    """Every repository of the Hub has a .gitattributes, which no load reads: `cp -r <copy>/* <there>/` does not carry a file whose name begins with a dot."""
    hub.add(MODEL, FIRST, {**model, ".gitattributes": b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n", "runs/.gitkeep": b"", ".mdl": b"of another hub\n",
                           "README.md": b"# A model\n"})
    assert command("download").returncode == 0
    copy, there = copy_in(repository), tmp_path / "there"
    assert read_json(copy / "model.json")["not_copied"] == [".gitattributes", ".mdl", "runs/.gitkeep"]
    there.mkdir()
    # The paths as a shell reads them whatever their characters: the `*` is its own
    subprocess.run(f"cp -r {shlex.quote(str(copy))}/* {shlex.quote(str(there))}/", shell=True, check=True, executable="/bin/sh")
    shutil.rmtree(copy)
    shutil.move(there, copy)
    assert command("list").stdout.splitlines()[1].split()[:3] == ["Tiny", MODEL, "yes"]
    assert command("verify").returncode == 0


def test_damaged_copy_whose_commit_is_not_on_the_hub_any_more(command, hub, repository, model, tmp_path):
    """The history of a repository may be rewritten: `download`, which a run gives for a damaged copy, then says how to save the last commit instead."""
    hub.add(MODEL, FIRST, model)
    copy = copy_in(repository)
    assert command("download").returncode == 0 and read_json(copy / "model.json")["revision"] == FIRST
    (copy / "tokenizer.json").unlink()
    # The repository has another commit, and nothing is left of the first one: neither on the Hub, nor in the cache of this machine
    shutil.rmtree(os.path.dirname(hub.path_of(MODEL, FIRST, "config.json")))
    hub.add(MODEL, SECOND, {**model, "README.md": b"# Another commit\n"})
    shutil.rmtree(tmp_path / "home")
    completed = command("download")
    assert completed.returncode == 1 and last_line(completed) == (
        f"{MODEL} has no revision {FIRST}: a revision is a branch, a tag or a whole commit of https://huggingface.co/{MODEL}. "
        f"It is the commit of the damaged copy: `python -m drbenchmark.model.cli download {MODEL} --force` saves the last commit of the main branch instead.")
    assert read_json(copy / "model.json")["revision"] == FIRST and command("list").stdout.splitlines()[1].split()[2] == "damaged"
    # The command that it gives, as it is printed
    assert command(*last_line(completed).split("`")[1].split()[3:]).returncode == 0
    assert read_json(copy / "model.json")["revision"] == SECOND and command("verify").returncode == 0


def test_damaged_copy_whose_manifest_names_no_commit_is_saved_again(command, hub, repository, model):
    """A manifest that somebody wrote, with a number where the commit is: the library is not asked for it, and the copy that lost a file is saved again."""
    hub.add(MODEL, FIRST, model)
    copy = copy_in(repository)
    assert command("download").returncode == 0
    (copy / "model.json").write_text(json.dumps({**read_json(copy / "model.json"), "revision": 1234567}))
    (copy / "tokenizer.json").unlink()
    completed = command("download")
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert read_json(copy / "model.json")["revision"] == FIRST and command("verify").returncode == 0


def test_copy_that_is_a_link_stays_one(command, hub, repository, model, tmp_path):
    """The copy was moved to another disk, with a link in its place: `download --force` saves the new one there, and leaves nothing next to the link."""
    hub.add(MODEL, FIRST, model)
    assert command("download").returncode == 0
    copy, elsewhere = copy_in(repository), tmp_path / "other_disk" / "Tiny-MLM"
    elsewhere.parent.mkdir()
    shutil.move(copy, elsewhere)
    copy.symlink_to(elsewhere)
    assert command("list").stdout.splitlines()[1].split()[:3] == ["Tiny", MODEL, "yes"]

    hub.add(MODEL, SECOND, {**model, "more.txt": b"more\n"})
    completed = command("download", "--force")
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert copy.is_symlink() and read_json(elsewhere / "model.json")["revision"] == SECOND
    assert os.listdir(copy.parent) == ["Tiny-MLM"] and os.listdir(elsewhere.parent) == ["Tiny-MLM"]
    assert command("verify").returncode == 0

    # The directory of the other disk is not there any more: the copy is saved there again, as many times as it is asked
    shutil.rmtree(elsewhere)
    for _ in range(2):
        completed = command("download", "--force")
        assert completed.returncode == 0, last_line(completed)
        assert copy.is_symlink() and os.listdir(copy.parent) == ["Tiny-MLM"] and read_json(elsewhere / "model.json")["revision"] == SECOND
    # `remove` does not follow the link
    completed = command("remove", "tiny", "--yes")
    assert completed.returncode == 1 and last_line(completed).startswith(f"{copy} is a link, to ") and (elsewhere / "model.json").is_file()


def test_file_named_as_the_manifest_in_another_case_does_not_damage_the_copy(command, hub, repository, model):
    """On a disk that does not tell upper and lower case apart, the manifest would be written in it: the file is not copied, on any disk."""
    hub.add(MODEL, FIRST, {**model, "Model.json": b'{"what": "a file of the authors of the model"}\n'})
    assert command("download").returncode == 0
    assert command("verify").returncode == 0 and command("list").stdout.splitlines()[1].split()[:3] == ["Tiny", MODEL, "yes"]
    assert read_json(copy_in(repository) / "model.json")["not_copied"] == ["Model.json"]


def test_directory_that_is_not_a_copy_is_only_replaced_when_it_is_asked(command, hub, repository, model):
    """Files that somebody put where the copy would be: `download` leaves them and says how to replace them."""
    hub.add(MODEL, FIRST, model)
    mine = copy_in(repository)
    mine.mkdir(parents=True)
    (mine / "NOTES.txt").write_text("my notes\n")
    completed = command("download")
    assert completed.returncode == 1 and (mine / "NOTES.txt").read_text() == "my notes\n"
    assert last_line(completed) == (f"{mine} is not the copy of a model, it has neither config.json nor model.json, and it is not empty: "
                                    f"`python -m drbenchmark.model.cli download {MODEL} --force` replaces this directory, and what it has, by the copy of {MODEL}.")
    assert command("download", MODEL, "--force").returncode == 0
    assert not (mine / "NOTES.txt").exists() and command("verify").returncode == 0


def test_file_that_is_where_a_copy_would_be_is_only_replaced_when_it_is_asked(command, hub, repository, model):
    """A file that somebody put where the copy would be, as an archive of the model: `download` leaves it and says how to replace it."""
    hub.add(MODEL, FIRST, model)
    mine = copy_in(repository)
    mine.parent.mkdir(parents=True)
    mine.write_text("my archive\n")
    completed = command("download")
    assert completed.returncode == 1 and mine.read_text() == "my archive\n"
    assert last_line(completed) == (f"{mine} is a file, not the copy of a model: "
                                    f"`python -m drbenchmark.model.cli download {MODEL} --force` replaces it by the copy of {MODEL}.")
    assert command("download", MODEL, "--force").returncode == 0
    assert mine.is_dir() and os.listdir(mine.parent) == ["Tiny-MLM"] and command("verify").returncode == 0


# ---------------------------------------------------------------------------------------------
# What is not saved
# ---------------------------------------------------------------------------------------------

def test_download_that_fails_leaves_the_copy_that_was_there(command, hub, repository, model, environ):
    """The Hub stops answering once it has said what the model is made of: nothing is saved, and nothing replaced."""
    hub.add(MODEL, FIRST, model)
    assert command("download").returncode == 0
    copy = copy_in(repository)
    before = files_of(copy)

    hub.add(MODEL, SECOND, {**model, "vocab.txt": b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nother\n", "more.txt": b"more\n"})
    # The cache already has a file of the new commit, as after a tokenizer was loaded: not the weights. It is not taken for the model
    code = f"from huggingface_hub import hf_hub_download; hf_hub_download({MODEL!r}, 'config.json', revision={SECOND!r})"
    assert subprocess.run([sys.executable, "-c", code], env={**os.environ, **environ}, capture_output=True, text=True, timeout=120).returncode == 0
    hub.asked()
    # As a Hub that answers that it is asked too much: the library does not ask again
    hub.down_from, hub.down_status = len(hub.requests) + 2, 429

    completed = command("download", "--force")
    assert completed.returncode == 1
    assert last_line(completed).startswith(f"{MODEL} was not downloaded from the HuggingFace Hub: ") and last_line(completed).endswith(f" A model is downloaded {HUB}.")
    assert "429 Client Error" in last_line(completed)
    assert files_of(copy) == before and os.listdir(copy.parent) == ["Tiny-MLM"]
    assert command("verify").returncode == 0

    # Once the Hub answers again, the same command saves the new commit: what was downloaded is in the cache
    hub.down_from = None
    assert command("download", "--force").returncode == 0
    assert read_json(copy / "model.json")["revision"] == SECOND and (copy / "more.txt").read_bytes() == b"more\n"
    assert "config.json" not in downloaded(hub)


# A file whose name Git gives, and the weights, a file of Git LFS whose SHA-256 the Hub gives
@pytest.mark.parametrize("name", ["tokenizer_config.json", "model.safetensors"])
def test_file_that_is_not_the_one_of_the_hub_is_not_saved(name, command, hub, repository, model):
    """Bytes that were changed on their way, in the same number: the library does not see it, the digest of the file does."""
    assert name in model
    hub.add(MODEL, FIRST, model)
    hub.garbled.add(name)
    completed = command("download")
    assert completed.returncode == 1
    assert last_line(completed).startswith(f"{name} of {MODEL} was downloaded twice, and is not the file that the HuggingFace Hub describes at the commit {FIRST}: ")
    assert not (repository / "models" / "pretrained" / "Tiny-Org").exists() or os.listdir(repository / "models" / "pretrained" / "Tiny-Org") == []
    assert f">> {name} is not the file of {MODEL} at the commit {FIRST}: " in completed.stderr

    # The file of the cache is the damaged one: it is downloaded again, and the copy is the model
    hub.garbled.clear()
    hub.asked()
    completed = command("download")
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert downloaded(hub) == [name] and ". It is downloaded again" in completed.stderr
    assert (copy_in(repository) / name).read_bytes() == model[name].read_bytes() and command("verify").returncode == 0


@pytest.mark.parametrize("arguments, variables, expected", [
    (["download", "Tiny-Org/Unknown"], {},
     "Tiny-Org/Unknown is not a model of the HuggingFace Hub, or it is a private one: check its name on https://huggingface.co/Tiny-Org/Unknown, or log in with `huggingface-cli login`."),
    (["download", "tiny", "--revision", "v9"], {}, f"{MODEL} has no revision v9: a revision is a branch, a tag or a whole commit of https://huggingface.co/{MODEL}."),
    (["download", "Gated-Org/Gated"], {}, "Gated-Org/Gated is a model whose access is asked for: ask for it on https://huggingface.co/Gated-Org/Gated, then log in with `huggingface-cli login`."),
    (["download", "one/two/three"], {}, "one/two/three is neither a directory of this machine, nor the name of a model of the HuggingFace Hub, `<organisation>/<model>`."),
    (["download"], {"HF_HUB_OFFLINE": "1"}, f"{MODEL} was not downloaded: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE forbids the network in this shell. Unset it, {HUB}."),
    (["download"], {"TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": ""}, f"{MODEL} was not downloaded: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE forbids the network in this shell. Unset it, {HUB}."),
    (["download", "Tiny-Org/No-Weights"], {},
     f"Tiny-Org/No-Weights has no weights that PyTorch loads at the commit {FIRST}, neither model.safetensors nor pytorch_model.bin: only tf_model.h5. Nothing was saved."),
])
def test_what_stops_a_download_is_said(arguments, variables, expected, command, hub, repository, model):
    """In a sentence, as the last line of a command that fails: nothing is written where the copies are."""
    hub.add(MODEL, FIRST, model)
    hub.add("Gated-Org/Gated", FIRST, model)
    hub.gated.add("Gated-Org/Gated")
    hub.add("Tiny-Org/No-Weights", FIRST, {"config.json": model["config.json"], "tf_model.h5": b"tensorflow"})
    completed = command(*arguments, **variables)
    assert completed.returncode == 1 and last_line(completed) == expected
    assert not (repository / "models").exists() or files_of(repository / "models") == {}
    assert downloaded(hub) == []


def test_other_models_are_saved_when_one_cannot_be(command, hub, repository, model):
    hub.add(MODEL, FIRST, model)
    (repository / "models.yaml").write_text(f"Unknown: Tiny-Org/Unknown\nTiny: {MODEL}\n")
    completed = command("download")
    assert completed.returncode == 1 and last_line(completed) == "1 of the 2 models were not saved: Tiny-Org/Unknown"
    assert ">> Tiny-Org/Unknown is not a model of the HuggingFace Hub, or it is a private one: " in completed.stderr
    assert command("verify").stdout.splitlines() == [f"{MODEL}: as it was saved", "1 copy, 0 not as it was saved"]
