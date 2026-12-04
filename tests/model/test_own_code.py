"""Tests of a model that has the code of its own classes, from the command that trains to the one that predicts.

EuroBERT, before transformers 5, is such a model: its repository has the code of its classes,
and loading it executes this code. The commands are the real ones, in a small copy of the
repository; the model is a tiny one, whose code gives the classes of BERT other names. The
library copies the code that it executes in a directory of its own, which says here whether
something was executed.
"""

import os
import shutil

import pytest

import conftest
from helpers import RECIPES, REPO, copy_package, python_m, read_json, write_manifest_of_a_copy

MODEL = "Tiny-Org/Tiny-Own"
HUB = "on a machine that has access to the HuggingFace Hub"


@pytest.fixture
def repository(tmp_path, synthetic_data):
    """A small copy of the repository, with the copy of the model and the synthetic corpus of the tasks of CAS."""
    repository = tmp_path / "repository"
    recipe = repository / "recipes" / "fr" / "cas"
    recipe.mkdir(parents=True)
    copy_package(repository)
    for name in ("scripts", "yaml"):
        shutil.copytree(RECIPES / "cas" / name, recipe / name, ignore=shutil.ignore_patterns("__pycache__"))
    os.symlink(synthetic_data, repository / "corpora")
    copy = repository / "models" / "pretrained" / "Tiny-Org" / "Tiny-Own"
    copy.parent.mkdir(parents=True)
    conftest.build_tiny_with_its_code(copy)
    write_manifest_of_a_copy(copy, MODEL)
    return repository


def configure(repository, *models):
    """Write the `config.yaml` of the repository, with the models whose own code may be executed."""
    written = (REPO / "config.yaml").read_text()
    listed = "trust_remote_code:\n" + "".join(f"  - {model}\n" for model in models) if models else ""
    (repository / "config.yaml").write_text(written[:written.index("trust_remote_code:")] + listed)


@pytest.mark.e2e
def test_code_of_a_model_is_only_executed_when_the_model_is_named(repository, tmp_path):
    """A run, the model that it keeps, a prediction and the tool that fills masks: with the model named in `config.yaml`, and without."""
    copy = repository / "models" / "pretrained" / "Tiny-Org" / "Tiny-Own"
    # Where the library copies the code that it executes
    executed = tmp_path / "executed"

    def command(module, *arguments):
        return python_m(module, *arguments, repository=repository, HF_MODULES_CACHE=str(executed))

    def train(*options):
        return command("drbenchmark.train.cli", "--tasks", "cas-pos", "--models", MODEL, "--epochs", "1", *options)

    # Not named: the run stops with what to do. Nothing was executed, and the library did not ask
    configure(repository)
    stopped = train()
    assert stopped.returncode == 1 and "Traceback" not in stopped.stderr and "Do you wish to run the custom code" not in stopped.stdout + stopped.stderr
    assert (f"The model {MODEL} has the code of its own classes, configuration_tiny_own.py and modeling_tiny_own.py in {copy}: "
            "they are not classes of transformers, and loading the model executes this code.") in stopped.stderr
    assert f"The code of a model is only executed when {repository / 'config.yaml'} names the model." in stopped.stderr
    assert "1 run(s): 0 computed, 0 already computed, 1 failed" in stopped.stderr and not executed.exists()

    # Named: the run is computed with the code of the copy, and the model that it keeps has this code
    configure(repository, MODEL)
    computed = train()
    assert computed.returncode == 0, (computed.stdout + computed.stderr)[-3000:]
    assert "1 run(s): 1 computed, 0 already computed, 0 failed" in computed.stderr
    assert sorted(path.name for path in executed.rglob("*_tiny_own.py")) == ["configuration_tiny_own.py", "modeling_tiny_own.py"]
    [results] = (repository / "runs" / "cas-pos").glob("*.json")
    kept = repository / "models" / "fine_tuned" / "cas-pos" / results.stem
    assert {"configuration_tiny_own.py", "modeling_tiny_own.py", "config.json", "drbenchmark.json"} <= {path.name for path in kept.iterdir()}
    assert read_json(kept / "config.json")["auto_map"]["AutoModelForTokenClassification"] == "modeling_tiny_own.TinyOwnForTokenClassification"
    assert (kept / "modeling_tiny_own.py").read_text() == conftest.CODE_OF_ITS_OWN["modeling_tiny_own.py"]

    # The command that predicts loads the model that was kept, with its code
    predicted = command("drbenchmark.predict.cli", "--task", "cas-pos", "--model", MODEL, "le patient présente une toux")
    assert predicted.returncode == 0, predicted.stderr[-3000:]
    assert [word.rsplit("/", 1)[0] for word in predicted.stdout.split()] == ["le", "patient", "présente", "une", "toux"]
    assert f"Model: {MODEL} fine-tuned on cas-pos, seed 0" in predicted.stderr
    # The tool that fills masks loads the model too: the files of this one have no weights that predict masked words
    filled = command("drbenchmark.tools.cli", "probe-biases-with-mask-filling", "--models", MODEL, "--offline")
    assert filled.returncode == 1 and "Traceback" not in filled.stderr
    assert "left out: its files do not have the weights that predict masked words" in filled.stdout

    # The model is not named any more: neither the model that was kept nor the copy is loaded
    configure(repository, "Another-Org/Model")
    for stopped in (command("drbenchmark.predict.cli", "--task", "cas-pos", "--model", MODEL, "le patient"),
                    command("drbenchmark.tools.cli", "probe-biases-with-mask-filling", "--models", MODEL, "--offline")):
        assert stopped.returncode == 1 and "Traceback" not in stopped.stderr
        assert f"The model {MODEL} has the code of its own classes, " in stopped.stderr and "Do you wish to run the custom code" not in stopped.stdout + stopped.stderr
    assert f"configuration_tiny_own.py and modeling_tiny_own.py in {kept}: " in command(
        "drbenchmark.predict.cli", "--task", "cas-pos", "--model", MODEL, "le patient").stderr

    # Named again, with code in the copy that is not the one that was saved: a run of another seed stops
    configure(repository, MODEL)
    code = (copy / "modeling_tiny_own.py").read_text()
    (copy / "modeling_tiny_own.py").write_text(code.replace("under other names", "under OTHER names"))
    stopped = train("--seed", "1")
    assert stopped.returncode == 1 and "Traceback" not in stopped.stderr
    assert (f"The code of the copy of {MODEL} in {copy} is not the one that was saved: modeling_tiny_own.py changed. A run does not execute it.") in stopped.stderr
    assert f"`python -m drbenchmark.model.cli download {MODEL} --force --revision {'0123456789abcdef' * 2}01234567` saves it again, {HUB}." in stopped.stderr
    # The command that verifies the copies says the same of this file
    verified = command("drbenchmark.model.cli", "verify", MODEL)
    assert verified.returncode == 1 and "modeling_tiny_own.py" in verified.stdout


def test_model_that_was_kept_with_its_code_is_not_loaded_without_being_named(tmp_path, monkeypatch):
    """The command that predicts says so before it loads anything: the library would ask whether to execute the code."""
    from drbenchmark import paths
    from drbenchmark.predict import predictor

    kept = tmp_path / "kept"
    conftest.build_tiny_with_its_code(kept)
    config = tmp_path / "config.yaml"
    config.write_text("offline: True\n")
    monkeypatch.setattr(paths, "CONFIG_FILE", str(config))
    for name, named in ((MODEL, MODEL), (None, kept)):
        with pytest.raises(predictor.PredictError) as error:
            predictor.Predictor(None, str(kept), model_name=name)
        assert str(error.value) == (
            f"The model {named} has the code of its own classes, configuration_tiny_own.py and modeling_tiny_own.py in {kept}: "
            "they are not classes of transformers, and loading the model executes this code.\n"
            f"The code of a model is only executed when {config} names the model. Read these files, then add the model there:\n\n"
            f"trust_remote_code:\n  - {named}"
        )
