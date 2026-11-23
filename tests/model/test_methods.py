"""Tests of `drbenchmark.model.methods`: what a run does with its model, which is the one entry of the runs.

Nothing is trained here: the runs of the tasks, which go through this entry, are in `tests/train/`.
"""

import argparse

import pytest

from drbenchmark import paths
from drbenchmark.model import encoders, methods
from drbenchmark.task import base, sequence_classification
from drbenchmark.train import arguments as script_arguments


@pytest.fixture
def models(tmp_path, monkeypatch):
    """A file of the models that has an encoder and a decoder."""
    path = tmp_path / "models.yaml"
    path.write_text("encoders:\n  First: first/model\ndecoders:\n  Writer: writer/model\n")
    monkeypatch.setattr(paths, "MODELS_FILE", str(path))
    return path


def test_methods_are_the_ones_of_an_architecture():
    """An encoder is fine-tuned with all its weights: the first method of an architecture is the one of a run that names none."""
    assert methods.FULL_FINETUNING == "full_finetuning"
    assert methods.METHODS == {"encoder": ("full_finetuning",), "decoder": ()}
    assert (methods.a("encoder"), methods.a("decoder")) == ("an encoder", "a decoder")


def test_method_of_a_run_is_one_of_the_architecture_of_its_model(models):
    assert methods.method_of("first/model") == methods.method_of("first/model", "full_finetuning") == "full_finetuning"
    # A model that the file does not have is an encoder
    assert methods.method_of("another/model") == "full_finetuning"
    with pytest.raises(methods.NoMethod) as error:
        methods.method_of("first/model", "zero_shot")
    assert str(error.value) == "`zero_shot` is not a method of first/model, which is an encoder: the methods of an encoder are full_finetuning."
    assert isinstance(error.value, ValueError)
    # Nothing runs a decoder: with or without a method
    for method in (None, "full_finetuning", "zero_shot"):
        with pytest.raises(methods.NoMethod) as error:
            methods.method_of("writer/model", method)
        assert str(error.value) == "writer/model is a decoder: a run has no method for a decoder."


def task():
    return sequence_classification.Task(dataset="Some/Dataset", build_text=lambda example, tokenizer: example["text"], inputs={"text": "text"})


def test_run_of_a_task_is_done_by_what_its_method_names(models, monkeypatch):
    """One entry for every run: the fine-tuning of the kind of the task, for an encoder, is given the task and the arguments that the entry read."""
    from drbenchmark.model.encoders import sequence_classification as module

    asked = task()
    args = argparse.Namespace(model="first/model", method="full_finetuning")
    read, called = [], []
    monkeypatch.setattr(script_arguments, "arguments_of_the_run", lambda: read.append(True) or args)
    monkeypatch.setattr(module, "fine_tune", lambda *arguments: called.append(arguments))
    methods.run(asked)
    assert called == [(asked, args)] and read == [True]
    # The script of a task starts its run by this entry
    asked.train()
    assert called == [(asked, args)] * 2 and read == [True, True]

    # What the arguments of a run refuse is not done: neither a method that is not one of the model, nor a model that has none
    for model, method, said in (("first/model", "zero_shot", "an encoder"), ("writer/model", "full_finetuning", "a decoder")):
        args.model, args.method = model, method
        with pytest.raises(methods.NoMethod) as error:
            methods.run(asked)
        assert str(error.value) == f"`{method}` is not a method of {model}, which is {said}."
    assert len(called) == 2


def test_task_of_no_kind_says_what_it_lacks_when_it_is_run(models, monkeypatch):
    class Unnamed(base.Task):
        pass

    monkeypatch.setattr(script_arguments, "arguments_of_the_run", lambda: argparse.Namespace(model="first/model", method="full_finetuning"))
    with pytest.raises(NotImplementedError) as error:
        Unnamed().train()
    assert str(error.value) == "Unnamed does not name what an encoder does for it: `encoder`, a module of `drbenchmark.model.encoders`"
    with pytest.raises(NotImplementedError):
        encoders.of(Unnamed())
