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
    """An encoder is fine-tuned with all its weights, and a decoder answers without being trained: the first method of an architecture is the one of a run that names none."""
    assert (methods.FULL_FINETUNING, methods.ZERO_SHOT) == ("full_finetuning", "zero_shot")
    assert methods.METHODS == {"encoder": ("full_finetuning",), "decoder": ("zero_shot",)}
    assert methods.WITHOUT_TRAINING == ("zero_shot",)
    assert (methods.a("encoder"), methods.a("decoder")) == ("an encoder", "a decoder")
    # What a task names for the models of each architecture
    assert methods.OF_THE_TASK == {"encoder": "encoder", "decoder": "decoder"} and all(hasattr(base.Task, name) for name in methods.OF_THE_TASK.values())


def test_method_of_a_run_is_one_of_the_architecture_of_its_model(models):
    assert methods.method_of("first/model") == methods.method_of("first/model", "full_finetuning") == "full_finetuning"
    # A model that the file does not have is an encoder
    assert methods.method_of("another/model") == "full_finetuning"
    with pytest.raises(methods.NoMethod) as error:
        methods.method_of("first/model", "zero_shot")
    assert str(error.value) == "`zero_shot` is not a method of first/model, which is an encoder: the methods of an encoder are full_finetuning."
    assert isinstance(error.value, ValueError)
    # A decoder answers without being trained
    assert methods.method_of("writer/model") == methods.method_of("Writer", "zero_shot") == "zero_shot"
    with pytest.raises(methods.NoMethod) as error:
        methods.method_of("writer/model", "full_finetuning")
    assert str(error.value) == "`full_finetuning` is not a method of writer/model, which is a decoder: the methods of a decoder are zero_shot."


def test_architecture_of_a_model_is_the_one_of_the_file_or_the_one_that_is_given(models):
    """A model has the architecture of its part of the file. One that the file does not have is an encoder, unless the run says that it is a decoder."""
    assert [methods.architecture_for(name) for name in ("first/model", "First", "writer/model", "WRITER", "another/model", "/a/directory")] == [
        "encoder", "encoder", "decoder", "decoder", "encoder", "encoder"]
    assert methods.architecture_for("another/model", "decoder") == "decoder" and methods.architecture_for("another/model", "encoder") == "encoder"
    assert methods.architecture_for("first/model", "encoder") == "encoder" and methods.architecture_for("writer/model", "decoder") == "decoder"
    assert methods.method_of("another/model", None, "decoder") == "zero_shot" and methods.method_of("another/model", "full_finetuning", "encoder") == "full_finetuning"
    # What the file says of a model is not said otherwise
    for model, asked, said in (("first/model", "decoder", "first/model is an encoder: it is in the part `encoders:` of models.yaml, and cannot be a decoder."),
                               ("Writer", "encoder", "Writer is a decoder: it is in the part `decoders:` of models.yaml, and cannot be an encoder.")):
        with pytest.raises(methods.NoMethod) as error:
            methods.architecture_for(model, asked)
        assert str(error.value) == said
    with pytest.raises(methods.NoMethod) as error:
        methods.architecture_for("another/model", "seq2seq")
    assert str(error.value) == "`seq2seq` is not an architecture: a model is an encoder or a decoder."
    with pytest.raises(methods.NoMethod) as error:
        methods.method_of("another/model", "full_finetuning", "decoder")
    assert str(error.value) == "`full_finetuning` is not a method of another/model, which is a decoder: the methods of a decoder are zero_shot."
    # Without the file, a model is what the run says
    models.unlink()
    assert methods.architecture_for("writer/model") == "encoder" and methods.architecture_for("writer/model", "decoder") == "decoder"


def task():
    return sequence_classification.Task(dataset="Some/Dataset", build_text=lambda example, tokenizer: example["text"], inputs={"text": "text"})


def test_run_of_a_task_is_done_by_what_its_method_names(models, monkeypatch):
    """One entry for every run: the fine-tuning of the kind of the task, for an encoder, is given the task and the arguments that the entry read."""
    from drbenchmark.model.encoders import sequence_classification as module

    asked = task()
    args = argparse.Namespace(task="mine-cls", model="first/model", architecture="encoder", method="full_finetuning")
    read, called = [], []
    monkeypatch.setattr(script_arguments, "arguments_of_the_run", lambda: read.append(True) or args)
    monkeypatch.setattr(module, "fine_tune", lambda *arguments: called.append(arguments))
    methods.run(asked)
    assert called == [(asked, args)] and read == [True]
    # The script of a task starts its run by this entry
    asked.train()
    assert called == [(asked, args)] * 2 and read == [True, True]

    # What the arguments of a run refuse is not done: a method that is not one of the architecture of the model
    for model, architecture, method, said in (("first/model", "encoder", "zero_shot", "an encoder"), ("writer/model", "decoder", "full_finetuning", "a decoder")):
        args.model, args.architecture, args.method = model, architecture, method
        with pytest.raises(methods.NoMethod) as error:
            methods.run(asked)
        assert str(error.value) == f"`{method}` is not a method of {model}, which is {said}."
    assert len(called) == 2


def test_run_of_a_decoder_is_the_one_of_its_method(models, monkeypatch):
    """A decoder that is not trained answers the examples of the test set: the run is given the task and the arguments that the entry read."""
    from drbenchmark.model.decoders import in_context

    asked = task()
    args = argparse.Namespace(task="mine-cls", model="writer/model", architecture="decoder", method="zero_shot")
    called = []
    monkeypatch.setattr(script_arguments, "arguments_of_the_run", lambda: args)
    monkeypatch.setattr(in_context, "zero_shot", lambda *arguments: called.append(arguments))
    asked.train()
    assert called == [(asked, args)]


def test_task_that_has_nothing_for_an_architecture_stops_its_script(models, monkeypatch):
    """A task names what the models of an architecture do for it: a run of another architecture says that the task has nothing for its model."""
    class OfEncoders(sequence_classification.Task):
        decoder = None

    class OfDecoders(sequence_classification.Task):
        encoder = None

    for kind, architecture, method in ((OfEncoders, "decoder", "zero_shot"), (OfDecoders, "encoder", "full_finetuning")):
        args = argparse.Namespace(task="mine-cls", model="some/model", architecture=architecture, method=method)
        monkeypatch.setattr(script_arguments, "arguments_of_the_run", lambda args=args: args)
        with pytest.raises(SystemExit) as error:
            kind(dataset="Some/Dataset", build_text=None, inputs={"text": "text"}).train()
        assert str(error.value) == (
            f"mine-cls has nothing for {methods.a(architecture)} to do: its task, {kind.__name__}, names no module of "
            f"`drbenchmark.model.{architecture}s` (`{architecture}`).")


def test_task_of_no_kind_says_what_it_lacks_when_it_is_run(models, monkeypatch):
    class Unnamed(base.Task):
        pass

    monkeypatch.setattr(
        script_arguments, "arguments_of_the_run", lambda: argparse.Namespace(task="mine-cls", model="first/model", architecture="encoder", method="full_finetuning"))
    with pytest.raises(SystemExit) as error:
        Unnamed().train()
    assert str(error.value) == "mine-cls has nothing for an encoder to do: its task, Unnamed, names no module of `drbenchmark.model.encoders` (`encoder`)."
    with pytest.raises(NotImplementedError) as error:
        encoders.of(Unnamed())
    assert str(error.value) == "Unnamed does not name what an encoder does for it: `encoder`, a module of `drbenchmark.model.encoders`"
