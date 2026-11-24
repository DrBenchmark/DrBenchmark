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
    assert (methods.FULL_FINETUNING, methods.ZERO_SHOT, methods.ONE_SHOT, methods.FEW_SHOT) == ("full_finetuning", "zero_shot", "one_shot", "few_shot")
    assert (methods.LORA, methods.QLORA, methods.DORA) == ("lora", "qlora", "dora")
    assert methods.METHODS == {"encoder": ("full_finetuning",), "decoder": ("zero_shot", "one_shot", "few_shot", "full_finetuning", "lora", "qlora", "dora")}
    assert methods.WITHOUT_TRAINING == ("zero_shot", "one_shot", "few_shot") and methods.FEW_SHOTS == 5
    assert methods.WITH_ADAPTERS == ("lora", "qlora", "dora") and methods.ADAPTERS == {"lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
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
        methods.method_of("writer/model", "distillation")
    assert str(error.value) == (
        "`distillation` is not a method of writer/model, which is a decoder: the methods of a decoder are zero_shot, one_shot, few_shot, full_finetuning, lora, qlora, dora.")
    # A decoder is shown examples, or trained: with all its weights as an encoder, or with small matrices
    for method in ("one_shot", "few_shot", "full_finetuning", "lora", "qlora", "dora"):
        assert methods.method_of("writer/model", method) == method
    for method in ("lora", "qlora", "dora"):
        with pytest.raises(methods.NoMethod) as error:
            methods.method_of("first/model", method)
        assert str(error.value) == f"`{method}` is not a method of first/model, which is an encoder: the methods of an encoder are full_finetuning."


def test_what_a_file_gives_to_every_run_is_for_the_runs_that_use_it(models):
    """An architecture, a method or a number of examples that is not typed for a run: the run that cannot use it leaves it, and what is none is still refused."""
    # The architecture of a file is the one of the models that `models.yaml` does not have
    assert methods.architecture_for("first/model", "decoder", typed=False) == "encoder" and methods.architecture_for("Writer", "encoder", typed=False) == "decoder"
    assert methods.architecture_for("another/model", "decoder", typed=False) == "decoder"
    with pytest.raises(methods.NoMethod):
        methods.architecture_for("first/model", "seq2seq", typed=False)
    # The method of a file is the one of the models of its architecture
    assert methods.method_of("first/model", "lora", typed=False) == "full_finetuning" and methods.method_of("writer/model", "lora", typed=False) == "lora"
    assert methods.method_of("first/model", "zero_shot", typed=False) == "full_finetuning" and methods.method_of("first/model", "full_finetuning", typed=False) == "full_finetuning"
    with pytest.raises(methods.NoMethod) as error:
        methods.method_of("first/model", "loar", typed=False)
    assert str(error.value) == "`loar` is not a method of first/model, which is an encoder: the methods of an encoder are full_finetuning."
    # The number of examples of a file is the one of the runs that show several
    assert [methods.shots_of(method, 3, typed=False) for method in ("full_finetuning", "zero_shot", "one_shot", "few_shot", "lora", "qlora", "dora")] == [None, None, 1, 3, None, None, None]
    assert methods.shots_of("few_shot", None, typed=False) == 5
    with pytest.raises(methods.NoMethod):
        methods.shots_of("few_shot", 1, typed=False)


def test_training_of_a_decoder_has_the_values_of_its_method():
    """A few epochs on batches of 16 examples: all the weights are trained with a small learning rate, and the small matrices of LoRA with a larger one."""
    assert methods.training_of_a_decoder("full_finetuning") == {"epochs": 3, "batch_size": 4, "gradient_accumulation_steps": 4, "learning_rate": 2e-5, "weight_decay": 0.0}
    for method in ("lora", "qlora", "dora"):
        assert methods.training_of_a_decoder(method) == {
            "epochs": 3, "batch_size": 4, "gradient_accumulation_steps": 4, "learning_rate": 2e-4, "weight_decay": 0.0, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
    # What is given is a copy: a run changes its own values
    methods.training_of_a_decoder("full_finetuning")["epochs"] = 1
    assert methods.TRAINING_OF_A_DECODER["epochs"] == 3


def test_number_of_examples_that_a_run_shows_is_the_one_of_its_method():
    """`zero_shot` shows no example of the training set, `one_shot` one, and `few_shot` the number that the run gives: 5 when it gives none."""
    assert [methods.shots_of(method) for method in ("full_finetuning", "zero_shot", "one_shot", "few_shot", "lora", "qlora", "dora")] == [None, None, 1, 5, None, None, None]
    assert (methods.shots_of("zero_shot", 0), methods.shots_of("one_shot", 1), methods.shots_of("few_shot", 2), methods.shots_of("few_shot", 12)) == (None, 1, 2, 12)
    # A number names the method of a run that names none
    assert [methods.of_shots(shots) for shots in (0, 1, 2, 5)] == ["zero_shot", "one_shot", "few_shot", "few_shot"]
    for method, shots, said in (
        ("few_shot", 1, "`--shots 1`: a `few_shot` run shows at least 2 examples. `one_shot` shows one, and `zero_shot` none."),
        ("few_shot", 0, "`--shots 0`: a `few_shot` run shows at least 2 examples. `one_shot` shows one, and `zero_shot` none."),
        ("few_shot", -3, "`--shots -3`: a `few_shot` run shows at least 2 examples. `one_shot` shows one, and `zero_shot` none."),
        ("one_shot", 0, "`--shots 0`: a `one_shot` run shows one example. `few_shot` shows several, and `zero_shot` none."),
        ("one_shot", 3, "`--shots 3`: a `one_shot` run shows one example. `few_shot` shows several, and `zero_shot` none."),
        ("zero_shot", 1, "`--shots 1`: a `zero_shot` run shows no example of the training set to its model: `one_shot` shows one, and `few_shot` several."),
        ("full_finetuning", 3, "`--shots 3`: a `full_finetuning` run shows no example of the training set to its model: a decoder is shown some by `one_shot` and `few_shot`."),
        ("full_finetuning", 0, "`--shots 0`: a `full_finetuning` run shows no example of the training set to its model: a decoder is shown some by `one_shot` and `few_shot`."),
        ("lora", 2, "`--shots 2`: a `lora` run shows no example of the training set to its model: a decoder is shown some by `one_shot` and `few_shot`."),
    ):
        with pytest.raises(methods.NoMethod) as error:
            methods.shots_of(method, shots)
        assert str(error.value) == said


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
        methods.method_of("another/model", "lora", "encoder")
    assert str(error.value) == "`lora` is not a method of another/model, which is an encoder: the methods of an encoder are full_finetuning."
    assert methods.method_of("another/model", "full_finetuning", "decoder") == "full_finetuning"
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
    for model, architecture, method, said in (("first/model", "encoder", "zero_shot", "an encoder"), ("writer/model", "decoder", "distillation", "a decoder")):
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
    monkeypatch.setattr(in_context, "answer", lambda *arguments: called.append(arguments))
    asked.train()
    assert called == [(asked, args)]
    # With examples of the training set or without: the same run, which reads how many in its arguments
    for method in ("one_shot", "few_shot"):
        args.method = method
        asked.train()
    assert called == [(asked, args)] * 3


def test_run_of_a_decoder_that_is_trained_is_its_fine_tuning(models, monkeypatch):
    """All the weights, or small matrices: the fine-tuning of a decoder is given the task and the arguments, and the one of an encoder is not asked."""
    from drbenchmark.model.decoders import fine_tuning
    from drbenchmark.model.encoders import sequence_classification as of_an_encoder

    asked = task()
    args = argparse.Namespace(task="mine-cls", model="writer/model", architecture="decoder", method="full_finetuning")
    called = []
    monkeypatch.setattr(script_arguments, "arguments_of_the_run", lambda: args)
    monkeypatch.setattr(fine_tuning, "fine_tune", lambda *arguments: called.append(arguments))
    monkeypatch.setattr(of_an_encoder, "fine_tune", lambda *arguments: pytest.fail("the fine-tuning of an encoder was asked"))
    for method in ("full_finetuning", "lora", "qlora", "dora"):
        args.method = method
        asked.train()
    assert called == [(asked, args)] * 4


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
