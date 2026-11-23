"""Tests of `drbenchmark.model.encoders`: what an encoder does for each kind of task, which a task names.

Nothing is trained here: the runs of the tasks, which go through these modules, are in `tests/train/`.
"""

import subprocess
import sys

import pytest

from helpers import ALL_TASKS, REPO, Task, load_module

from drbenchmark.model import encoders
from drbenchmark.task import base, sequence_classification

# The modules of the package: one for each kind of task that an encoder is fine-tuned for
KINDS = ("token_classification", "sequence_classification", "multi_label_classification", "regression")


def task_of(name):
    """The task that the script of a task of the benchmark creates."""
    task = Task(name)
    return load_module("drbenchmark_encoder_of_" + name.replace("-", "_"), task.scripts_dir / task.script).TASK


@pytest.mark.parametrize("kind", KINDS)
def test_module_of_a_kind_has_what_an_encoder_does_for_it(kind):
    """The class that loads a model of the kind, what the model reads and predicts for an example, and its fine-tuning."""
    module = encoders.of(type("Named", (base.Task,), {"encoder": kind})())
    assert module.__name__ == f"drbenchmark.model.encoders.{kind}"
    assert hasattr(module.MODEL_CLASS, "from_pretrained")
    assert all(callable(getattr(module, name)) for name in ("encode", "decode", "fine_tune"))
    # The first argument of each of them is the task
    assert [function.__code__.co_varnames[0] for function in (module.encode, module.decode, module.fine_tune)] == ["task"] * 3


@pytest.mark.parametrize("task", ALL_TASKS, ids=lambda task: task.name)
def test_task_names_what_an_encoder_does_for_it(task):
    """Each task of the benchmark is one of a kind that an encoder is fine-tuned for: its model is loaded by the class of this kind."""
    defined = task_of(task.name)
    assert defined.encoder in KINDS
    module = encoders.of(defined)
    assert defined.model_class is module.MODEL_CLASS
    # A task that labels words has a label for each of them, and the other ones one output for an example
    assert (defined.encoder == "token_classification") == defined.word_labels == module.MODEL_CLASS.__name__.endswith("TokenClassification")
    # The questions whose answers are chosen are classifications: a class is a set of answers
    if task.name.split("-")[1].startswith("mcqa"):
        assert defined.encoder == "sequence_classification" and defined.kind == "multiple-choice question answering"


def test_task_does_what_the_module_of_its_kind_does(monkeypatch):
    """`encode`, `decode` and `train` are the functions of the module that the task names, which are given the task."""
    from drbenchmark.model.encoders import sequence_classification as module

    task = sequence_classification.Task(dataset="Some/Dataset", build_text=lambda example, tokenizer: example["text"], inputs={"text": "text"})
    called = []
    monkeypatch.setattr(module, "encode", lambda *arguments: called.append(("encode", arguments)) or "encoded")
    monkeypatch.setattr(module, "decode", lambda *arguments: called.append(("decode", arguments)) or "decoded")
    monkeypatch.setattr(module, "fine_tune", lambda *arguments: called.append(("fine_tune", arguments)))
    assert task.encode({"text": "une toux"}, "tokenizer", 128, "some/model") == "encoded"
    assert task.encode({"text": "une toux"}, "tokenizer", 128) == "encoded"
    assert task.decode("logits", "encoded", ["a", "b"]) == "decoded"
    assert task.train() is None
    assert called == [
        ("encode", (task, {"text": "une toux"}, "tokenizer", 128, "some/model")),
        ("encode", (task, {"text": "une toux"}, "tokenizer", 128, None)),
        ("decode", (task, "logits", "encoded", ["a", "b"])),
        ("fine_tune", (task,)),
    ]


def test_task_keeps_what_it_has_of_its_own(monkeypatch):
    """A task whose script writes what its model reads, or how its output is read, is asked for it: by the fine-tuning of its kind too."""
    from drbenchmark.model.encoders import sequence_classification as module

    class Mine(sequence_classification.Task):
        def encode(self, example, tokenizer, max_length, model_name=None):
            return {"inputs": {"input_ids": [1, 2]}, "text": "mine"}

        def decode(self, logits, encoded, labels):
            return "mine"

    task = Mine(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})
    monkeypatch.setattr(module, "encode", lambda *arguments: pytest.fail("the module was asked"))
    monkeypatch.setattr(module, "decode", lambda *arguments: pytest.fail("the module was asked"))
    assert task.encode({"text": "une toux"}, None, 128)["text"] == "mine" and task.decode(None, None, ["a"]) == "mine"
    # The class that loads its model is still the one of its kind
    assert task.model_class is module.MODEL_CLASS


def test_task_of_no_kind_says_what_it_lacks():
    """A task that names no module, as `Task` itself: what would load its model, or train it, says what to give."""
    class Unnamed(base.Task):
        pass

    for asked in (lambda task: task.model_class, lambda task: task.train(), lambda task: task.encode({}, None, 128), lambda task: task.decode(None, None, [])):
        with pytest.raises(NotImplementedError) as error:
            asked(Unnamed())
        assert str(error.value) == "Unnamed does not name what an encoder does for it: `encoder`, a module of `drbenchmark.model.encoders`"


def test_tasks_are_read_without_the_libraries_that_train():
    """What a task is does not depend on a model: neither the library that loads the models nor the one that trains them is loaded with it.

    What an encoder does for a task loads them: it is asked for when a model is trained, or predicts.
    """
    kinds = ", ".join(f"drbenchmark.task.{kind}" for kind in (*KINDS, "multiple_choice", "base", "registry"))
    code = f"import sys, {kinds}, drbenchmark.model.encoders; print(sorted(set(sys.modules) & {{'torch', 'transformers', 'datasets', 'tqdm'}}))"
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.strip() == "[]"
    code = "import sys, drbenchmark.model.encoders.sequence_classification; print('transformers' in sys.modules)"
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert completed.stdout.strip() == "True", completed.stderr[-3000:]
