"""Tests of what a run tells the Trainer: the checkpoint that it keeps, which is the one of the best score of the validation set.

Nothing is trained: the arguments of the Trainer are the ones of the library.
"""

import argparse
import re
import types

import pytest

from helpers import half_precision_of_the_library

from drbenchmark.metrics import registry
from drbenchmark.train import arguments as script_arguments, distributed


def arguments_of(trainer, tmp_path, metric, devices="cpu", half_precision=None, strategy=None, **more):
    """The arguments that the Trainer of a run is given, for a score that chooses its checkpoint."""
    args = argparse.Namespace(output_dir=str(tmp_path / "models"), batch_size=4, learning_rate=2e-5, gradient_accumulation_steps=1, epochs=2,
                              weight_decay=0.01, devices=devices, strategy=strategy, half_precision=half_precision)
    # The splits of the corpus of the run: it has a validation set, unless a test takes it away
    splits = more.pop("splits", ("train", "validation", "test"))
    run = types.SimpleNamespace(args=args, checkpoints=str(tmp_path / "models" / "run.checkpoints"), dataset=dict.fromkeys(splits))
    return trainer.training_arguments(run, metric, **more)


def test_run_of_a_corpus_without_a_validation_set_keeps_its_last_model(trainer, tmp_path):
    """A corpus may have a training set and a test set alone: nothing is evaluated while the model is trained, no checkpoint is written, and no score chooses a model."""
    with_one = arguments_of(trainer, tmp_path, "weighted_f1")
    assert (str(strategy_of(with_one)), str(with_one.save_strategy.value), with_one.load_best_model_at_end, with_one.metric_for_best_model) == ("epoch", "epoch", True, "weighted_f1")
    for metric, more in (("weighted_f1", {}), ("overall_f1", {"greater_is_better": True}), ("rmse", {}), ("loss", {"prediction_loss_only": True})):
        without = arguments_of(trainer, tmp_path, metric, splits=("train", "test"), **more)
        assert (str(strategy_of(without)), str(without.save_strategy.value), without.load_best_model_at_end, without.metric_for_best_model) == ("no", "no", False, None), metric
        # The loss of the training is still logged at each epoch: a run shows it
        assert str(without.logging_strategy.value) == "epoch" and without.num_train_epochs == with_one.num_train_epochs
    # What reads the score of the model that is kept finds none
    assert trainer.validation_score(types.SimpleNamespace(args=without, state=types.SimpleNamespace(best_metric=None))) is None
    assert trainer.validation_score(types.SimpleNamespace(args=with_one, state=types.SimpleNamespace(best_metric=0.5))) == {"metric": "weighted_f1", "score": 0.5}
    assert trainer.has_validation(types.SimpleNamespace(dataset={"train": None, "test": None})) is False
    assert trainer.has_validation(types.SimpleNamespace(dataset={"train": None, "validation": None, "test": None})) is True


def strategy_of(arguments):
    """When a Trainer evaluates, as its arguments say it: the name of this argument changed with a version of the library."""
    strategy = getattr(arguments, "eval_strategy", None) or getattr(arguments, "evaluation_strategy")
    return strategy.value


def test_splits_of_a_corpus_without_a_validation_set(trainer, tmp_path):
    """The validation set of a run is None for a corpus that has none: the two other sets are prepared as they are for any corpus."""
    from datasets import Dataset, DatasetDict

    def corpus(*splits):
        return DatasetDict({split: Dataset.from_dict({"id": [str(number) for number in range(4)], "text": [f"texte {number}" for number in range(4)]}) for split in splits})

    args = argparse.Namespace(train_ratio=1.0, max_train_samples=None, max_val_samples=2, max_test_samples=3)

    def with_a_length(example):
        return {"length": len(example["text"])}

    train, validation, test = trainer.prepare_splits(types.SimpleNamespace(args=args, dataset=corpus("train", "test")), with_a_length, batched=False)
    assert validation is None and (len(train), len(test)) == (4, 3) and "length" in test.column_names
    train, validation, test = trainer.prepare_splits(types.SimpleNamespace(args=args, dataset=corpus("train", "validation", "test")), with_a_length, batched=False)
    assert (len(train), len(validation), len(test)) == (4, 2, 3)
    # As a model reads them: without what it does not read, and the set that is not there stays so
    kept = trainer.as_tensors((train, None, test), ["text", "id"])
    assert kept[1] is None and kept[0].column_names == ["length"] == kept[2].column_names and kept[0].format["type"] == "torch"


@pytest.fixture(autouse=True)
def not_a_process_of_a_shared_training(monkeypatch):
    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER, raising=False)


def test_best_checkpoint_is_the_one_of_the_best_score(trainer, tmp_path):
    """The Trainer takes the highest value of any score for the best one, but a loss: it is told that the lowest value of an error is the best."""
    of_a_similarity = arguments_of(trainer, tmp_path, registry.SIMILARITY.checkpoint)
    assert (of_a_similarity.metric_for_best_model, of_a_similarity.greater_is_better, of_a_similarity.load_best_model_at_end) == ("edrm", True, True)
    # The scores of every kind of task: the highest one is the best
    for kind in (registry.TOKEN_CLASSIFICATION, registry.CLASSIFICATION, registry.MULTI_LABEL_CLASSIFICATION, registry.MULTIPLE_CHOICE, registry.SIMILARITY):
        assert arguments_of(trainer, tmp_path, kind.checkpoint).greater_is_better is True, kind.checkpoint
    # An error, which the script of a task may name, as the similarity tasks did with the RMSE: the lowest one is the best
    assert registry.LOWER_IS_BETTER == {"rmse"} and arguments_of(trainer, tmp_path, "rmse").greater_is_better is False
    # The loss of the answers that a decoder learns to write: the library knows it
    assert arguments_of(trainer, tmp_path, "loss").greater_is_better is False
    # What trains says of its own score is kept, and what else it gives to the Trainer changes nothing to it
    assert arguments_of(trainer, tmp_path, "f1", greater_is_better=True).greater_is_better is True
    assert arguments_of(trainer, tmp_path, "rmse", greater_is_better=True).greater_is_better is True
    assert arguments_of(trainer, tmp_path, "rmse", prediction_loss_only=True).greater_is_better is False


def test_half_precision_is_asked_of_the_trainer_on_a_gpu(trainer, tmp_path, monkeypatch):
    """`--half_precision true`: the Trainer computes with numbers of 16 bits where it can, on a GPU. A run that cannot be computed so stops, and says why."""
    import transformers

    # A run that does not ask for it is computed in single precision, whatever it is computed on
    assert arguments_of(trainer, tmp_path, "f1").fp16 is False and arguments_of(trainer, tmp_path, "f1", devices=1).fp16 is False
    assert arguments_of(trainer, tmp_path, "f1", devices=1, half_precision=False).fp16 is False

    # On the CPU, the run stops before it trains anything
    with pytest.raises(SystemExit) as stopped:
        arguments_of(trainer, tmp_path, "f1", devices="cpu", half_precision=True)
    on_the_cpu = ("`--half_precision true` computes with numbers of 16 bits on a GPU, and this run is computed on the CPU: "
                  "without the option, the run is the one in single precision.")
    assert str(stopped.value) == on_the_cpu
    # A training that is shared between processes which are tried on the CPU is trained there: the run that starts them stops too
    monkeypatch.setenv(distributed.ON_CPU, "1")
    with pytest.raises(SystemExit) as stopped:
        arguments_of(trainer, tmp_path, "f1", devices=2, strategy="ddp", half_precision=True)
    assert str(stopped.value) == on_the_cpu
    assert arguments_of(trainer, tmp_path, "f1", devices=2, strategy="ddp").fp16 is False
    # The variable is the one of a shared training: a run on one device does not read it
    if half_precision_of_the_library(tmp_path):
        assert arguments_of(trainer, tmp_path, "f1", devices=1, half_precision=True).fp16 is True
    monkeypatch.delenv(distributed.ON_CPU)

    # On a GPU: the one of NVIDIA, or the one of a Mac for the versions of the library that compute so on it
    if half_precision_of_the_library(tmp_path):
        asked = arguments_of(trainer, tmp_path, "f1", devices=1, half_precision=True)
        assert asked.fp16 is True and asked.bf16 is False and asked.fp16_full_eval is False
        # What trains says of the precision of its own computations is kept
        assert arguments_of(trainer, tmp_path, "f1", devices=1, half_precision=True, fp16=False).fp16 is False
    else:
        import torch

        with pytest.raises(SystemExit) as stopped:
            arguments_of(trainer, tmp_path, "f1", devices=1, half_precision=True)
        on_a_gpu = torch.backends.mps.is_available()
        assert str(stopped.value) == (
            f"`--half_precision true`: transformers {transformers.__version__} only computes with numbers of 16 bits on a GPU of NVIDIA, which this machine "
            "does not have. Without the option, the run is the one in single precision." if on_a_gpu else
            "`--half_precision true` computes with numbers of 16 bits on a GPU, and this run is computed on the CPU: "
            "without the option, the run is the one in single precision.")


def test_trainer_that_the_libraries_refuse_in_half_precision_stops_the_run(trainer, tmp_path, monkeypatch):
    """The Trainer of a run in half precision is created by accelerate and torch: where they do not compute so on the GPU of a Mac, the run stops with what they say."""
    said = []

    class Refusing:
        def __init__(self, model, training_args, **kwargs):
            raise ValueError(said[0])

    def created(fp16, device):
        asked = types.SimpleNamespace(fp16=fp16, device=types.SimpleNamespace(type=device))
        return trainer.create_trainer(object(), asked, None, None, None, None)

    monkeypatch.setattr(trainer, "Trainer", Refusing)
    for words in ("fp16 mixed precision requires a GPU (not 'mps').", "Grad Scaler with MPS device requires a Pytorch >= 2.8.0", "fp16 mixed precision is not supported on 'mps'."):
        said[:] = [words]
        with pytest.raises(SystemExit) as stopped:
            created(True, "mps")
        assert str(stopped.value) == (f"`--half_precision true`: the libraries that are installed do not compute with numbers of 16 bits on this machine ({words.rstrip('.')}). "
                                      "Without the option, the run is the one in single precision.")
        # A GPU of NVIDIA computes so with every version: an error there is another one, and so is the one of a run in single precision
        for fp16, device in ((True, "cuda"), (False, "mps")):
            with pytest.raises(ValueError, match="^" + re.escape(words) + "$"):
                created(fp16, device)
    # An error that says nothing of the precision is not about it
    said[:] = ["The model did not return a loss"]
    with pytest.raises(ValueError, match="^The model did not return a loss$"):
        created(True, "mps")


def test_another_error_of_the_arguments_of_the_trainer_is_not_the_one_of_half_precision(trainer, tmp_path, monkeypatch):
    """An argument that the library refuses for another reason keeps its error: it is not said to be the precision."""
    def refused(*args, **kwargs):
        raise ValueError("something else is wrong")

    monkeypatch.setattr(trainer, "half_precision", lambda args: {"fp16": True})
    monkeypatch.setattr(trainer, "TrainingArguments", refused)
    with pytest.raises(ValueError, match="something else is wrong"):
        arguments_of(trainer, tmp_path, "f1", devices=1, half_precision=True)

    # The error of the earlier versions of the library, on a machine without a GPU of NVIDIA
    def only_on_nvidia(*args, **kwargs):
        raise ValueError("FP16 Mixed precision training with AMP or APEX (`--fp16`) can only be used on CUDA devices")

    monkeypatch.setattr(trainer, "TrainingArguments", only_on_nvidia)
    with pytest.raises(SystemExit, match="only computes with numbers of 16 bits on a GPU of NVIDIA"):
        arguments_of(trainer, tmp_path, "f1", devices=1, half_precision=True)
