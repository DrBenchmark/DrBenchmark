"""Tests of what a run tells the Trainer: the checkpoint that it keeps, which is the one of the best score of the validation set.

Nothing is trained: the arguments of the Trainer are the ones of the library.
"""

import argparse
import types

import pytest

from drbenchmark.metrics import registry
from drbenchmark.train import arguments as script_arguments


def arguments_of(trainer, tmp_path, metric, **more):
    """The arguments that the Trainer of a run is given, for a score that chooses its checkpoint."""
    args = argparse.Namespace(output_dir=str(tmp_path / "models"), batch_size=4, learning_rate=2e-5, gradient_accumulation_steps=1, epochs=2,
                              weight_decay=0.01, devices="cpu", strategy=None)
    run = types.SimpleNamespace(args=args, checkpoints=str(tmp_path / "models" / "run.checkpoints"))
    return trainer.training_arguments(run, metric, **more)


@pytest.fixture(autouse=True)
def not_a_process_of_a_shared_training(monkeypatch):
    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER, raising=False)


def test_best_checkpoint_is_the_one_of_the_lowest_error(trainer, tmp_path):
    """The RMSE of a similarity is an error: the Trainer is told that its lowest value is the best. It takes the highest value of any score for the best one, but a loss."""
    of_a_similarity = arguments_of(trainer, tmp_path, registry.SIMILARITY.checkpoint)
    assert (of_a_similarity.metric_for_best_model, of_a_similarity.greater_is_better, of_a_similarity.load_best_model_at_end) == ("rmse", False, True)
    assert registry.LOWER_IS_BETTER == {"rmse"}
    # The scores of the other kinds of tasks: the highest one is the best
    for kind in (registry.TOKEN_CLASSIFICATION, registry.CLASSIFICATION, registry.MULTI_LABEL_CLASSIFICATION, registry.MULTIPLE_CHOICE):
        assert not kind.lower_is_better and arguments_of(trainer, tmp_path, kind.checkpoint).greater_is_better is True, kind.checkpoint
    # The loss of the answers that a decoder learns to write: the library knows it
    assert arguments_of(trainer, tmp_path, "loss").greater_is_better is False
    # What trains says of its own score is kept, and what else it gives to the Trainer changes nothing to it
    assert arguments_of(trainer, tmp_path, "f1", greater_is_better=True).greater_is_better is True
    assert arguments_of(trainer, tmp_path, "rmse", greater_is_better=True).greater_is_better is True
    assert arguments_of(trainer, tmp_path, "rmse", prediction_loss_only=True).greater_is_better is False
