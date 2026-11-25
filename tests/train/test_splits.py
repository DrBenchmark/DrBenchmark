"""Tests of the examples that a run uses: `trainer.prepare_splits`, with `--train_ratio` and `--max_*_samples`.

Nothing is trained: the splits are the ones of a synthetic corpus, which has 12 examples to
train, 6 to validate and 6 to test.
"""

import argparse
import logging
import types

import pytest

import synthetic

# The training examples, by their identifiers, in the order that the three shuffles of `prepare_splits`
# give them. What a run computes depends on it: its batches, and the examples that a part of the
# training set keeps, which are the first ones.
SHUFFLED = ["0", "6", "3", "1", "4", "10", "9", "5", "8", "7", "2", "11"]
VALIDATION = ["12", "13", "14", "15", "16", "17"]
TEST = ["18", "19", "20", "21", "22", "23"]


def splits(trainer, **options):
    """The identifiers of the examples that a run with these options uses, for the three splits."""
    values = {"train_ratio": 1.0, "max_train_samples": None, "max_val_samples": None, "max_test_samples": None, **options}
    run = types.SimpleNamespace(args=argparse.Namespace(**values), dataset=synthetic.dataset_of("cas", "pos"))
    return tuple(list(split["id"]) for split in trainer.prepare_splits(run, lambda example: example))


def test_splits_that_are_scored_may_be_built_by_another_function(trainer):
    """What a model is scored on is not always built as what it learns: the validation and test sets have their function, and the same examples."""
    run = types.SimpleNamespace(args=argparse.Namespace(train_ratio=1.0, max_train_samples=None, max_val_samples=2, max_test_samples=None), dataset=synthetic.dataset_of("cas", "pos"))
    train, validation, test = trainer.prepare_splits(run, lambda example: {"built": "to learn"}, scored=lambda example: {"built": "to score"})
    assert (list(train["id"]), list(validation["id"]), list(test["id"])) == (SHUFFLED, VALIDATION[:2], TEST)
    assert (set(train["built"]), set(validation["built"]), set(test["built"])) == ({"to learn"}, {"to score"}, {"to score"})
    # Without it, the three splits are built by the same function
    assert [set(split["built"]) for split in trainer.prepare_splits(run, lambda example: {"built": "to learn"})] == [{"to learn"}] * 3


def test_every_example_is_used_without_options(trainer):
    """The training set is shuffled, always in the same way: the two other ones are read in their order."""
    assert splits(trainer) == (SHUFFLED, VALIDATION, TEST)


# The proportions of the paper, then three whose product is not a whole number. The part of an example is never kept:
# 0.1 of 12 examples is 1 example, and 0.8 of them 9 examples, not 10. The runs of the paper were cut in this way.
@pytest.mark.parametrize("train_ratio, kept", [(0.25, 3), (0.5, 6), (0.75, 9), (0.1, 1), (0.7, 8), (0.8, 9)])
def test_part_of_the_training_set_is_its_first_examples(train_ratio, kept, trainer):
    assert splits(trainer, train_ratio=train_ratio) == (SHUFFLED[:kept], VALIDATION, TEST)


def test_number_of_examples_keeps_the_first_ones(trainer, caplog):
    with caplog.at_level(logging.INFO):
        assert splits(trainer, max_train_samples=4, max_val_samples=3, max_test_samples=2) == (SHUFFLED[:4], VALIDATION[:3], TEST[:2])
        assert splits(trainer, max_train_samples=1, max_val_samples=1, max_test_samples=1) == (SHUFFLED[:1], VALIDATION[:1], TEST[:1])
        # The size of a split is not above it
        assert splits(trainer, max_train_samples=12, max_val_samples=6, max_test_samples=6) == (SHUFFLED, VALIDATION, TEST)
    assert not [message for message in caplog.messages if "all of them are used" in message]


@pytest.mark.parametrize("number", [13, 10000])
def test_number_of_examples_above_the_size_of_a_split_keeps_all_of_them(number, trainer, caplog):
    """`--max_*_samples` give a maximum: a split that has fewer examples is used whole, as without the option, and the run says so."""
    with caplog.at_level(logging.INFO):
        assert splits(trainer, max_train_samples=number) == (SHUFFLED, VALIDATION, TEST)
        assert splits(trainer, max_val_samples=number) == (SHUFFLED, VALIDATION, TEST)
        assert splits(trainer, max_test_samples=number) == (SHUFFLED, VALIDATION, TEST)
    assert [message for message in caplog.messages if "all of them are used" in message] == [
        f"`--max_train_samples {number}`: the training set has 12 examples, all of them are used.",
        f"`--max_val_samples {number}`: the validation set has 6 examples, all of them are used.",
        f"`--max_test_samples {number}`: the test set has 6 examples, all of them are used.",
    ]


def test_part_of_the_training_set_that_keeps_no_example_stops_the_run(trainer):
    """0.01 of 12 examples: the run says so, instead of failing when the training starts."""
    with pytest.raises(SystemExit) as stopped:
        splits(trainer, train_ratio=0.01)
    assert stopped.value.code == (
        "`--train_ratio 0.01` keeps no example of the training set, which has 12 examples: "
        "give a larger proportion, or a number of examples with `--max_train_samples`."
    )
