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
    args = argparse.Namespace(output_dir=str(tmp_path / "models"), batch_size=4, learning_rate=2e-5, gradient_accumulation_steps=1, epochs=more.pop("epochs", 2),
                              weight_decay=0.01, devices=devices, strategy=strategy, half_precision=half_precision, seed=more.pop("seed", 0))
    for name in ("selection_metric", "task", "kept_epoch"):
        if name in more:
            # The score that the run is given to choose its model, its task and what it says of its epoch: the earlier runs had no such arguments
            setattr(args, name, more.pop(name))
    # The splits of the corpus of the run: it has a validation set, unless a test takes it away
    splits = more.pop("splits", ("train", "validation", "test"))
    run = types.SimpleNamespace(args=args, checkpoints=str(tmp_path / "models" / "run.checkpoints"), dataset=dict.fromkeys(splits))
    return trainer.training_arguments(run, metric, **more)


def test_card_of_a_kept_model_says_the_language_of_its_corpus(trainer):
    """The language of the corpus of the run, as YAML reads a text: nothing for a corpus that does not say its language."""
    import yaml

    def lines(language):
        return trainer.language_of_the_card(types.SimpleNamespace(corpus={"corpus": "mine", "language": language}))

    assert lines("fr") == ["language: fr"] and lines("en") == ["language: en"] and lines(None) == [] == lines("")
    assert trainer.language_of_the_card(types.SimpleNamespace(corpus=None)) == [] == trainer.language_of_the_card(types.SimpleNamespace())
    # Norwegian is not a boolean: every code is read back as it was given
    assert lines("no") == ['language: "no"']
    for language in ("fr", "en", "it", "no", "on", "yes", "nan", "eus"):
        assert yaml.safe_load(lines(language)[0]) == {"language": language}, language

    # A task in another language than French is said to be one, after what the card says of the task
    assert trainer.in_another_language("e3c-ner_clinical@en") == " `e3c-ner_clinical@en` is the task `e3c-ner_clinical` of the benchmark in another language of its corpus: `en`."
    assert trainer.in_another_language("e3c-ner_clinical") == "" == trainer.in_another_language("mine-ner") and trainer.in_another_language(None) == ""
    # A task of one's own, and a language that the corpus of a task does not have: neither is a task of the benchmark in another language
    assert trainer.in_another_language("mine-ner@it") == "" == trainer.in_another_language("e3c-ner_clinical@de")
    # The task of a corpus of another language says nothing more than a task of the benchmark, in the language of its corpus
    assert trainer.in_another_language("pharmaconer-ner") == "" == trainer.in_another_language("pharmaconer-ner@es")
    # In another language of such a corpus, the task is not said to be one of the benchmark
    assert trainer.in_another_language("multicardioner-ner_drug@it") == " `multicardioner-ner_drug@it` is the task `multicardioner-ner_drug` of a corpus in `es` in another language of its corpus: `it`."
    # What a task is a task of: the benchmark, which is in French, or its toolkit for a corpus in another language
    benchmark = "[DrBenchmark](https://github.com/DrBenchmark/DrBenchmark),\na benchmark of French biomedical language understanding"
    assert trainer.whose_task("cas-pos") == f"of {benchmark}" == trainer.whose_task("e3c-ner_clinical@en") == trainer.whose_task("mine-ner") == trainer.whose_task(None)
    assert trainer.whose_task("pharmaconer-ner") == f"of the toolkit of {benchmark}, for a corpus in `es`" == trainer.whose_task("multicardioner-ner_drug@it")
    assert trainer.whose_task("grascco-ner") == f"of the toolkit of {benchmark}, for a corpus in `de`"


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


def test_score_that_a_run_is_given_chooses_its_checkpoint(trainer, tmp_path):
    """`--selection_metric`: the score of the run takes the place of the one of its task, and what the task says of its own score is not said of it."""
    # Without a score of its own, and with none: the score of the task
    assert arguments_of(trainer, tmp_path, "weighted_f1", selection_metric=None).metric_for_best_model == "weighted_f1"
    asked = arguments_of(trainer, tmp_path, "weighted_f1", selection_metric="accuracy")
    assert (asked.metric_for_best_model, asked.greater_is_better, asked.load_best_model_at_end) == ("accuracy", True, True)
    # The lowest value of the loss and of an error is the best one, whatever the task says of the score that it names
    for score in ("loss", "rmse"):
        for of_the_task, more in (("overall_f1", {"greater_is_better": True}), ("edrm", {}), ("weighted_f1", {})):
            asked = arguments_of(trainer, tmp_path, of_the_task, selection_metric=score, **more)
            assert (asked.metric_for_best_model, asked.greater_is_better) == (score, False), (score, of_the_task)
    # What the task says of its score is still said when the run is given none, and what else it gives to the Trainer is kept
    assert arguments_of(trainer, tmp_path, "rmse", selection_metric=None, greater_is_better=True).greater_is_better is True
    asked = arguments_of(trainer, tmp_path, "loss", selection_metric="loss", prediction_loss_only=True)
    assert (asked.metric_for_best_model, asked.greater_is_better, asked.prediction_loss_only) == ("loss", False, True)
    asked = arguments_of(trainer, tmp_path, "edrm", selection_metric="edrm", greater_is_better=False)
    assert (asked.metric_for_best_model, asked.greater_is_better) == ("edrm", True)
    # A corpus without a validation set has nothing to choose on
    assert arguments_of(trainer, tmp_path, "weighted_f1", selection_metric="accuracy", splits=("train", "test")).metric_for_best_model is None


def test_run_that_would_have_the_name_of_the_run_of_its_task_stops(trainer, tmp_path):
    """The script of a task of one's own may choose on another score than the one of its kind: a run that is given the score of the kind has the name of the run of the task, and stops."""
    # A classification of one's own whose script names the accuracy: its runs are named as the ones of a classification, which keep the epoch of their highest weighted F1
    with pytest.raises(SystemExit) as stopped:
        arguments_of(trainer, tmp_path, "accuracy", selection_metric="weighted_f1", task="mine-cls", kept_epoch="highest weighted_f1")
    assert str(stopped.value) == (
        "`selection_metric`: the script of mine-cls chooses its checkpoint on `accuracy`, and a run that is given `weighted_f1` has the name of the run of the task, "
        "which keeps another epoch: its results would be taken for the ones of that run. Remove this score from the script, and give it to the task in its YAML file, "
        "`selection_metric: accuracy`: its runs then say which epoch they keep.")
    # The script of a task of the benchmark that was changed: what reads the arguments of a run took the score of the benchmark for the one of the task
    with pytest.raises(SystemExit, match="the script of cas-pos chooses its checkpoint on `overall_accuracy`, and a run that is given `overall_f1` has the name"):
        arguments_of(trainer, tmp_path, "overall_accuracy", selection_metric="overall_f1", task="cas-pos", kept_epoch=None, greater_is_better=True)
    # A run that says the epoch of its own score is another run than the one of the task, and so is one that is given the score of the script
    for of_the_script, given, task, kept_epoch in (
            ("accuracy", "recall", "mine-cls", "highest recall"), ("accuracy", "accuracy", "mine-cls", "highest accuracy"),
            ("weighted_f1", "weighted_f1", "mine-cls", "highest weighted_f1"), ("weighted_f1", "weighted_f1", "cas-cls", "highest weighted_f1"),
            ("overall_accuracy", "overall_f1", "mine-ner", "highest overall_f1"), ("overall_f1", "overall_f1", "cas-pos", None),
            ("overall_accuracy", "overall_f1", "quaero-ner_emea", "highest overall_f1"), ("my_score", "loss", "mine-something", "lowest loss")):
        assert arguments_of(trainer, tmp_path, of_the_script, selection_metric=given, task=task, kept_epoch=kept_epoch).metric_for_best_model == given
    # The weighted F1 of a task of one's own that has several labels, under the name of the one of one class: the same score, which its training does not
    # compute under this name. The run is not stopped for its name: its training says what it computes
    assert arguments_of(trainer, tmp_path, "f1_weighted", selection_metric="weighted_f1", task="mine-cls", kept_epoch="highest weighted_f1").metric_for_best_model == "weighted_f1"
    # A run that was given no task, as the ones of the tests of before, is stopped by nothing
    assert arguments_of(trainer, tmp_path, "accuracy", selection_metric="recall").metric_for_best_model == "recall"


def test_score_that_a_training_does_not_compute_stops_the_run_with_the_ones_that_it_computes(trainer):
    """The library fails on the name of a score that it does not find in the first evaluation: the run stops, and says the scores that its training computes."""
    evaluation = {"eval_loss": 0.7, "eval_f1_macro": 0.5, "eval_f1_weighted": 0.6, "eval_runtime": 0.2, "eval_samples_per_second": 30.0, "eval_steps_per_second": 5.0, "epoch": 1.0, "step": 3}
    run = types.SimpleNamespace(args=argparse.Namespace(task="mine-cls"))

    def of_a_run(chosen, history=({"loss": 1.2, "epoch": 1.0, "step": 3}, evaluation)):
        return types.SimpleNamespace(args=types.SimpleNamespace(metric_for_best_model=chosen), state=types.SimpleNamespace(log_history=list(history)))

    said = ("`weighted_f1` is not a score that the training of mine-cls computes on its validation set: it computes f1_macro, f1_weighted, loss. "
            "The model of a run is chosen on one of them.")
    # As the earlier versions of the library say it, then as the recent ones do
    for error in (KeyError("eval_weighted_f1"), KeyError("The `metric_for_best_model` training argument is set to 'eval_weighted_f1', which is not found in the evaluation metrics.")):
        with pytest.raises(SystemExit) as stopped:
            trainer.stop_if_not_computed(run, of_a_run("weighted_f1"), error)
        assert str(stopped.value) == said
    with pytest.raises(SystemExit) as stopped:
        trainer.stop_if_not_computed(run, of_a_run("eval_weighted_f1"), KeyError("eval_weighted_f1"))
    assert str(stopped.value) == said.replace("`weighted_f1`", "`eval_weighted_f1`")
    # Another error of this kind is not about the score of the run, and a run that chooses on nothing has no score to look for
    assert trainer.stop_if_not_computed(run, of_a_run("weighted_f1"), KeyError("something_else")) is None
    assert trainer.stop_if_not_computed(run, of_a_run("f1"), KeyError("eval_f1_weighted")) is None
    assert trainer.stop_if_not_computed(run, of_a_run(None), KeyError("eval_weighted_f1")) is None
    # The scores are the ones of the last evaluation of the training
    earlier = {**evaluation, "eval_roc": 0.5, "epoch": 0.5}
    with pytest.raises(SystemExit, match="computes on its validation set: it computes f1_macro, f1_weighted, loss. The model"):
        trainer.stop_if_not_computed(run, of_a_run("weighted_f1", history=(earlier, evaluation)), KeyError("eval_weighted_f1"))
    with pytest.raises(SystemExit, match="computes on its validation set: it computes f1_macro, f1_weighted, roc, loss. The model"):
        trainer.stop_if_not_computed(run, of_a_run("weighted_f1", history=(evaluation, earlier)), KeyError("eval_weighted_f1"))
    # A training that failed before it evaluated anything computes nothing that is known
    with pytest.raises(SystemExit, match="computes on its validation set: it computes loss. The model"):
        trainer.stop_if_not_computed(run, of_a_run("weighted_f1", history=()), KeyError("eval_weighted_f1"))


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


# ---------------------------------------------------------------------------------------------
# What the seed of a run draws while the run trains
# ---------------------------------------------------------------------------------------------

EXAMPLES, EPOCHS = 12, 4


def tiny_training(tmp_path, created_by, seed):
    """A training of a few steps, for a Trainer that `created_by` creates: the order of the examples of each epoch, and what torch is about to draw when the first batch is made.

    The model is created after the seed of the run is set, as a run does. An example is named by its
    first token, and what makes a batch writes the examples that it is given.
    """
    import hashlib

    import torch
    from transformers import BertConfig, BertForSequenceClassification, set_seed

    class Examples(torch.utils.data.Dataset):
        def __len__(self):
            return EXAMPLES

        def __getitem__(self, index):
            return {"input_ids": [index + 5, 3, 4], "attention_mask": [1, 1, 1], "labels": index % 2}

    orders, epoch, states = [], [], []

    def batch(examples):
        if not states:
            # What the training drops is drawn from here
            states.append(hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
        epoch.extend(example["input_ids"][0] - 5 for example in examples)
        if len(epoch) == EXAMPLES:
            orders.append(tuple(epoch))
            epoch.clear()
        return {name: torch.tensor([example[name] for example in examples]) for name in examples[0]}

    set_seed(seed)
    model = BertForSequenceClassification(BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, num_labels=2))
    created_by(model, Examples(), batch).train()
    assert len(orders) == EPOCHS and all(sorted(order) == list(range(EXAMPLES)) for order in orders)
    return orders, states[0]


def test_seed_of_a_run_draws_the_order_of_its_examples_and_its_dropout(trainer, tmp_path):
    """The Trainer is given the seed of the run: two runs of a task do not read their examples in the same order, and do not drop the same numbers.

    The Trainer seeds everything again when it is created, with 42 when it is given no seed: every run
    was trained with the order and the dropout of this seed. And the order of an epoch is drawn with a
    seed plus the number of the epoch: with the seeds of the runs, which follow each other, the second
    epoch of a run would be the first one of the next run.
    """
    def of_a_run(seed):
        def created(model, examples, batch):
            arguments = arguments_of(trainer, tmp_path / str(seed), "weighted_f1", seed=seed, epochs=EPOCHS, splits=("train", "test"))
            assert (arguments.seed, arguments.data_seed) == (seed, trainer.order_seed(seed))
            return trainer.create_trainer(model, arguments, examples, None, None, None, data_collator=batch)
        return tiny_training(tmp_path, created, seed)

    seeds = (0, 1, 2, 3)
    orders, states = zip(*(of_a_run(seed) for seed in seeds))
    # A run is the same when it is computed again
    assert of_a_run(1) == (orders[1], states[1])
    # What torch draws while the run trains, as what it drops, is drawn with the seed of the run: the seed of the order only draws the order
    assert states[2] == tiny_training(tmp_path, created_by_the_library(tmp_path, 2), 2)[1]
    # No epoch of a run has the order of an epoch of another run, nor of another epoch of the same run
    every = [order for of_one in orders for order in of_one]
    assert len(set(every)) == len(seeds) * EPOCHS
    # What a training drops is not drawn from the same numbers by two runs
    assert len(set(states)) == len(seeds)


def arguments_of_the_library(tmp_path, seed):
    """The arguments of a Trainer that is given a seed, and nothing for the order of its examples: as a script that uses the library alone gives them."""
    import transformers
    from packaging.version import parse
    from transformers import TrainingArguments

    strategy = "eval_strategy" if parse(transformers.__version__) >= parse("4.41") else "evaluation_strategy"
    return TrainingArguments(str(tmp_path / "checkpoints"), seed=seed, num_train_epochs=EPOCHS, per_device_train_batch_size=4, save_strategy="no",
                             report_to="none", use_cpu=True, **{strategy: "no"})


def created_by_the_library(tmp_path, seed, kind=None):
    """What creates the Trainer of the library for a tiny training, with these arguments: or a Trainer of another `kind`."""
    from transformers import Trainer

    return lambda model, examples, batch: (kind or Trainer)(model, arguments_of_the_library(tmp_path, seed), train_dataset=examples, data_collator=batch)


def test_order_of_the_examples_without_a_seed_of_its_own_is_the_one_of_the_library(trainer, tmp_path):
    """A Trainer whose arguments have no `data_seed` draws its orders as the one of the library does: with its seed, plus the number of the epoch."""
    from transformers import Trainer

    assert arguments_of_the_library(tmp_path, 5).data_seed is None and trainer.TrainerOfTheLibrary is Trainer and issubclass(trainer.Trainer, Trainer)
    of_the_run = tiny_training(tmp_path, created_by_the_library(tmp_path, 5, trainer.Trainer), 5)
    assert of_the_run == tiny_training(tmp_path, created_by_the_library(tmp_path, 5), 5)
    # The first epochs of a seed are the next ones of the seed before it: what the seed of the order of a run avoids
    assert tiny_training(tmp_path, created_by_the_library(tmp_path, 4, trainer.Trainer), 4)[0][1] == of_the_run[0][0]


def test_order_of_a_run_does_not_depend_on_what_the_libraries_read(trainer, tmp_path, monkeypatch):
    """A recent transformers gives the seed of the order to accelerate from accelerate 1.1 on, and refuses it in its arguments before: a run has the same order with both."""
    import transformers
    from packaging.version import parse

    def of_a_run(seed):
        def created(model, examples, batch):
            arguments = arguments_of(trainer, tmp_path / str(seed), "weighted_f1", seed=seed, epochs=EPOCHS, splits=("train", "test"))
            assert arguments.data_seed == trainer.order_seed(seed)
            return trainer.create_trainer(model, arguments, examples, None, None, None, data_collator=batch)
        return tiny_training(tmp_path, created, seed)

    with_the_libraries = [of_a_run(seed) for seed in (0, 1)]

    from transformers.utils import is_accelerate_available as of_the_library

    def earlier_accelerate(*version):
        """What the library asks of the version of accelerate, for an accelerate that is older than 1.1: what the one that is installed answers, but for 1.1 and after."""
        return of_the_library(*version) and not (version and parse(str(version[0])) >= parse("1.1.0"))

    for module in (transformers.training_args, transformers.trainer):
        monkeypatch.setattr(module, "is_accelerate_available", earlier_accelerate, raising=False)
    # The versions of the library that check it refuse the seed of the order among their arguments
    import inspect

    try:
        trainer.TrainingArguments(str(tmp_path / "refused"), report_to="none", data_seed=5)
        refuses = False
    except NotImplementedError:
        refuses = True
    assert refuses is ("data_seed requires Accelerate" in inspect.getsource(transformers.training_args))
    # The run is the same one: its arguments are created, its examples are in the order of its seed, and what it drops is drawn as before
    assert [of_a_run(seed) for seed in (0, 1)] == with_the_libraries
    assert not set(with_the_libraries[0][0]) & set(with_the_libraries[1][0])


def test_seed_of_the_order_of_the_examples(trainer):
    """The seed of the order of the examples is a digest of the seed of the run: the same on every machine, and far from the ones of the next seeds."""
    assert [trainer.order_seed(seed) for seed in (0, 1, 2, 3)] == [1538936595, 524556040, 2727212442, 86618533]
    # A seed of 32 bits: torch seeds what draws an order with the 32 low bits of a seed
    assert all(0 <= trainer.order_seed(seed) < 2 ** 32 for seed in range(1000)) and len({trainer.order_seed(seed) for seed in range(1000)}) == 1000
    # The seed of an order grows by one with each epoch: the ones of the first hundred seeds are farther from each other than any number of epochs
    seeds = sorted(trainer.order_seed(seed) for seed in range(100))
    assert min(second - first for first, second in zip(seeds, seeds[1:])) > 100_000
    assert trainer.order_seed(2 ** 32 - 1) not in (trainer.order_seed(0), 2 ** 32 - 1)
