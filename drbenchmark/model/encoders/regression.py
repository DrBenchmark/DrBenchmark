#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Fine-tuning of an encoder for the semantic textual similarity tasks: a score between 0 and 5 for a pair of sentences."""

import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from ...metrics import registry, similarity
from ...task import base
from ...train import trainer as training

# The class of `transformers` that loads an encoder which was fine-tuned for a task of this kind
MODEL_CLASS = AutoModelForSequenceClassification


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    return similarity.validation(labels, predictions)


def encode(task, example, tokenizer, max_length, model_name=None):
    """What the model reads for an example: its two sentences in one text, with the special tokens of the tokenizer."""
    first_column, second_column = task.text_columns
    first, between, last = base.tokens_of_a_text(tokenizer)
    text = f"{first} {example[first_column]} {between}  {example[second_column]} {last}"
    return {"inputs": dict(tokenizer(text, truncation=True, max_length=max_length, padding="do_not_pad")), "text": text}


def decode(task, logits, encoded, labels):
    """The score that the model gives."""
    return float(np.reshape(logits, -1)[0])


def fine_tune(task, args=None):
    """Fine-tune an encoder for the task, evaluate it on the test set and write the results of the run.

    `args` are the arguments of the run, when what starts it read them: the ones of the command line otherwise.
    """
    run = training.start(task.dataset, task=task, args=args)
    args, dataset = run.args, run.dataset
    model_name = base.model_of(args)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, **training.code_options(args))
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1, **training.code_options(args))

    def preprocess_function(e):

        encoded = task.encode(e, tokenizer, args.max_position_embeddings, model_name)

        res = encoded["inputs"]
        res["text"] = encoded["text"]

        res["label"] = float(e[task.label_column])

        return res

    dataset_train, dataset_val, dataset_test = [
        split.remove_columns(["text"])
        for split in training.prepare_splits(run, preprocess_function, batched=False)
    ]
    for split in (dataset_train, dataset_val, dataset_test):
        split.set_format("torch")
    dataset_test_ids = list(dataset["test"]["id"])

    training_args = training.training_arguments(run, registry.SIMILARITY.checkpoint)

    trainer = training.create_trainer(model, training_args, dataset_train, dataset_val, tokenizer, compute_metrics)

    training.train(run, trainer)

    _predictions, _labels, _ = trainer.predict(dataset_test)
    _predictions = _predictions.reshape(-1)

    training.save_results(
        run,
        trainer,
        metrics=similarity.scores(dataset_test_ids, _labels, _predictions),
        identifiers=dataset_test_ids,
        real_labels=_labels.tolist(),
        system_predictions=[p for p in _predictions.tolist()],
    )
