#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Fine-tuning for the semantic textual similarity tasks: a score between 0 and 5 for a pair of sentences."""

import logging

import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from . import base
from ..metrics import registry, similarity
from ..train import trainer as training


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    return similarity.validation(labels, predictions)


class Task(base.Task):
    """A task that gives a similarity score to a pair of sentences.

    Args:
        dataset: name of the dataset on the HuggingFace Hub.
        text_columns: the two columns with the sentences to compare.
        label_column: column with the similarity score.
    """

    kind = "semantic textual similarity"
    model_class = AutoModelForSequenceClassification

    def __init__(self, dataset, text_columns, label_column):
        self.dataset = dataset
        self.text_columns = text_columns
        self.inputs = {column: "text" for column in text_columns}
        self.label_column = label_column
        self.reference_column = label_column

    def encode(self, example, tokenizer, max_length, model_name=None):
        first_column, second_column = self.text_columns
        first, between, last = base.tokens_of_a_text(tokenizer)
        text = f"{first} {example[first_column]} {between}  {example[second_column]} {last}"
        return {"inputs": dict(tokenizer(text, truncation=True, max_length=max_length, padding="do_not_pad")), "text": text}

    def decode(self, logits, encoded, labels):
        return float(np.reshape(logits, -1)[0])

    def reference(self, example, labels, features=None):
        return float(example[self.label_column])

    def metrics(self, references, predictions, labels, identifiers=None):
        if identifiers is None:
            identifiers = range(len(references))
        # The numbers of a run have 32 bits: its scores are computed with them
        return similarity.scores(list(identifiers), np.asarray(references, dtype=np.float32), np.asarray(predictions, dtype=np.float32))

    def train(self):
        run = training.start(self.dataset, task=self)
        args, dataset = run.args, run.dataset
        model_name = base.model_of(args)

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, **training.code_options(args))
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1, **training.code_options(args))

        def preprocess_function(e):

            encoded = self.encode(e, tokenizer, args.max_position_embeddings, model_name)

            res = encoded["inputs"]
            res["text"] = encoded["text"]

            res["label"] = float(e[self.label_column])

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

        logging.info("***** Starting Evaluation *****")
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
