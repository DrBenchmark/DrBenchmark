#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Fine-tuning for the multi-class classification tasks: one label per example."""

import logging

import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from . import base
from ..metrics import classification, registry
from ..train import display, trainer as training


def compute_metrics(pred):
    return classification.validation(pred.label_ids, pred.predictions.argmax(-1))


class Task(base.Task):
    """A task that gives one class to an example.

    Args:
        dataset: name of the dataset on the HuggingFace Hub.
        build_text: function `(example, tokenizer) -> str` that returns the text given to the model.
        inputs: the columns of an example that `build_text` reads: {column: "text" or "words"}.
        label_column: column with the class of the examples.
        id_column: column with the identifier of the examples.
    """

    kind = "classification"
    model_class = AutoModelForSequenceClassification

    def __init__(self, dataset, build_text, inputs, label_column="label", id_column="id"):
        self.dataset = dataset
        self.build_text = build_text
        self.inputs = inputs
        self.label_column = label_column
        self.reference_column = label_column
        self.id_column = id_column

    def label_names(self, dataset):
        """Names of the classes: the outputs of the model, in their order."""
        return dataset["train"].features[self.label_column].names

    def target(self, example, labels, features):
        """Number of the class of an example of the dataset: what the model learns."""
        return example[self.label_column]

    def encode(self, example, tokenizer, max_length, model_name=None):
        text = self.build_text(example, tokenizer)
        return {"inputs": dict(tokenizer(text, truncation=True, max_length=max_length, padding="do_not_pad")), "text": text}

    def decode(self, logits, encoded, labels):
        return labels[int(np.argmax(logits))]

    def reference(self, example, labels, features=None):
        return base.name_of(example[self.label_column], base.class_names(features, self.label_column) or labels)

    def metrics(self, references, predictions, labels, identifiers=None):
        return classification.scores([labels.index(reference) for reference in references], [labels.index(prediction) for prediction in predictions])

    def validation(self, labels):
        """The function that a training calls at each epoch, with what the model gives for the validation set: its scores, {name: score}."""
        return compute_metrics

    def results(self, references, predictions, labels):
        """What a run writes, from the classes of the test set given by their numbers: its scores, the references and the predictions."""
        display.report(classification.report(references, predictions, labels))
        return classification.scores(references, predictions), references.tolist(), predictions.tolist()

    def train(self):
        run = training.start(self.dataset, task=self)
        args, dataset = run.args, run.dataset
        features = dataset["train"].features
        model_name = base.model_of(args)

        labels_list = self.label_names(dataset)
        run.labels = labels_list

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, **training.code_options(args))
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=len(labels_list), **training.code_options(args))
        base.name_outputs(model, labels_list)

        def preprocess_function(e):

            encoded = self.encode(e, tokenizer, args.max_position_embeddings, model_name)

            res = encoded["inputs"]
            res["text"] = encoded["text"]

            res["label"] = self.target(e, labels_list, features)

            return res

        dataset_train, dataset_val, dataset_test = [
            split.remove_columns(["text"])
            for split in training.prepare_splits(run, preprocess_function, batched=False)
        ]
        for split in (dataset_train, dataset_val, dataset_test):
            split.set_format("torch")

        training_args = training.training_arguments(run, registry.CLASSIFICATION.checkpoint)

        trainer = training.create_trainer(model, training_args, dataset_train, dataset_val, tokenizer, self.validation(labels_list))

        training.train(run, trainer)

        logging.info("***** Starting Evaluation *****")
        predictions, labels, _ = trainer.predict(dataset_test)
        predictions = np.argmax(predictions, axis=1)

        metrics, real_labels, system_predictions = self.results(labels, predictions, labels_list)

        training.save_results(
            run,
            trainer,
            metrics=metrics,
            identifiers=list(dataset["test"][self.id_column]),
            real_labels=real_labels,
            system_predictions=system_predictions,
        )
