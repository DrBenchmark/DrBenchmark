#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Fine-tuning for the multi-label classification tasks: several labels per example.

The datasets give the labels of an example in the column `specialities`, and as a vector
of 0 and 1 in the column `specialities_one_hot`.
"""

import logging

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from . import base
from ..metrics import multi_label, registry
from ..train import display, trainer as training

THRESHOLD_VALUE = 0.70


def toLogits(predictions, threshold=THRESHOLD_VALUE):

    sigmoid = torch.nn.Sigmoid()
    probs = sigmoid(torch.Tensor(predictions))

    y_pred = np.zeros(probs.shape)
    y_pred[np.where(probs >= threshold)] = 1

    return y_pred


def compute_metrics(p):
    preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
    return multi_label.validation(p.label_ids, toLogits(preds, THRESHOLD_VALUE))


class Task(base.Task):
    """A task that gives several labels to a text.

    Args:
        dataset: name of the dataset on the HuggingFace Hub.
        text_column: column with the text given to the model.
    """

    kind = "multi-label classification"
    model_class = AutoModelForSequenceClassification
    reference_column = "specialities"

    def __init__(self, dataset, text_column):
        self.dataset = dataset
        self.text_column = text_column
        self.inputs = {text_column: "text"}

    def encode(self, example, tokenizer, max_length, model_name=None):
        return {"inputs": dict(tokenizer(example[self.text_column], truncation=True, max_length=max_length, padding="do_not_pad"))}

    def decode(self, logits, encoded, labels):
        """The labels whose probability reaches the threshold."""
        return [label for label, predicted in zip(labels, toLogits(logits[None], THRESHOLD_VALUE)[0]) if predicted]

    def reference(self, example, labels, features=None):
        specialities = example.get("specialities")
        if specialities is None:
            return [label for label, expected in zip(labels, example["specialities_one_hot"]) if expected]
        if isinstance(specialities, str):
            specialities = [name.strip() for name in specialities.split(base.SEPARATOR) if name.strip()]
        names = base.class_names(features, "specialities") or labels
        return [base.name_of(speciality, names) for speciality in specialities]

    def metrics(self, references, predictions, labels, identifiers=None):
        def vectors(examples):
            return np.array([[float(label in example) for label in labels] for example in examples])

        return multi_label.scores(vectors(references), vectors(predictions))

    def train(self):
        text_column = self.text_column
        run = training.start(self.dataset, task=self)
        args, dataset = run.args, run.dataset
        model_name = base.model_of(args)

        labels_list = dataset["train"].features["specialities"].feature.names
        run.labels = labels_list

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, **training.code_options(args))
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=len(labels_list), problem_type="multi_label_classification", **training.code_options(args))
        base.name_outputs(model, labels_list)

        def preprocess_function(e):
            res = self.encode(e, tokenizer, args.max_position_embeddings, model_name)["inputs"]
            res["labels"] = e["specialities_one_hot"]
            return res

        dataset_train, dataset_val, dataset_test = [
            split.remove_columns([text_column, "id", "specialities"])
            for split in training.prepare_splits(run, preprocess_function, batched=False)
        ]
        for split in (dataset_train, dataset_val, dataset_test):
            split.set_format("torch")

        training_args = training.training_arguments(run, registry.MULTI_LABEL_CLASSIFICATION.checkpoint)

        trainer = training.create_trainer(model, training_args, dataset_train, dataset_val, tokenizer, compute_metrics)

        training.train(run, trainer)

        logging.info("***** Starting Evaluation *****")

        predictions, labels, _ = trainer.predict(dataset_test)

        predictions = toLogits(predictions, THRESHOLD_VALUE)

        # The scores of all the labels together, then the ones of each label
        display.scores_under("Test set, all labels:", multi_label.validation(labels, predictions))
        display.report(multi_label.report(labels, predictions, labels_list))

        training.save_results(
            run,
            trainer,
            metrics=multi_label.scores(labels, predictions),
            identifiers=list(dataset["test"]["id"]),
            real_labels=labels.tolist(),
            system_predictions=predictions.tolist(),
        )
