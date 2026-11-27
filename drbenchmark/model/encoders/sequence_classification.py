#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Fine-tuning of an encoder for the multi-class classification tasks: one label per example."""

import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from ...metrics import classification, registry
from ...task import base
from ...train import trainer as training

# The class of `transformers` that loads an encoder which was fine-tuned for a task of this kind
MODEL_CLASS = AutoModelForSequenceClassification


def compute_metrics(pred):
    return classification.validation(pred.label_ids, pred.predictions.argmax(-1))


def encode(task, example, tokenizer, max_length, model_name=None):
    """What the model reads for an example: the text that the task builds, as the tokenizer splits it."""
    text = task.build_text(example, tokenizer)
    return {"inputs": dict(tokenizer(text, truncation=True, max_length=max_length, padding="do_not_pad")), "text": text}


def decode(task, logits, encoded, labels):
    """The class that the model gives its highest score to."""
    return labels[int(np.argmax(logits))]


def fine_tune(task, args=None):
    """Fine-tune an encoder for the task, evaluate it on the test set and write the results of the run.

    `args` are the arguments of the run, when what starts it read them: the ones of the command line otherwise.
    """
    run = training.start(task.dataset, task=task, args=args)
    args, dataset = run.args, run.dataset
    features = dataset["train"].features
    model_name = base.model_of(args)

    labels_list = task.label_names(dataset)
    run.labels = labels_list

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, **training.code_options(args))
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=len(labels_list), **training.code_options(args))
    base.name_outputs(model, labels_list)

    def preprocess_function(e):

        encoded = task.encode(e, tokenizer, args.max_position_embeddings, model_name)

        res = encoded["inputs"]
        res["text"] = encoded["text"]

        res["label"] = task.target(e, labels_list, features)

        return res

    dataset_train, dataset_val, dataset_test = [
        split.remove_columns(["text"])
        for split in training.prepare_splits(run, preprocess_function, batched=False)
    ]
    for split in (dataset_train, dataset_val, dataset_test):
        split.set_format("torch")

    # The score of the kind of the task: the weighted F1 of a classification, and the accuracy of the questions that are answered
    # as classes are, which is their exact match ratio
    kind = registry.kind_of(args.task or "") or registry.CLASSIFICATION
    training_args = training.training_arguments(run, kind.checkpoint)

    trainer = training.create_trainer(model, training_args, dataset_train, dataset_val, tokenizer, task.validation(labels_list))

    training.train(run, trainer)

    predictions, labels, _ = trainer.predict(dataset_test)
    predictions = np.argmax(predictions, axis=1)

    metrics, real_labels, system_predictions = task.results(labels, predictions, labels_list)

    training.save_results(
        run,
        trainer,
        metrics=metrics,
        identifiers=list(dataset["test"][task.id_column]),
        real_labels=real_labels,
        system_predictions=system_predictions,
    )
