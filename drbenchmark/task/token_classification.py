#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Fine-tuning for the token classification tasks: part-of-speech tagging and named-entity recognition."""

import json
import logging

import numpy as np
from transformers import DataCollatorForTokenClassification
from transformers import AutoTokenizer, AutoModelForTokenClassification

from . import base
from ..metrics import registry, seqeval
from ..train import display, trainer as training

# The label of a word that is not in an entity. It is also the one of the words that a model
# does not read: the ones that are cut from a sentence which is too long.
OUTSIDE = "O"


def word_by_word(model_name):
    """Whether the words of a sentence are tokenized one by one.

    The tokenizer of FlauBERT does not say which word a sub-token comes from.
    """
    return "flaubert" in model_name.lower()


def reads_the_space_before_a_word(tokenizer):
    """Whether a tokenizer writes the space that is before a word in the first sub-token of this word, without adding one itself.

    A byte-level tokenizer, as the one of GPT-2, does: the ones of ModernBERT and of EuroBERT are
    such tokenizers. In a text, `patient` after a space is the token `Ġpatient`. Given alone, it
    is `patient`: another token, or several, which the model seldom read in this place when it was
    pre-trained. The other tokenizers split a word that is given alone as they split it in a text.
    """
    pre_tokenizer = getattr(getattr(tokenizer, "backend_tokenizer", None), "pre_tokenizer", None)
    if pre_tokenizer is None:
        # A tokenizer that is written in Python, or one that splits nothing before its model
        return False
    try:
        state = json.loads(pre_tokenizer.__getstate__())
    except Exception:
        # A pre-tokenizer of one's own, which does not describe itself
        return False
    parts = (state.get("pretokenizers") or []) if state.get("type") == "Sequence" else [state]
    return any(part.get("type") == "ByteLevel" and not part.get("add_prefix_space") for part in parts)


def with_their_spaces(words):
    """The words of a sentence, each one but the first with the space that is before it in the text that they make."""
    words = list(words)
    return words[:1] + [" " + word if word else word for word in words[1:]]


def tokenize(tokenizer, sentences, max_length, model_name):
    """Tokenize sentences that are lists of words, for the model named `model_name`.

    Returns what is given to the model for the sentences, and for each sentence the word of
    each of its sub-tokens: its number in the sentence, or None for a token that the tokenizer adds.
    """
    if word_by_word(model_name):
        max_length = max_length or tokenizer.model_max_length
        input_ids, word_ids = [], []

        for words in sentences:

            _local = [tokenizer("<s>")["input_ids"][1]]
            _local_words = [None]

            for index, word in enumerate(words):
                tokens_word = tokenizer(word)["input_ids"][1:-1]
                _local.extend(tokens_word)
                _local_words.extend([index] * len(tokens_word))

            if len(_local) > 250:
                logging.info(f">> {len(_local)}")

            _local = _local[0:max_length - 1]
            _local_words = _local_words[0:max_length - 1]

            _local.append(tokenizer("</s>")["input_ids"][1])
            _local_words.append(None)

            input_ids.append(_local)
            word_ids.append(_local_words)

        return {"input_ids": input_ids}, word_ids

    sentences = list(sentences)
    if reads_the_space_before_a_word(tokenizer):
        # The words are split as in the sentence that they make, where a space is before each of them but the first one
        sentences = [with_their_spaces(words) for words in sentences]
    tokenized_inputs = tokenizer(sentences, truncation=True, max_length=max_length, padding="do_not_pad", is_split_into_words=True)
    return tokenized_inputs, [tokenized_inputs.word_ids(batch_index=i) for i in range(len(tokenized_inputs["input_ids"]))]


def align_labels(tags, word_ids, label_all_tokens):
    """Labels of the sub-tokens of a sentence, from the tags of its words: -100 where the model does not learn one.

    A word gives its tag to its first sub-token, or to all of them with `label_all_tokens`.
    """
    label_ids = []
    previous_word_idx = None

    for word_idx in word_ids:

        if word_idx is None:
            label_ids.append(-100)

        elif word_idx != previous_word_idx:
            label_ids.append(tags[word_idx])

        else:
            label_ids.append(tags[word_idx] if label_all_tokens else -100)

        previous_word_idx = word_idx

    return label_ids


class Task(base.Task):
    """A task that gives a label to each word of a sentence.

    Args:
        dataset: name of the corpus: the one of its dataset on the HuggingFace Hub.
        tag_column: column with the tags of the tokens.
        metric_for_best_model: metric computed on the validation set to choose the best
            checkpoint: "f1", "accuracy", "precision", "recall" or "macro_f1".
    """

    kind = "token classification"
    model_class = AutoModelForTokenClassification
    inputs = {"tokens": "words"}
    word_labels = True

    def __init__(self, dataset, tag_column="ner_tags", metric_for_best_model=registry.TOKEN_CLASSIFICATION.checkpoint):
        self.dataset = dataset
        self.tag_column = tag_column
        self.reference_column = tag_column
        self.metric_for_best_model = metric_for_best_model

    def encode(self, example, tokenizer, max_length, model_name):
        words = list(example["tokens"])
        inputs, word_ids = tokenize(tokenizer, [words], max_length, model_name)
        return {"inputs": {name: values[0] for name, values in inputs.items()}, "word_ids": word_ids[0], "words": len(words)}

    def decode(self, logits, encoded, labels):
        """One label per word: the one of its first sub-token, and `O` for a word that the model did not read."""
        predicted = np.argmax(logits, axis=-1)
        prediction = [OUTSIDE] * encoded["words"]
        seen = set()
        for position, word in enumerate(encoded["word_ids"]):
            if word is not None and word not in seen:
                seen.add(word)
                prediction[word] = labels[predicted[position]]
        return prediction

    def reference(self, example, labels, features=None):
        names = base.class_names(features, self.tag_column) or labels
        return [base.name_of(tag, names) for tag in example[self.tag_column]]

    def metrics(self, references, predictions, labels, identifiers=None):
        return seqeval.scores(references, predictions)

    def train(self):
        tag_column = self.tag_column
        run = training.start(self.dataset, task=self)
        args, dataset = run.args, run.dataset
        model_name = base.model_of(args)

        try:
            label_list = dataset["train"].features[tag_column].feature.names
        except AttributeError:
            # For datasets<4
            label_list = dataset["train"].features[tag_column][0].names
        run.labels = label_list

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, **training.code_options(args))

        model = AutoModelForTokenClassification.from_pretrained(args.model_name, num_labels=len(label_list), **training.code_options(args))
        base.name_outputs(model, label_list)

        # Every sub-token of a word learns its label when the words are tokenized one by one
        label_all_tokens = word_by_word(model_name)
        if label_all_tokens and not args.max_position_embeddings:
            args.max_position_embeddings = tokenizer.model_max_length

        def tokenize_and_align_labels(examples):
            tokenized_inputs, word_ids = tokenize(tokenizer, examples["tokens"], args.max_position_embeddings, model_name)
            tokenized_inputs["labels"] = [
                align_labels(tags, sentence_word_ids, label_all_tokens)
                for tags, sentence_word_ids in zip(examples[tag_column], word_ids)
            ]
            return tokenized_inputs

        train_tokenized_datasets, validation_tokenized_datasets, test_tokenized_datasets = training.prepare_splits(
            run, tokenize_and_align_labels, batched=True, keep_in_memory=True,
        )
        if "label" in dataset["train"].column_names:
            # A column of labels for another task (PxCorpus) would be taken for the tags of the tokens
            train_tokenized_datasets = train_tokenized_datasets.remove_columns(["label"])
            validation_tokenized_datasets = validation_tokenized_datasets.remove_columns(["label"])
            test_tokenized_datasets = test_tokenized_datasets.remove_columns(["label"])

        training_args = training.training_arguments(run, self.metric_for_best_model, greater_is_better=True)

        data_collator = DataCollatorForTokenClassification(tokenizer)

        def compute_metrics(p):
            # Beware : The labels here might be truncated according to `model_max_length`
            # These are the training metrics, not the final metrics.

            predictions, labels = p
            predictions = np.argmax(predictions, axis=2)

            true_predictions = [[label_list[p] for (p, l) in zip(prediction, label) if l != -100] for prediction, label in zip(predictions, labels)]
            true_labels = [[label_list[l] for (p, l) in zip(prediction, label) if l != -100] for prediction, label in zip(predictions, labels)]

            results = seqeval.scores(true_labels, true_predictions)

            return {"precision": results["overall_precision"], "recall": results["overall_recall"], "f1": results["overall_f1"], "accuracy": results["overall_accuracy"], "macro_f1": seqeval.macro_f1(results)}

        trainer = training.create_trainer(
            model,
            training_args,
            train_tokenized_datasets,
            validation_tokenized_datasets,
            tokenizer,
            compute_metrics,
            data_collator=data_collator,
        )

        training.train(run, trainer)

        logging.info("***** Starting Evaluation *****")

        predictions, labels, _ = trainer.predict(test_tokenized_datasets)
        predictions = np.argmax(predictions, axis=2)

        # Convert predictions at the subtoken level to token level
        _true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        # We might have truncated the labels in `tokenize_and_align_labels`
        # We retrieve the untruncated labels
        _true_labels = [[label_list[label] for label in doc] for doc in test_tokenized_datasets[tag_column]]
        # We pad the predictions with 'O' to match untruncated labels
        _true_predictions = [p + [OUTSIDE] * (len(l) - len(p)) for p, l in zip(_true_predictions, _true_labels)]

        cr_metric = seqeval.scores(_true_labels, _true_predictions)
        display.scores_of_types(cr_metric)

        training.save_results(
            run,
            trainer,
            metrics=cr_metric,
            identifiers=list(dataset["test"]["id"]),
            real_labels=_true_labels,
            system_predictions=_true_predictions,
        )
