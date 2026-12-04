#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Fine-tuning of an encoder for the token classification tasks: part-of-speech tagging and named-entity recognition."""

import json

import numpy as np
from transformers import DataCollatorForTokenClassification
from transformers import AutoTokenizer, AutoModelForTokenClassification

from . import word_by_word
from ...metrics import seqeval
from ...task import base
from ...train import display, trainer as training

# The class of `transformers` that loads an encoder which was fine-tuned for a task of this kind
MODEL_CLASS = AutoModelForTokenClassification

# The label of a word that is not in an entity. It is also the one of the words that a model
# does not read: the ones that are cut from a sentence which is too long.
OUTSIDE = "O"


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


def split_into_words(tokenizer, sentences, **options):
    """What a tokenizer makes of sentences that are lists of words: the words are split as in the text that they make.

    A byte-level tokenizer that does not add the space before a word is given the words with
    their spaces. The class of some of these tokenizers, as the one of RoBERTa, refuses words
    that are already split when it does not add this space itself (`add_prefix_space`): they
    would lose it. It is told that they have it, for the time of this call.
    """
    if not reads_the_space_before_a_word(tokenizer):
        return tokenizer(sentences, is_split_into_words=True, **options)
    sentences = [with_their_spaces(words) for words in sentences]
    refuses = getattr(tokenizer, "add_prefix_space", None) is False
    if refuses:
        tokenizer.add_prefix_space = True
    try:
        return tokenizer(sentences, is_split_into_words=True, **options)
    finally:
        if refuses:
            tokenizer.add_prefix_space = False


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

            _local = _local[0:max_length - 1]
            _local_words = _local_words[0:max_length - 1]

            _local.append(tokenizer("</s>")["input_ids"][1])
            _local_words.append(None)

            input_ids.append(_local)
            word_ids.append(_local_words)

        return {"input_ids": input_ids}, word_ids

    # The words are split as in the sentence that they make, where a space is before each of them but the first one
    tokenized_inputs = split_into_words(tokenizer, list(sentences), truncation=True, max_length=max_length, padding="do_not_pad")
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


def labelling(tokenizer, tag_column, max_length, model_name):
    """The two functions that give the sentences of a dataset to a model, with the labels of their sub-tokens: the one of what it learns, and the one of what it is scored on.

    A word gives its label to its first sub-token, and a model whose words are tokenized one by
    one learns it for every sub-token of the word. What a model is scored on is the same for every
    model: one label per word, at its first sub-token, on the validation set, which chooses the
    epoch that a run keeps, and on the test set. Scored on the labels of all its sub-tokens, such a
    model had one label too many, against the labels of the words, for each sub-token after the
    first one of a word.
    """
    every_sub_token_learns = word_by_word(model_name)

    def labelled(examples, every_sub_token=every_sub_token_learns):
        tokenized_inputs, word_ids = tokenize(tokenizer, examples["tokens"], max_length, model_name)
        tokenized_inputs["labels"] = [
            align_labels(tags, sentence_word_ids, every_sub_token)
            for tags, sentence_word_ids in zip(examples[tag_column], word_ids)
        ]
        return tokenized_inputs

    def scored(examples):
        return labelled(examples, every_sub_token=False)

    return labelled, scored


def encode(task, example, tokenizer, max_length, model_name):
    """What the model reads for an example: the sub-tokens of the words of its sentence, and the word of each of them."""
    words = list(example["tokens"])
    inputs, word_ids = tokenize(tokenizer, [words], max_length, model_name)
    return {"inputs": {name: values[0] for name, values in inputs.items()}, "word_ids": word_ids[0], "words": len(words)}


def decode(task, logits, encoded, labels):
    """One label per word: the one of its first sub-token, and `O` for a word that the model did not read."""
    predicted = np.argmax(logits, axis=-1)
    prediction = [OUTSIDE] * encoded["words"]
    seen = set()
    for position, word in enumerate(encoded["word_ids"]):
        if word is not None and word not in seen:
            seen.add(word)
            prediction[word] = labels[predicted[position]]
    return prediction


def fine_tune(task, args=None):
    """Fine-tune an encoder for the task, evaluate it on the test set and write the results of the run.

    `args` are the arguments of the run, when what starts it read them: the ones of the command line otherwise.
    """
    tag_column = task.tag_column
    run = training.start(task.dataset, task=task, args=args)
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

    if word_by_word(model_name) and not args.max_position_embeddings:
        args.max_position_embeddings = tokenizer.model_max_length

    # What the model learns, and what it is scored on: the labels of the words, whatever it learns
    tokenize_and_align_labels, with_the_labels_of_the_words = labelling(tokenizer, tag_column, args.max_position_embeddings, model_name)
    train_tokenized_datasets, validation_tokenized_datasets, test_tokenized_datasets = training.prepare_splits(
        run, tokenize_and_align_labels, scored=with_the_labels_of_the_words, batched=True, keep_in_memory=True,
    )
    if "label" in dataset["train"].column_names:
        # A column of labels for another task (PxCorpus) would be taken for the tags of the tokens
        train_tokenized_datasets = train_tokenized_datasets.remove_columns(["label"])
        if validation_tokenized_datasets is not None:
            validation_tokenized_datasets = validation_tokenized_datasets.remove_columns(["label"])
        test_tokenized_datasets = test_tokenized_datasets.remove_columns(["label"])

    training_args = training.training_arguments(run, task.metric_for_best_model, greater_is_better=True)

    data_collator = DataCollatorForTokenClassification(tokenizer)

    def compute_metrics(p):
        # Beware : The labels here might be truncated according to `model_max_length`
        # These are the training metrics, not the final metrics.

        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)

        true_predictions = [[label_list[p] for (p, l) in zip(prediction, label) if l != -100] for prediction, label in zip(predictions, labels)]
        true_labels = [[label_list[l] for (p, l) in zip(prediction, label) if l != -100] for prediction, label in zip(predictions, labels)]

        results = seqeval.scores(true_labels, true_predictions)

        # The scores of all the entities, under the names that they have for the test set, then the average of the F1 of their types
        return {**{name: results[name] for name in seqeval.OVERALL}, "macro_f1": seqeval.macro_f1(results)}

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
