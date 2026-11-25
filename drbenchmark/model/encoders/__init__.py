"""What an encoder does for each kind of task: what it reads for an example, what it predicts, and its fine-tuning.

An encoder is BERT, or a model that was built after it. A head is added to it for a task, and all
its weights are fine-tuned. One module for each kind of task:

- `token_classification`: a label for each word of a sentence
- `sequence_classification`: one class for an example, and the questions whose answers are chosen
  among the ones that they give, whose classes are the sets of their right answers
- `multi_label_classification`: several labels for an example
- `regression`: a similarity score for a pair of sentences

Each module has the class of `transformers` that loads a model of its kind, `MODEL_CLASS`, and
three functions that are given the task: `encode`, what the model reads for an example, `decode`,
the prediction for what the model gives, and `fine_tune`, the run that the script of a task does.

This module does not load the libraries that train: what reads the arguments of a run asks it
which models are given the words of a sentence one by one.
"""

import importlib


def word_by_word(model_name):
    """Whether the words of a sentence are tokenized one by one.

    The tokenizer of FlauBERT does not say which word a sub-token comes from.
    """
    return "flaubert" in model_name.lower()


def of(task):
    """The module that has what an encoder does for a task: the one that its kind names, `Task.encoder`."""
    if task.encoder is None:
        raise NotImplementedError(f"{type(task).__name__} does not name what an encoder does for it: `encoder`, a module of `drbenchmark.model.encoders`")
    return importlib.import_module(f"{__name__}.{task.encoder}")
