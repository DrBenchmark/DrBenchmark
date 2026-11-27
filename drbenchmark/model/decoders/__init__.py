"""What a decoder does for each kind of task: it is given a prompt for an example, and its answer is read as a prediction.

A decoder is a model that generates a text, as the large language models. Nothing is added to it
for a task: a run asks it something for each example of the test set, and reads the prediction in
what it answers. One module for each kind of task, with what tells it from the other kinds:
`read`, the prediction that an answer gives, and `REFERENCE`, how the answer of an example is
written when a run shows examples to the model, or teaches it its answers.

- `multiple_choice`: the letters of the right answers of a question
- `sequence_classification`: the name of the class of an example
- `multi_label_classification`: the names of the classes of an example
- `regression`: a similarity score
- `token_classification`: the label of each word of a sentence

A module may also say what the other kinds do not need: `values`, what the template of an answer
is given besides the example; `same`, whether a prediction is what should be predicted; `in_results`,
how a prediction is written in the results of a run; `max_new_tokens`, the number of tokens that
an answer may have for an example; and `classes`, what an example counts for when the examples
that a run shows are balanced. The functions of this module give what a module says, or what a
kind does without it.

What the kinds share is in five modules:

- `prompts`: the prompts of a task, which are written in a file of its recipe
- `generation`: the model as it is loaded, the text that it is given for a prompt, and what it generates
- `shots`: the examples of the training set that a run shows to its model, and how it chooses them
- `in_context`: the run of a method that trains nothing: `zero_shot`, `one_shot` and `few_shot`
- `fine_tuning`: the run of a method that trains the model first: `full_finetuning`, `lora`, `qlora` and `dora`
"""

import importlib


def of(task):
    """The module that has what a decoder does for a task: the one that its kind names, `Task.decoder`."""
    if task.decoder is None:
        raise NotImplementedError(f"{type(task).__name__} does not name what a decoder does for it: `decoder`, a module of `drbenchmark.model.decoders`")
    return importlib.import_module(f"{__name__}.{task.decoder}")


def values(task, example, reference):
    """What the template of the answer of an example is given besides the columns of the example: nothing for most kinds."""
    kind = of(task)
    return kind.values(task, example, reference) if hasattr(kind, "values") else {}


def same(task, prediction, reference):
    """Whether a prediction is what should be predicted for an example, as an answer that is read gives it."""
    kind = of(task)
    return kind.same(prediction, reference) if hasattr(kind, "same") else prediction == reference


def in_results(task, value, labels):
    """What should be predicted for an example, or its prediction, as the results of a run have it: as it is for most kinds. None stays None."""
    kind = of(task)
    return kind.in_results(value, labels) if value is not None and hasattr(kind, "in_results") else value


def max_new_tokens(task, prompt, example):
    """The number of tokens that a model may generate for an example: the one of the prompt, or more for a kind whose answers are as long as the example."""
    kind = of(task)
    return kind.max_new_tokens(task, prompt, example) if hasattr(kind, "max_new_tokens") else prompt.max_new_tokens
