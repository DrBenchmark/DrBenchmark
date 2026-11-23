"""What a decoder does for each kind of task: it is given a prompt for an example, and its answer is read as a prediction.

A decoder is a model that generates a text, as the large language models. Nothing is added to it
for a task: a run asks it something for each example of the test set, and reads the prediction in
what it answers. One module for each kind of task, with what tells it from the other kinds:
`read`, the prediction that an answer gives, and `REFERENCE`, how the answer of an example is
written when a run shows examples to the model.

- `multiple_choice`: the letters of the right answers of a question
- `sequence_classification`: the name of the class of an example

What the kinds share is in three modules:

- `prompts`: the prompts of a task, which are written in a file of its recipe
- `generation`: the model as it is loaded, the text that it is given for a prompt, and what it generates
- `in_context`: the run of a method that trains nothing: `zero_shot`, `one_shot` and `few_shot`
"""

import importlib


def of(task):
    """The module that has what a decoder does for a task: the one that its kind names, `Task.decoder`."""
    if task.decoder is None:
        raise NotImplementedError(f"{type(task).__name__} does not name what a decoder does for it: `decoder`, a module of `drbenchmark.model.decoders`")
    return importlib.import_module(f"{__name__}.{task.decoder}")
