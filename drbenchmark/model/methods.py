"""What a run does with its model: its method, among the ones of the architecture of the model.

One entry for every run, `run`, which the script of a task calls (`TASK.train()`). The architecture
of the model, an encoder or a decoder, and the method of the run say what is done:

- `full_finetuning`, for an encoder: a head is added to the model for the task, and all its weights
  are fine-tuned. `drbenchmark.model.encoders` does it for each kind of task.

A run that names no method has the first one of its architecture. What reads the arguments of a
run, `drbenchmark.train.arguments`, refuses a method that is not one of the architecture of its model
before anything is loaded: this module loads neither the libraries that train nor a model.
"""

from .store import DECODER, ENCODER, architecture_of

FULL_FINETUNING = "full_finetuning"
# The methods of each architecture: the first one is the one of a run that names none
METHODS = {ENCODER: (FULL_FINETUNING,), DECODER: ()}


class NoMethod(ValueError):
    """A run cannot do what it is asked with its model: the message says what the model is, and the methods that it has."""


def a(architecture):
    """An architecture in a sentence: `an encoder`, `a decoder`."""
    return f"{'an' if architecture[0] in 'aeiou' else 'a'} {architecture}"


def method_of(model, method=None):
    """The method of a run for a model: the one that is asked for, or the first one of the architecture of the model.

    `model` is the name of the model, as `models.yaml` has it. `NoMethod` when the method is not one
    of its architecture, or when its architecture has none.
    """
    architecture = architecture_of(model)
    methods = METHODS[architecture]
    if not methods:
        raise NoMethod(f"{model} is {a(architecture)}: a run has no method for {a(architecture)}.")
    if method is None:
        return methods[0]
    if method not in methods:
        raise NoMethod(f"`{method}` is not a method of {model}, which is {a(architecture)}: the methods of {a(architecture)} are {', '.join(methods)}.")
    return method


def run(task):
    """Do the run that the script of a task is started for: what its method does with a model of its architecture."""
    # Imported where they are used: the arguments of a run are read by what refuses a method, which loads this module
    from ..train import arguments
    from . import encoders

    args = arguments.arguments_of_the_run()
    architecture = architecture_of(args.model)
    if architecture == ENCODER and args.method == FULL_FINETUNING:
        return encoders.of(task).fine_tune(task, args)
    raise NoMethod(f"`{args.method}` is not a method of {args.model}, which is {a(architecture)}.")
