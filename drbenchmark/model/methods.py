"""What a run does with its model: its method, among the ones of the architecture of the model.

One entry for every run, `run`, which the script of a task calls (`TASK.train()`). The architecture
of the model, an encoder or a decoder, and the method of the run say what is done:

- `full_finetuning`, for an encoder: a head is added to the model for the task, and all its weights
  are fine-tuned. `drbenchmark.model.encoders` does it for each kind of task.
- `zero_shot`, for a decoder: the model is not trained. It is given a prompt for each example of the
  test set, and its answer is read as a prediction. `drbenchmark.model.decoders` does it.

A run that names no method has the first one of its architecture. The architecture of a model is the
one of its part of `models.yaml`; a model that the file does not have is an encoder, unless the run
says that it is a decoder. What reads the arguments of a run, `drbenchmark.train.arguments`, refuses
a method that is not one of the architecture of its model before anything is loaded: this module
loads neither the libraries that train nor a model.
"""

import sys

from .store import DECODER, ENCODER, PARTS, architecture_in_the_file

FULL_FINETUNING = "full_finetuning"
ZERO_SHOT = "zero_shot"
# The methods of each architecture: the first one is the one of a run that names none
METHODS = {ENCODER: (FULL_FINETUNING,), DECODER: (ZERO_SHOT,)}
# The methods that train nothing: a run of one of them has neither the hyper-parameters of a training nor a model to keep
WITHOUT_TRAINING = (ZERO_SHOT,)
# What a task names for the models of an architecture: an attribute of `drbenchmark.task.base.Task`
OF_THE_TASK = {ENCODER: "encoder", DECODER: "decoder"}


class NoMethod(ValueError):
    """A run cannot do what it is asked with its model: the message says what the model is, and the methods that it has."""


def a(architecture):
    """An architecture in a sentence: `an encoder`, `a decoder`."""
    return f"{'an' if architecture[0] in 'aeiou' else 'a'} {architecture}"


def architecture_for(model, asked=None):
    """The architecture of the model of a run: the one of its part of `models.yaml`, or the one that the run gives for a model that the file does not have.

    `model` is the name of the model, as `models.yaml` has it. A model that the file does not have
    is an encoder when the run does not say what it is. `NoMethod` for an architecture that is not
    one, and for the one that the file does not give to the model.
    """
    if asked is not None and asked not in METHODS:
        raise NoMethod(f"`{asked}` is not an architecture: a model is {' or '.join(a(architecture) for architecture in METHODS)}.")
    written = architecture_in_the_file(model)
    if asked is not None and written is not None and asked != written:
        part = next(part for part, architecture in PARTS.items() if architecture == written)
        raise NoMethod(f"{model} is {a(written)}: it is in the part `{part}:` of models.yaml, and cannot be {a(asked)}.")
    return asked or written or ENCODER


def method_of(model, method=None, architecture=None):
    """The method of a run for a model: the one that is asked for, or the first one of the architecture of the model.

    `model` is the name of the model, as `models.yaml` has it, and `architecture` its architecture
    when the run gives it. `NoMethod` when the method is not one of its architecture.
    """
    architecture = architecture_for(model, architecture)
    methods = METHODS[architecture]
    if method is None:
        return methods[0]
    if method not in methods:
        raise NoMethod(f"`{method}` is not a method of {model}, which is {a(architecture)}: the methods of {a(architecture)} are {', '.join(methods)}.")
    return method


def run(task):
    """Do the run that the script of a task is started for: what its method does with a model of its architecture.

    A task that has nothing for the models of this architecture stops the script, which says so.
    """
    # Imported where they are used: the arguments of a run are read by what refuses a method, which loads this module
    from ..train import arguments

    args = arguments.arguments_of_the_run()
    if getattr(task, OF_THE_TASK[args.architecture]) is None:
        sys.exit(
            f"{args.task} has nothing for {a(args.architecture)} to do: its task, {type(task).__name__}, names no module of "
            f"`drbenchmark.model.{args.architecture}s` (`{OF_THE_TASK[args.architecture]}`).")
    if args.architecture == ENCODER and args.method == FULL_FINETUNING:
        from . import encoders

        return encoders.of(task).fine_tune(task, args)
    if args.architecture == DECODER and args.method == ZERO_SHOT:
        from .decoders import in_context

        return in_context.zero_shot(task, args)
    raise NoMethod(f"`{args.method}` is not a method of {args.model}, which is {a(args.architecture)}.")
