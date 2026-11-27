"""What a run does with its model: its method, among the ones of the architecture of the model.

One entry for every run, `run`, which the script of a task calls (`TASK.train()`). The architecture
of the model, an encoder or a decoder, and the method of the run say what is done:

- `full_finetuning`, for an encoder: a head is added to the model for the task, and all its weights
  are fine-tuned. `drbenchmark.model.encoders` does it for each kind of task.
- `zero_shot`, for a decoder: the model is not trained. It is given a prompt for each example of the
  test set, and its answer is read as a prediction. `drbenchmark.model.decoders` does it.
- `one_shot` and `few_shot`, for a decoder: the same, after examples of the training set with their
  answers, which the model is shown before each example of the test set. One example, or the number
  that the run gives (`--shots`), chosen as the run says (`--shot_selection`): with its seed, so
  that the classes are balanced, or the closest ones to each example for an encoder.
- `full_finetuning`, `lora`, `qlora` and `dora`, for a decoder: the model first learns to write the
  answer of each example of the training set after its prompt. All its weights are trained, or small
  matrices that are added to its layers (LoRA), on the weights as they are or loaded in 4 bits
  (QLoRA), or with a magnitude for each output of a layer, which is trained with them (DoRA).
  `drbenchmark.model.decoders.fine_tuning` does it.

A run that names no method has the first one of its architecture. The architecture of a model is the
one of its part of `models.yaml`; a model that the file does not have is an encoder, unless the run
says that it is a decoder. What reads the arguments of a run, `drbenchmark.train.arguments`, refuses
a method that is not one of the architecture of its model before anything is loaded: this module
loads neither the libraries that train nor a model.
"""

import sys

from .store import DECODER, ENCODER, PARTS, architecture_in_the_file

FULL_FINETUNING = "full_finetuning"
ZERO_SHOT, ONE_SHOT, FEW_SHOT = "zero_shot", "one_shot", "few_shot"
LORA, QLORA, DORA = "lora", "qlora", "dora"
# The methods of each architecture: the first one is the one of a run that names none
METHODS = {ENCODER: (FULL_FINETUNING,), DECODER: (ZERO_SHOT, ONE_SHOT, FEW_SHOT, FULL_FINETUNING, LORA, QLORA, DORA)}
# The methods that train nothing: a run of one of them has neither the hyper-parameters of a training nor a model to keep
WITHOUT_TRAINING = (ZERO_SHOT, ONE_SHOT, FEW_SHOT)
# The examples of the training set that a `few_shot` run shows to its model, when it does not say how many
FEW_SHOTS = 5
# How a run chooses the examples that it shows, in the training set. `random`: with its seed, the same ones before every
# example of the test set. `balanced`: so that each class has as many examples as the other ones, the same ones before
# every example too. `semantic`: for each example of the test set, the ones that are the closest to it for an encoder.
# The first one is the choice of a run that names none
RANDOM, BALANCED, SEMANTIC = "random", "balanced", "semantic"
SELECTIONS = (RANDOM, BALANCED, SEMANTIC)
# The encoder that says which examples are the closest, when a `semantic` run names none: a model of `models.yaml`
SHOT_ENCODER = "Dr-BERT/DrBERT-7GB"
# The methods that train small matrices which are added to the layers of a model, and what says how: their rank, what
# they are multiplied by (`lora_alpha / lora_r`), and the proportion of their inputs that a training drops
WITH_ADAPTERS = (LORA, QLORA, DORA)
ADAPTERS = {"lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05}
# The hyper-parameters of the training of a decoder, when neither `config.yaml` nor the command line gives them: the ones
# of the YAML file of a task are the ones of the fine-tuning of an encoder. A few epochs, on batches of 4 x 4 examples; all
# the weights are trained with the learning rate of an encoder, and the small matrices of LoRA with a larger one
TRAINING_OF_A_DECODER = {"epochs": 3, "batch_size": 4, "gradient_accumulation_steps": 4, "learning_rate": 2e-5, "weight_decay": 0.0}
LEARNING_RATE_OF_ADAPTERS = 2e-4
# The methods whose training is the one of one GPU, whatever the run is given: several GPUs share the other trainings
# (`--strategy ddp`). The weights of `qlora` are loaded in 4 bits on the GPU itself, and are not moved
ON_ONE_GPU = (QLORA,)
# What a task names for the models of an architecture: an attribute of `drbenchmark.task.base.Task`
OF_THE_TASK = {ENCODER: "encoder", DECODER: "decoder"}


class NoMethod(ValueError):
    """A run cannot do what it is asked with its model: the message says what the model is, and the methods that it has."""


def a(architecture):
    """An architecture in a sentence: `an encoder`, `a decoder`."""
    return f"{'an' if architecture[0] in 'aeiou' else 'a'} {architecture}"


def architecture_for(model, asked=None, typed=True):
    """The architecture of the model of a run: the one of its part of `models.yaml`, or the one that the run gives for a model that the file does not have.

    `model` is the name of the model, as `models.yaml` has it. A model that the file does not have
    is an encoder when the run does not say what it is. `NoMethod` for an architecture that is not
    one, and for the one that the file does not give to the model.

    `typed` is whether the run itself asks for this architecture, on its command line. What a YAML
    file gives to every run is for the runs that use it: an architecture, for the models that
    `models.yaml` does not have.
    """
    if asked is not None and asked not in METHODS:
        raise NoMethod(f"`{asked}` is not an architecture: a model is {' or '.join(a(architecture) for architecture in METHODS)}.")
    written = architecture_in_the_file(model)
    if asked is not None and written is not None and asked != written:
        if not typed:
            return written
        part = next(part for part, architecture in PARTS.items() if architecture == written)
        raise NoMethod(f"{model} is {a(written)}: it is in the part `{part}:` of models.yaml, and cannot be {a(asked)}.")
    return asked or written or ENCODER


def method_of(model, method=None, architecture=None, typed=True):
    """The method of a run for a model: the one that is asked for, or the first one of the architecture of the model.

    `model` is the name of the model, as `models.yaml` has it, and `architecture` its architecture
    when the run gives it. `NoMethod` when the method is not one of its architecture.

    `typed` is whether the run itself asks for this method, on its command line. The method that a
    YAML file gives to every run is for the models of its architecture: a model of the other one has
    the first method of its own. A method that is none is refused, wherever it is written.
    """
    architecture = architecture_for(model, architecture)
    methods = METHODS[architecture]
    if method is None:
        return methods[0]
    if method not in methods:
        if not typed and any(method in of_another for of_another in METHODS.values()):
            return methods[0]
        raise NoMethod(f"`{method}` is not a method of {model}, which is {a(architecture)}: the methods of {a(architecture)} are {', '.join(methods)}.")
    return method


def training_of_a_decoder(method):
    """The hyper-parameters that a method which trains a decoder has when it is given none: {name: value}, with the ones of its small matrices."""
    if method in WITH_ADAPTERS:
        return {**TRAINING_OF_A_DECODER, "learning_rate": LEARNING_RATE_OF_ADAPTERS, **ADAPTERS}
    return dict(TRAINING_OF_A_DECODER)


def of_shots(shots):
    """The method that a number of examples names, for a run that names none: no example, one, or several."""
    return ZERO_SHOT if shots == 0 else ONE_SHOT if shots == 1 else FEW_SHOT


def shots_of(method, shots=None, typed=True):
    """The number of examples of the training set that a run shows to its model: None for a run that shows none.

    `shots` is the number that the run gives, `--shots`. `zero_shot` shows none, `one_shot` one, and
    `few_shot` the number that is given, at least 2: `FEW_SHOTS` when none is. `NoMethod` for a number
    that is not the one of the method, and for a method that shows no example.

    `typed` is whether the run itself gives this number, on its command line. The number that a YAML
    file gives to every run is the one of the runs whose method shows several examples.
    """
    if method != FEW_SHOT and not typed:
        shots = None
    if method == FEW_SHOT:
        if shots is None:
            return FEW_SHOTS
        if shots < 2:
            raise NoMethod(f"`--shots {shots}`: a `{FEW_SHOT}` run shows at least 2 examples. `{ONE_SHOT}` shows one, and `{ZERO_SHOT}` none.")
        return shots
    if method == ONE_SHOT:
        if shots not in (None, 1):
            raise NoMethod(f"`--shots {shots}`: a `{ONE_SHOT}` run shows one example. `{FEW_SHOT}` shows several, and `{ZERO_SHOT}` none.")
        return 1
    if shots not in (None, 0) or (shots == 0 and method != ZERO_SHOT):
        shown = f"`{ONE_SHOT}` shows one, and `{FEW_SHOT}` several" if method == ZERO_SHOT else f"a decoder is shown some by `{ONE_SHOT}` and `{FEW_SHOT}`"
        raise NoMethod(f"`--shots {shots}`: a `{method}` run shows no example of the training set to its model: {shown}.")
    return None


def selection_of(method, shots, selection=None, typed=True):
    """How a run chooses the examples that it shows to its model: None for a run that shows none, and for one that draws them with its seed.

    `selection` is what the run gives, `--shot_selection`, and `shots` the number of examples that
    it shows. The run that names no choice draws its examples with its seed, as every run did before
    there was a choice: it has no value for it, and the name that it had. `NoMethod` for a choice
    that is none, for a run that shows no example, and for one example that should be balanced.

    `typed` is whether the run itself gives this choice, on its command line. The one that a YAML file
    gives to every run is the one of the runs that can use it.
    """
    if selection is not None and selection not in SELECTIONS:
        raise NoMethod(f"`{selection}` is not a way to choose the examples that a run shows: {', '.join(SELECTIONS[:-1])} or {SELECTIONS[-1]}.")
    if selection is None:
        return None
    if not shots:
        if typed:
            raise NoMethod(f"`--shot_selection {selection}`: a `{method}` run shows no example of the training set to its model. "
                           f"`{ONE_SHOT}` shows one, and `{FEW_SHOT}` several.")
        return None
    if selection == BALANCED and shots < 2:
        if typed:
            raise NoMethod(f"`--shot_selection {selection}`: a `{method}` run shows one example, which balances nothing. `{FEW_SHOT}` shows several.")
        return None
    return None if selection == RANDOM else selection


def encoder_of_shots(selection, encoder=None, typed=True):
    """What names the encoder that says which examples are the closest to another one: None for a run that does not choose its examples in this way.

    `selection` is how the run chooses its examples, as `selection_of` gives it, and `encoder` what
    the run gives, `--shot_encoder`: `SHOT_ENCODER` when a `semantic` run gives none. `NoMethod` for an
    encoder that the run does not use, when its own command line gives it (`typed`).
    """
    if selection != SEMANTIC:
        if encoder is not None and typed:
            raise NoMethod(f"`--shot_encoder {encoder}`: an encoder says which examples are the closest to an example, for `--shot_selection {SEMANTIC}`. "
                           "This run does not choose its examples in this way.")
        return None
    return encoder or SHOT_ENCODER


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
    if args.architecture == DECODER and args.method in WITHOUT_TRAINING:
        from .decoders import in_context

        return in_context.answer(task, args)
    if args.architecture == DECODER and args.method in METHODS[DECODER]:
        from .decoders import fine_tuning

        return fine_tuning.fine_tune(task, args)
    raise NoMethod(f"`{args.method}` is not a method of {args.model}, which is {a(args.architecture)}.")
