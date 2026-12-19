"""The command line of the script of a task: its options, and the arguments of the run that it does.

The values come from the YAML file of the task, then from `config.yaml`, then from the command
line. The script of a task loads this module before the libraries that train: it must not
import what is slow to load (`torch`, `transformers`, `numpy`).
"""

import os
import sys
import json
import shlex
import random
import argparse

from . import display
from .. import dependencies, paths
from ..metrics import registry as scores_registry
from ..model import encoders, methods
from ..model.decoders import prompts
from ..model.store import DECODER, TRUSTED_CODE, ModelsFileError, architecture_in_the_file, resolve
from ..task.registry import IN, OTHER_LANGUAGES, config_of, is_task, named_by
from .run import ADAMW, ALREADY_COMPUTED, EARLIER_NAMES, OPTIMIZERS, ORDER_AND_DROPOUT, get_run_path, report_status
from .runs import shown_scores


# What the subsets of three corpora of the benchmark add to the name that the YAML file of a recipe gives to its task, whatever
# the recipe: `quaero-ner` is `quaero-ner_emea` for the subset `emea`. The table of the tasks says it for its own tasks, see
# `task_of`: this is what a recipe of one's own that reads one of these subsets is still named with
subset2task_detail = {
    'emea': 'emea', 'medline': 'medline',  # quaero
    'fr_emea': 'emea', 'fr_medline': 'medline', 'fr_patents': 'patents',  # mantragsc
    'French_clinical': 'clinical', 'French_temporal': 'temporal'  # e3c
}
# The same subsets in the other languages of E3C and of Mantra-GSC, whose tasks are named with their language: `clinical@en` for
# `English_clinical`. The subsets of the corpora that the catalogue got since then are not here: two corpora may give one name to
# subsets that are not the same thing
subset2task_detail.update({
    subset: f"{task.partition('_')[2]}{IN}{language}" for task, languages in OTHER_LANGUAGES.items() if task.split('-')[0] in ('e3c', 'mantragsc')
    for language, subset in languages.items()})


def task_of(named, subset):
    """The name of the task of a run, from the one that its YAML file gives and the subset that its script reads.

    The YAML file of a recipe whose script reads several subsets names what its tasks share,
    `e3c-ner`, and the subset says the rest: `e3c-ner_clinical` for `French_clinical`, and
    `e3c-ner_clinical@en` for `English_clinical`. The table of the tasks says which task reads a
    subset of its corpus. A recipe of one's own that is not in the table is named as it was:
    with what the subsets of three corpora of the benchmark add, and as its YAML file names it
    for any other subset.
    """
    of_the_table = named_by(named, subset)
    if of_the_table is not None:
        return of_the_table
    if subset in subset2task_detail:
        return named + '_' + subset2task_detail[subset]
    return named


class Refused(ValueError):
    """An argument of a run that cannot be used: the message says what is wrong with it, and what to give.

    The script of a task stops with this message alone, as it does for a corpus or a model that
    is not saved: the trace of an error of Python says nothing more to who gave the value.
    """


def str2bool(value):
    """Parse a boolean given on the command line, e.g. `--offline False`.

    `type=bool` cannot be used for that: it turns any non-empty string, even "False", into True.
    """
    if value.lower() in ("true", "yes", "1"):
        return True
    if value.lower() in ("false", "no", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got '{value}'")


def devices(value):
    """What `--devices` gives: `cpu`, or a number of GPUs."""
    if str(value).lower() == "cpu":
        return "cpu"
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    if number < 1 or isinstance(value, bool):
        raise argparse.ArgumentTypeError(f"expected cpu or a number of GPUs, got '{value}'")
    return number


# The arguments of a run that are numbers: the command line makes numbers of them, and a YAML file gives what it reads.
# The first ones are whole numbers: the libraries that train stop on a seed, a size or a length that is written with a dot
WHOLE_NUMBERS = ("seed", "batch_size", "gradient_accumulation_steps", "max_position_embeddings", "shots", "thinking")
NUMBERS = WHOLE_NUMBERS + ("epochs", "weight_decay", "learning_rate", "lora_r", "lora_alpha", "lora_dropout")
# The arguments that a run cannot do without. The YAML file of its task gives them; the command line has no option for the first two
REQUIRED = ("task", "dataset", "model_name")
# The ones that a run which trains its model cannot do without
REQUIRED_TO_TRAIN = ("epochs", "batch_size", "learning_rate", "weight_decay")
# What a run that trains nothing does not use: it has no value for them, whatever the files and the command line give
NOT_USED_WITHOUT_TRAINING = REQUIRED_TO_TRAIN + ("gradient_accumulation_steps", "max_position_embeddings", "train_ratio", "max_train_samples", "max_val_samples")
# Where the value of an argument comes from, when it is not a file: the command line of the run, or the run itself,
# which has a value that nothing gives to it. A run shows each of its arguments with where it comes from: see `display.parameters`
COMMAND_LINE = "command line"
IMPLICIT = "implicit"


def is_number(value, whole=False):
    """Whether a value is a number, and a whole one when it is asked: neither a text, nor true or false.

    A YAML file gives a text for a number that is written between quotes, or without a dot as
    `1e-5`, and Python takes true and false for 1 and 0.
    """
    return isinstance(value, int if whole else (int, float)) and not isinstance(value, bool)


# What says that a process is one of the processes of a distributed training: see `distributed`
DISTRIBUTED_WORKER = "DRBENCHMARK_DISTRIBUTED_WORKER"
# The GPUs that were visible before the run chose its own, for the processes of a distributed training: None when nothing said it
_VISIBLE_DEVICES = None


def is_distributed_worker():
    return os.environ.get(DISTRIBUTED_WORKER) == "1"


def visible_devices():
    """What `CUDA_VISIBLE_DEVICES` was when the run started: the processes of a distributed training get it back."""
    return _VISIBLE_DEVICES


def use_devices(asked):
    """Give the run the devices that it is asked to use, before the libraries that train look for them.

    A run uses one GPU, the first one that is visible, or none with `cpu`. Without this, a
    machine that has several GPUs gives all of them to the run: each of them reads a batch
    (`DataParallel`), and the run does not train with the batch size of its task any more.
    The processes of a distributed training keep the GPUs that they are started with.
    """
    global _VISIBLE_DEVICES
    if is_distributed_worker():
        return
    _VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")
    if asked == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif _VISIBLE_DEVICES is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = _VISIBLE_DEVICES.split(",")[0].strip()


def is_in_repository(path):
    return os.path.commonpath([os.path.realpath(path), os.path.realpath(paths.REPO_DIR)]) == os.path.realpath(paths.REPO_DIR)


# The earlier names of the options that were renamed, {earlier name: name}: `fewshot` for `train_ratio`. An earlier name
# is still read, on a command line and in a YAML file, and what reads it says the name of today. See `run.EARLIER_NAMES`.
RENAMED = {earlier: name for name, earlier in EARLIER_NAMES.items()}
# The lines that were written about an earlier name: a command writes each of them once
_SAID = set()


def renamed(values, where=None):
    """The values under the names of today: the one of an earlier name is given to its name, and a line says so.

    `values` are the options of a command line, or the values of `where`: a YAML file, for instance.
    A value that is given under both names is refused: nothing says which one is meant.
    """
    values = dict(values)
    for earlier, name in RENAMED.items():
        value = values.pop(earlier, None)
        if value is None:
            continue
        today, before = (f"`--{name}`", f"`--{earlier}`") if where is None else (f"`{name}`", f"`{earlier}`, in {where},")
        if values.get(name) is not None:
            raise Refused(f"{before} is the earlier name of {today}: both are given, keep {today}.")
        values[name] = value
        line = f"{before} is now named {today}: it is still read under its earlier name."
        # The processes of a distributed training read the command line of their run again: the run said it
        if line not in _SAID and not is_distributed_worker():
            _SAID.add(line)
            print(line, file=sys.stderr)
    return values


def add_arguments(parser, but=()):
    """Add the options of the recipes to `parser`, but the ones named in `but`, and return their names.

    `drbenchmark.train.cli` accepts the same options, which it gives to the recipes.
    """
    names = []

    def add(option, **kwargs):
        name = option[2:]
        if name not in but:
            parser.add_argument(option, **kwargs)
            names.append(name)
            # The earlier name of an option is still read, and not shown: `renamed` gives its value to the option
            if name in EARLIER_NAMES:
                parser.add_argument(f"--{EARLIER_NAMES[name]}", type=kwargs.get("type"), required=False, help=argparse.SUPPRESS)

    add("--config", type=str, required=True,
        help="Default YAML configuration file")
    add("--model_name", type=str, required=False,
        help="Model to fine-tune: its short name of models.yaml, its name on the HuggingFace Hub, or the path of its directory")
    add("--output_dir", type=str, required=False,
        help="Directory where the model of the run is kept (default: models/fine_tuned/<task>/, in the repository)")
    add("--run_dir", type=str, required=False,
        help="Directory where the results of the run are written (default: runs/<task>/, in the repository)")
    add("--data_dir", type=str, required=False,
        help="Directory of the corpora, where the one of the task is read in <corpus>/<subset>/ (default: corpora/, in the repository)")
    add("--seed", type=int, required=False,
        help="Seed of the run, between 0 and 2**32-1: it draws the weights that are added to the model, the order of the examples "
             "of each epoch and what the training drops (default: a seed is drawn).")
    add("--epochs", type=int, required=False,
        help="Training epochs")
    add("--batch_size", type=int, required=False,
        help="Training batch size")
    add("--gradient_accumulation_steps", type=int, required=False,
        help="Number of batches before update model's weights: "
             "the effective batch size is batch_size * gradient_accumulation_steps.")
    add("--max_position_embeddings", type=int, required=False,
        help="Max position embeddings")
    add("--weight_decay", type=float, required=False,
        help="Weight decay")
    add("--learning_rate", type=float, required=False,
        help="Learning rate")
    add("--optimizer", type=str, required=False, choices=list(OPTIMIZERS),
        help="What updates the weights of a run that trains its model. adamw: the AdamW of the library that trains, for all the weights "
             "(default). muon: Muon for the matrices of the hidden layers of the model, and this AdamW for its other weights, both with "
             "the learning rate and the weight decay of the run; it needs torch 2.9, and a GPU: its updates are slow on the CPU. A run "
             "that is trained with another optimizer than adamw is another run.")
    add("--subset", type=str, required=False,
        help="Corpus subset")
    add("--train_ratio", type=float, required=False,
        help="Proportion of the training set that the run uses, above 0 and at most 1: 0.25 for a quarter of it. "
             "It was named --fewshot, which is still read.")
    add("--architecture", type=str, required=False, choices=list(methods.METHODS),
        help="What the model is, for a model that models.yaml does not have: an encoder, as BERT, or a decoder, which generates "
             "a text (default: encoder). The models of models.yaml have the architecture of their part of the file.")
    add("--method", type=str, required=False,
        help="What the run does with its model, among the methods of its architecture: full_finetuning for an encoder; "
             "zero_shot, one_shot or few_shot for a decoder that is not trained, and full_finetuning, lora, qlora or dora for one that is. "
             "full_finetuning and zero_shot are the methods of a run that names none.")
    add("--shots", type=int, required=False,
        help="For a decoder that is not trained, the number of examples of the training set that the model is shown, with their answers, "
             "before each example of the test set: 0 is zero_shot, 1 one_shot, and 2 or more few_shot (5 with --method few_shot alone). "
             "The examples are drawn with the seed of the run, unless --shot_selection chooses them otherwise.")
    add("--shot_selection", type=str, required=False,
        help="For a decoder that is shown examples, how they are chosen in the training set. random: with the seed of the run, the same "
             "ones before every example of the test set (default). balanced: the same ones too, chosen so that each class has as many "
             "examples as the other ones. semantic: for each example of the test set, the ones that are the closest to it for an "
             "encoder (--shot_encoder).")
    add("--shot_encoder", type=str, required=False,
        help="With --shot_selection semantic, the encoder that says which examples are the closest to an example: its short name of "
             f"models.yaml, its name on the HuggingFace Hub, or the path of its directory (default: {methods.SHOT_ENCODER}).")
    add("--thinking", type=int, required=False,
        help="For a decoder that is not trained, the number of tokens that the model may write as its thoughts before each answer, at least 1: "
             "its chat template then asks it to think, and its answer is what follows its thoughts. Without it, the model is asked for its "
             "answer alone (default). A run that gives its model tokens to think with is another run.")
    add("--lora_r", type=int, required=False,
        help="With --method lora, qlora or dora, the rank of the small matrices that are trained: at least 1 (default: 16).")
    add("--lora_alpha", type=float, required=False,
        help="With --method lora, qlora or dora, what the small matrices are multiplied by, divided by their rank (default: 32).")
    add("--lora_dropout", type=float, required=False,
        help="With --method lora, qlora or dora, the proportion of the inputs of the small matrices that the training drops, from 0 to below 1 (default: 0.05).")
    add("--prompt", type=str, required=False,
        help="For a decoder, the prompt of the run: its name in the file of the prompts of the task, recipes/fr/<recipe>/prompts/<task>.yaml "
             "(default: the first prompt of this file), or the path of another file of prompts, whose first prompt is taken.")
    add("--selection_metric", type=str, required=False,
        help="The score of the validation set that chooses the model of a run that fine-tunes an encoder: the one of the epoch whose score is the best. "
             "One of the scores that the training of the task computes on this set, or loss (default: the score of the task). A run that chooses its "
             "model on another score than the one of its task is another run. A decoder that is trained chooses on its loss.")
    add("--main_metric", type=str, required=False,
        help="The main score of the task, among the scores of its test set: the run shows it first. Written in the YAML file of the task or in "
             "config.yaml, it is also the score of the task in the tables (default: the score of the table of the benchmark for the kind of the task).")
    add("--test", type=str, nargs="+", required=False, metavar="TASK",
        help="Tasks whose test set the model of the run is also evaluated on, once it is trained: tasks of the kind of the one of the run, "
             "whose corpus is another one. Each evaluation has its results, with the runs of the task that is tested, which say what the "
             "model was trained on. The run is the same one, under the same name. The model of a decoder is what its run asks with: the "
             "examples that it shows, or what it trained.")
    add("--offline", type=str2bool, required=False, metavar="{true,false}",
        help="Do not use the network: the corpus and the model have to be saved already")
    add("--max_train_samples", type=int, required=False,
        help="For debugging purposes or quicker training, truncate the number of train examples to this value if set: "
             "at least 1. A training set that has fewer examples is used whole.")
    add("--max_val_samples", type=int, required=False,
        help="For debugging purposes or quicker training, truncate the number of validation examples to this value if set: "
             "at least 1. A validation set that has fewer examples is used whole.")
    add("--max_test_samples", type=int, required=False,
        help="For debugging purposes or quicker evaluation, truncate the number of test examples to this value if set: "
             "at least 1. A test set that has fewer examples is used whole.")
    add("--half_precision", type=str2bool, required=False, metavar="{true,false}",
        help="Fine-tune an encoder with numbers of 16 bits where numbers of 32 bits are not needed (mixed precision), on a GPU: "
             "a GPU of NVIDIA computes it faster and in less memory, and the numbers of the run are slightly different. It is "
             "another run than the one in single precision (default: false). A decoder is computed in the precision of its weights.")
    add("--keep_model", type=str2bool, required=False, metavar="{true,false}",
        help="Keep the best model of the run, to predict with it later (default: true). With false, only "
             "the results of the run are kept: its scores and its predictions on the test set. A decoder that is trained "
             "keeps its small matrices (lora, qlora, dora: default true), or all its weights, which are as large as the "
             "model (full_finetuning: default false).")
    add("--devices", type=devices, required=False, metavar="{cpu,N}",
        help="What the run is computed on: cpu, or a number of GPUs (default: 1, the first GPU that is visible, even "
             "when several are). Several GPUs are used by one run with --strategy ddp.")
    add("--strategy", type=str, required=False, choices=["ddp"],
        help="How a run uses several GPUs. ddp: one process per GPU, which share each batch (DistributedDataParallel): "
             "the batch size of the task is divided between them.")

    return names


def typed_options(argv=None):
    """The options that a command line gives to the script of a task, under their names of today: [`--epochs 2`].

    A run shows them after the files that it reads, see `display.configuration`: they take the place of the
    values of these files. `--config` is not one of them: it names the YAML file of the task.
    """
    parser = argparse.ArgumentParser()
    names = add_arguments(parser)
    values = renamed(vars(parser.parse_args(argv)))

    def typed(value):
        # The values of an option that takes several, then a value as it is typed
        if isinstance(value, (list, tuple)):
            return [str(one) for one in value]
        return [str(value).lower() if isinstance(value, bool) else str(value)]

    return [shlex.join([f"--{name}", *typed(values[name])]) for name in names if name != "config" and values[name] is not None]


# The arguments of the run of the script that is started, when the script read them before
# it loaded the code that trains
_ARGUMENTS = None


def stop_if_already_computed():
    """Read the arguments of the run that a script is started for, and stop when its results exist.

    A script calls it before it loads the libraries that train, which takes seconds: a run
    that is already computed is then skipped at once. The arguments are kept for
    `arguments_of_the_run`, which the training calls.
    """
    global _ARGUMENTS
    # The script imports the libraries next: one that is not installed is said in one message
    dependencies.say_at_the_end()
    _ARGUMENTS = read_or_stop()


def arguments_of_the_run():
    """The arguments of the run: the ones that `stop_if_already_computed` read, or else the command line."""
    global _ARGUMENTS
    args, _ARGUMENTS = _ARGUMENTS, None
    return read_or_stop() if args is None else args


def read_or_stop():
    """The arguments of the run of a script: an argument that is refused stops the script with what is wrong, see `Refused`."""
    try:
        return parse_args()
    except Refused as error:
        sys.exit(str(error))


class NotAScore(ValueError):
    """A score that a task, or a run, is given and does not have: the message says which ones it has."""


def what_gives(name, of_the_command_line, of_every_task, of_the_task):
    """What gives a value to an argument of a run, from the last word to the first one: [(value, where it is given, whether it is given to this task alone)].

    The command line of the run, then `config.yaml`, then the YAML file of its task: the three
    dictionaries of their values. The command line and the YAML file of a task are about this task:
    what they give has to be a value of it. `config.yaml` gives its values to every task, and the
    tasks that cannot use one leave it.
    """
    file_of_the_task = os.path.abspath(of_the_command_line["config"]) if of_the_command_line.get("config") else None
    places = ((of_the_command_line, COMMAND_LINE, True), (of_every_task, paths.CONFIG_FILE, False), (of_the_task, file_of_the_task, True))
    return [(values[name], where, of_this_task) for values, where, of_this_task in places if values.get(name) is not None]


def said_in(where):
    """Where a value is given, in a sentence: nothing for the command line, whose option the sentence names."""
    return "" if where == COMMAND_LINE else f", in {display.shown_path(where) if where else 'the YAML file of the task'}"


def main_metric_among(task, values):
    """The main score of a task, among the ones that it is given, and where it is given: (None, None) when it is given none that it has.

    `values` are the ones of `what_gives`. The score is one of the scores of the test set that may be the
    main one of the task: `metrics.registry.may_be_main`. `NotAScore` for another one, unless
    `config.yaml` gives it: the file gives it to the tasks that have it.
    """
    names = scores_registry.may_be_main(task or "")
    for value, where, of_this_task in values:
        if not isinstance(value, str):
            raise NotAScore(f"`main_metric` must be the name of a score, got {value!r}{said_in(where)}.")
        if names is not None and value in names:
            return value, where
        if of_this_task:
            if names is None:
                raise NotAScore(f"`main_metric`: {value!r} is given to {task}{said_in(where)}, whose name does not say its kind (pos, ner, cls, mcqa or regr): "
                                "the scores of a task are the ones of its kind.")
            raise NotAScore(f"`main_metric`: {value!r} is not a score of {task}{said_in(where)}. The main score of this task is one of the scores of "
                            f"its test set: {', '.join(names)}.")
    return None, None


def selection_metric_among(args, values):
    """The score of the validation set that chooses the model of a run, among the ones that it is given, and where it is given: (None, None) when it is given none that it computes.

    `args` are the arguments of the run, with its task, its architecture and its method, and
    `values` the ones of `what_gives`. A run that fine-tunes an encoder chooses on one of the scores
    that its training computes on the validation set, `metrics.registry.selections_of`, or on any
    score that is given to its task alone when the name of this task does not say its kind: what its
    training computes is then not known, and it leaves what `config.yaml` gives to every task. A
    decoder that is trained computes its loss alone, and a run that trains nothing chooses nothing:
    what a file gives is for the runs that fine-tune an encoder, and they leave it. `NotAScore` for
    what the command line of a run gives and the run cannot use, and for a score of the YAML file of
    a task that the trainings of this task do not compute.

    A score is named as a run shows it, `accuracy`: the name that the library logs it under,
    `eval_accuracy`, is read as this one.
    """
    task, of_a_decoder = args['task'] or "", args['architecture'] == DECODER
    names = (scores_registry.LOSS,) if of_a_decoder else scores_registry.selections_of(task)
    for value, where, of_this_task in values:
        typed = where == COMMAND_LINE
        if not isinstance(value, str):
            raise NotAScore(f"`selection_metric` must be the name of a score, got {value!r}{said_in(where)}.")
        value = value.removeprefix("eval_")
        if args['method'] in methods.WITHOUT_TRAINING:
            if typed:
                raise NotAScore(f"`--selection_metric {value}`: a `{args['method']}` run trains nothing, and has no model to choose among the ones of its epochs.")
            continue
        if names is None:
            # The name of the task does not say its kind: the score that is given to this task alone is taken as it is
            if of_this_task:
                return value, where
            continue
        if value in names:
            return value, where
        if typed and of_a_decoder:
            raise NotAScore(f"`--selection_metric {value}`: a decoder that is trained computes the loss of its validation set alone, and keeps the model "
                            f"of the epoch whose loss is the lowest (`{scores_registry.LOSS}`).")
        if not of_a_decoder and of_this_task:
            raise NotAScore(f"`selection_metric`: {value!r} is not a score that the training of {task} computes on its validation set{said_in(where)}. "
                            f"The model of a run is chosen on one of them: {', '.join(names)}.")
    return None, None


def main_metric_in_the_files(task):
    """The main score that the files give to a task, for what builds the tables: the one of `config.yaml` when the task has it, or else the one of its YAML file.

    None when no file gives one: the main scores of the task are then the ones of its kind.
    `NotAScore` for a score that the YAML file of the task gives and that the task does not have.
    A task that is not one of the benchmark has no YAML file that is known here: `config.yaml` alone
    is read for it.
    """
    import yaml

    def values_of(file):
        try:
            with open(file, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError:
            return {}

    of_the_task = config_of(task) if is_task(task) else None
    return main_metric_among(task, what_gives('main_metric', {"config": of_the_task}, values_of(paths.CONFIG_FILE), values_of(of_the_task) if of_the_task else {}))[0]


def main_metric_shown(task, typed=None):
    """The main score of a task for what shows the scores of its runs: the one that a command line gives, when the task has it, or else the one of the files.

    None when nothing gives one that the task has: what is shown is not what refuses a score.
    """
    if typed is not None and typed in (scores_registry.may_be_main(task or "") or ()):
        return typed
    try:
        return main_metric_in_the_files(task)
    except NotAScore:
        return None


def read_arguments(argv=None, origins=None):
    """The arguments of the run that a command line asks for: the one of the script, or `argv`.

    The values of the YAML file of the task, then the ones of `config.yaml`, then the ones of
    the command line. Nothing else is done: neither the seed of a run that has none is drawn,
    nor the results of the run are looked for.

    `origins`, when it is given, gets where the value of each argument comes from: the command line
    (`COMMAND_LINE`), the file that gives it, or what the run has when nothing gives it a value, and
    why (`IMPLICIT`). An argument that has no value has no origin.
    """
    origins = {} if origins is None else origins
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)

    # Load command line arguments. An option or a value that has the earlier name of an option is read: see `renamed`
    args_cli = parser.parse_args(argv)
    args_cli = renamed(vars(args_cli))

    # Imported where it is used: a command starts without the libraries, and says the one that is not installed (see `dependencies`)
    import yaml

    args = {}
    # Load local config arguments is any
    args_local = {}
    if args_cli["config"]:
        # A file that is empty gives no value
        args_local = renamed(yaml.safe_load(open(args_cli["config"])) or {}, args_cli["config"])
    # Load global config arguments
    args_global = renamed(yaml.safe_load(open(paths.CONFIG_FILE)) or {}, paths.CONFIG_FILE)
    # What the file says of the models, and not of a run: the ones whose own code may be executed, see `model.store.trusted_code`
    args_global.pop(TRUSTED_CODE, None)

    # Update args with local arguments (which contains great default for each task)
    args.update(args_local)
    # Overwrite local args with global arguments (which allow changing params for all tasks)
    args.update(args_global)
    # Overwrite local and global with command line arguments (which allow precise param changing)
    #  and fills missing arguments with default values
    args.update({k: v for k, v in args_cli.items() if v is not None or k not in args})
    for name in args:
        # A file is named whole: a run shows it from the directory that it is started in, as the files of its configuration
        of_the_task = os.path.abspath(args_cli["config"]) if args_cli["config"] else None
        given_by = [where for where, values in ((COMMAND_LINE, args_cli), (paths.CONFIG_FILE, args_global), (of_the_task, args_local)) if values.get(name) is not None]
        if given_by:
            origins[name] = given_by[0]

    def decided(name, value, why=None):
        """Give an argument the value that the run has for it, whatever was given: the run says why, unless it has none."""
        args[name] = value
        origins.pop(name, None)
        if value is not None:
            origins[name] = f"{IMPLICIT}: {why}"

    # What a run cannot do without is asked for here: this function, then the libraries that train, would stop on a value
    # that is not there, each with an error of its own. The YAML file of a recipe of one's own may lack a line
    def require(names):
        for name in names:
            if args.get(name) is None:
                option = "" if name in ("task", "dataset") else f", or the command line with `--{name}`"
                raise Refused(f"`{name}` is not given, and a run needs it: the YAML file of the task, {args_cli['config']}, gives it{option}.")

    require(REQUIRED)

    # The best model of a run is kept unless it is said not to be: what a decoder keeps depends on its method, see below
    keeps_what_is_said = args['keep_model'] is not None
    if not keeps_what_is_said:
        decided('keep_model', True, "a run keeps its best model")

    # Without gradient accumulation, the weights are updated after each batch
    if args['gradient_accumulation_steps'] is None:
        decided('gradient_accumulation_steps', 1, "the weights are updated after each batch")

    # What is not a number is refused here, with what a YAML file does: the libraries that train would stop
    # on it later, once the model is loaded, with an error of their own
    for name in NUMBERS:
        if args.get(name) is not None and not is_number(args[name]):
            raise Refused(
                f"`{name}` must be a number, got {args[name]!r}: a YAML file reads a number as a text when it is written "
                "between quotes, or without a dot as 1e-5, which is written 1.0e-5.")
        if name in WHOLE_NUMBERS and args.get(name) is not None and not is_number(args[name], whole=True):
            raise Refused(f"`{name}` must be a whole number, got {args[name]!r}: a YAML file writes a whole number without a dot.")
    if args['gradient_accumulation_steps'] < 1:
        raise Refused(f"`gradient_accumulation_steps` must be at least 1, got {args['gradient_accumulation_steps']}.")

    # Without a proportion, a run uses the whole training set: the YAML file of a recipe of one's own may not have one
    if args['train_ratio'] is None:
        decided('train_ratio', 1.0, "the whole training set")

    # The examples that a run uses: a proportion of the training set, or at most a number of examples of a split.
    # What no corpus makes right is refused here, before anything is loaded, started or submitted. How many
    # examples a split has is only known once the corpus is read: see `trainer.prepare_splits`.
    if not (is_number(args['train_ratio']) and 0 < args['train_ratio'] <= 1):
        raise Refused(
            f"`train_ratio` must be a number above 0 and at most 1, got {args['train_ratio']!r}: "
            "it is the proportion of the training set that the run uses, 0.25 for a quarter of it.")
    for name in ('max_train_samples', 'max_val_samples', 'max_test_samples'):
        if args[name] is not None and not (is_number(args[name], whole=True) and args[name] >= 1):
            raise Refused(
                f"`{name}` must be a whole number, at least 1, got {args[name]!r}: "
                "it is the number of examples that the run keeps of a split. Every example is used without it.")

    if args['max_train_samples'] is not None and args['train_ratio'] != 1.0:
        raise Refused('Cannot use `max_train_samples` and `train_ratio` at the same time. Please check local and global config files.')

    args['task'] = task_of(args['task'], args['subset'])

    # The directories of the run: the ones of the repository, unless they are given. A path of the
    # command line is read from the current directory, and a path of a file from the directory of this file.
    directories = {
        "run_dir": os.path.join(paths.RUNS_DIR, args["task"]),
        "output_dir": os.path.join(paths.FINE_TUNED_DIR, args["task"]),
        "data_dir": paths.CORPORA_DIR,
    }
    files = {paths.CONFIG_FILE: args_global, args_cli["config"]: args_local}
    for name, of_the_repository in directories.items():
        if args_cli.get(name):
            args[name] = os.path.abspath(args_cli[name])
            continue
        decided(name, of_the_repository, "the directory of the repository")
        for file, values in files.items():
            if values.get(name):
                args[name], origins[name] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(file)), values[name])), os.path.abspath(file)
                break

    # The model: what names it, where it is read and its name on the HuggingFace Hub. See `model.store.resolve`
    try:
        model = resolve(args["model_name"], args["offline"])
    except ModelsFileError as error:
        sys.exit(str(error))
    # The model is named where `model_name` is given; where it is read, and its name on the Hub, are what the run finds of it
    given_by = origins.get('model_name')
    decided('model', model.name, "the model that is given")
    if given_by is not None:
        origins['model'] = given_by
    decided('model_name', model.location, "where the model is read")
    decided('hub_model_name', model.hub_name, "the name of the model on the HuggingFace Hub")

    def typed(name):
        """Whether the command line of the run gives a value.

        What a YAML file gives to every run is for the runs that use it: an architecture, for the models that
        `models.yaml` does not have; a method, for the models of its architecture; a number of examples, a prompt
        and the values of small matrices, for the runs whose method uses them. The other runs leave it. On its
        own command line, a run is refused what it cannot use.
        """
        return args_cli.get(name) is not None

    # What the run does with its model: a method of its architecture, the first one when none is named
    try:
        given = args['architecture']
        args['architecture'] = methods.architecture_for(model.name, given, typed('architecture'))
        if architecture_in_the_file(model.name) is not None:
            # What the file says of a model cannot be said otherwise
            origins['architecture'] = paths.MODELS_FILE
        elif given is None:
            decided('architecture', args['architecture'], "a model that models.yaml does not have is an encoder")
        method = given = args['method']
        if method is None and args['shots'] is not None and args['architecture'] == DECODER:
            # The number of examples that a decoder is shown names its method
            method = methods.of_shots(args['shots'])
        args['method'] = methods.method_of(model.name, method, args['architecture'], typed('method'))
        if args['method'] != given:
            named_by = "the number of examples that the run shows" if method == args['method'] else f"the first method of {methods.a(args['architecture'])}"
            decided('method', args['method'], named_by)
        given = args['shots']
        args['shots'] = methods.shots_of(args['method'], given, typed('shots'))
        if args['shots'] != given:
            decided('shots', args['shots'], f"what `{args['method']}` shows of the training set")
        # How the examples that a run shows are chosen. The run that draws them with its seed, as every run did before there
        # was a choice, has no value for it, and the name that it had: the other ones are other runs
        if methods.selection_of(args['method'], args['shots'], args['shot_selection'], typed('shot_selection')) is None:
            decided('shot_selection', None)
        # The encoder of the examples that are the closest to an example: the run is named with the name of the model, as with the one of its own
        encoder = methods.encoder_of_shots(args['shot_selection'], args['shot_encoder'], typed('shot_encoder'))
        if encoder is None:
            decided('shot_encoder', None)
        else:
            try:
                encoder = resolve(encoder, args["offline"]).name
            except ModelsFileError as error:
                sys.exit(str(error))
            if architecture_in_the_file(encoder) == DECODER:
                raise Refused(f"`shot_encoder`: {encoder} is a decoder, in the part `decoders:` of models.yaml. The examples that are the closest "
                              "to an example are the ones of an encoder.")
            if args['shot_encoder'] is None:
                decided('shot_encoder', encoder, f"the encoder of a `{methods.SEMANTIC}` run that names none")
            else:
                args['shot_encoder'] = encoder
    except methods.NoMethod as error:
        raise Refused(str(error))
    # The tokens that a model is given to think with before each answer: for a decoder that is asked as it is. A decoder that is
    # trained learns to write its answer after its prompt, and an encoder writes nothing: they leave what a file gives to every run
    if args['thinking'] is not None:
        if args['architecture'] == DECODER and args['method'] in methods.WITHOUT_TRAINING:
            if args['thinking'] < 1:
                raise Refused(f"`thinking` must be a whole number, at least 1, got {args['thinking']!r}: it is the number of tokens that the model may write "
                              "as its thoughts before an answer. Without it, the model is asked for its answer alone.")
        elif not typed('thinking'):
            decided('thinking', None)
        elif args['architecture'] != DECODER:
            raise Refused(f"`--thinking {args['thinking']}`: a decoder writes its thoughts before its answer, and {model.name} is an encoder.")
        else:
            asked = ", ".join(f"`{method}`" for method in methods.WITHOUT_TRAINING[:-1]) + f" or `{methods.WITHOUT_TRAINING[-1]}`"
            raise Refused(f"`--thinking {args['thinking']}`: a `{args['method']}` run teaches its model to write its answer after its prompt, without thoughts. "
                          f"A model is given tokens to think with by a run that asks it as it is: {asked}.")
    # The tasks whose test set the model of the run is also evaluated on: tasks of the table of the tasks, of the kind of the one of the
    # run. Its own task is not one of them: its test set is the one that the run is evaluated on. What `config.yaml` names is for
    # every run: each of them takes the tasks of its kind, and leaves the other ones. See `predict.evaluation`. The model of a
    # decoder is what its run asks with, the examples that it shows or what it trained: a run that only asks has nothing of its own
    if args.get('test') is not None:
        from ..predict import evaluation

        names = [args['test']] if isinstance(args['test'], str) else args['test']
        if not isinstance(names, (list, tuple)) or not names or not all(isinstance(name, str) for name in names):
            raise Refused(f"`test` must be the names of tasks, got {args['test']!r}.")
        try:
            names = evaluation.tested(names, args['task'])
        except evaluation.NotTested as error:
            raise Refused(f"`test`: {error}")
        kind = scores_registry.kind_for(args['task'])
        others = [name for name in names if scores_registry.kind_for(name) is not kind]
        if others and origins.get('test') != paths.CONFIG_FILE:
            raise Refused(f"`test`: {', '.join(others)} {'is not a task' if len(others) == 1 else 'are not tasks'} of the kind of {args['task']}. "
                          "The model of a run is evaluated on the test set of a task of its kind.")
        names = [name for name in names if name not in others]
        if names and args['architecture'] == DECODER and args['method'] == methods.ZERO_SHOT:
            if typed('test'):
                raise Refused(f"`--test {' '.join(names)}`: a `{methods.ZERO_SHOT}` run shows no example to its model and trains nothing. It has nothing of its own to "
                              f"test on another task: a run of this task asks the same model. A decoder is tested on another task after the examples that its run "
                              f"shows, `{methods.ONE_SHOT}` and `{methods.FEW_SHOT}`, or once it is trained.")
            names = []
        if names:
            args['test'] = list(names)
        else:
            decided('test', None)
    if args['method'] in methods.WITHOUT_TRAINING:
        if args['strategy'] is not None:
            raise Refused(f"`--strategy {args['strategy']}` shares a training between several GPUs: a `{args['method']}` run trains nothing.")
        for name in NOT_USED_WITHOUT_TRAINING:
            decided(name, None)
    elif args['architecture'] == DECODER:
        if args['strategy'] is not None and args['method'] in methods.ON_ONE_GPU:
            raise Refused(
                f"`--strategy {args['strategy']}` shares a training between several GPUs: a `{args['method']}` run loads the weights of its model in 4 bits "
                f"on one GPU, and trains it there. `{methods.LORA}` trains the same matrices on several GPUs.")
        # The hyper-parameters of the YAML file of a task are the ones of the fine-tuning of an encoder: a decoder has the
        # ones of its method, unless `config.yaml` or the command line gives others
        for name, value in methods.training_of_a_decoder(args['method']).items():
            if args_cli.get(name) is None and args_global.get(name) is None:
                decided(name, value, f"the value of `{args['method']}` for a decoder")
        # A prompt is read whole by the model, with its answer: nothing is cut at a number of sub-word tokens
        decided('max_position_embeddings', None)
        require(REQUIRED_TO_TRAIN)
    else:
        require(REQUIRED_TO_TRAIN)

    # Half precision is an option of the fine-tuning of an encoder, which is another run with it: its numbers are not the ones
    # of single precision. A run that does not ask for it has no value for it, and the name that it had. A decoder is
    # loaded and trained in the precision of its weights: see `model.decoders.fine_tuning`
    if args['architecture'] == DECODER:
        if typed('half_precision'):
            raise Refused(f"`--half_precision {str(args['half_precision']).lower()}`: half precision is an option of the fine-tuning of an encoder, "
                          f"and {model.name} is a decoder, which is computed in the precision of its weights on a GPU.")
        decided('half_precision', None)
    elif args['half_precision'] is not True:
        decided('half_precision', None)

    # What updates the weights of a run that trains its model: the AdamW of the library, unless the run asks for another
    # optimizer, with which it is another run. The run that asks for none, or for AdamW by its name, has no value for it, and
    # the name that it had. A run that trains nothing has no weights to update: it leaves what a file gives to every run
    if args['method'] in methods.WITHOUT_TRAINING:
        if typed('optimizer'):
            raise Refused(f"`--optimizer {args['optimizer']}` is what updates the weights of a model that is trained: a `{args['method']}` run trains nothing.")
        decided('optimizer', None)
    elif args['optimizer'] is not None and args['optimizer'] not in OPTIMIZERS:
        raise Refused(f"`optimizer` must be one of {', '.join(OPTIMIZERS)}, got {args['optimizer']!r}: it is what updates the weights of a run that trains its model.")
    elif args['optimizer'] == ADAMW:
        decided('optimizer', None)

    # What a decoder keeps of its training, unless it is said otherwise. The small matrices of a method that trains some are
    # tens of megabytes, and are kept as the model of an encoder is. All the weights of a decoder are as large as the model,
    # several gigabytes for each run: they are only kept when it is asked. A run that trains nothing has nothing to keep
    if args['architecture'] == DECODER:
        if args['method'] in methods.WITHOUT_TRAINING:
            origins['keep_model'] = "not used: a run that trains nothing has no model of its own"
        elif not keeps_what_is_said and args['method'] in methods.WITH_ADAPTERS:
            decided('keep_model', True, "a run keeps the small matrices that it trained")
        elif not keeps_what_is_said:
            decided('keep_model', False, "all the weights of a decoder are as large as the model: `--keep_model true` keeps them")

    # The small matrices of LoRA: the ones of the methods that train some
    trained_by = ", ".join(f"`{method}`" for method in methods.WITH_ADAPTERS[:-1]) + f" and `{methods.WITH_ADAPTERS[-1]}`"
    for name in methods.ADAPTERS:
        if args['method'] not in methods.WITH_ADAPTERS:
            if typed(name):
                raise Refused(f"`--{name} {args[name]}`: `{name}` is a value of the small matrices that {trained_by} train, and `{args['method']}` trains none.")
            decided(name, None)
    if args['method'] in methods.WITH_ADAPTERS:
        if not (is_number(args['lora_r'], whole=True) and args['lora_r'] >= 1):
            raise Refused(f"`lora_r` must be a whole number, at least 1, got {args['lora_r']!r}: it is the rank of the small matrices that the run trains.")
        if not args['lora_alpha'] > 0:
            raise Refused(f"`lora_alpha` must be above 0, got {args['lora_alpha']!r}: the small matrices are multiplied by it, divided by their rank.")
        if not 0 <= args['lora_dropout'] < 1:
            raise Refused(f"`lora_dropout` must be at least 0 and below 1, got {args['lora_dropout']!r}: it is the proportion of the inputs that the training drops.")

    # What a decoder is asked for an example: the prompt of the run, its name and the file that has it. The run is named with what the prompt has
    if args['architecture'] == DECODER:
        try:
            prompt = prompts.find(args_cli["config"], args['prompt'])
        except prompts.PromptError as error:
            raise Refused(str(error))
        if args['prompt'] is None:
            decided('prompt', prompt.name, "the first prompt of the file")
        else:
            # A prompt that is given by the path of its file is named as its file names it
            args['prompt'] = prompt.name
        decided('prompt_file', prompt.file, "the file that has the prompt")
        decided('prompt_digest', prompt.digest, "what the prompt has")
    elif typed('prompt'):
        raise Refused(f"`--prompt {args['prompt']}`: a prompt is what a decoder is asked, and {model.name} is an encoder.")
    else:
        for name in ('prompt', 'prompt_file', 'prompt_digest'):
            decided(name, None)

    # The two scores that a run may be given: the main score of its task, and the score that chooses its model
    try:
        main, where = main_metric_among(args['task'], what_gives('main_metric', args_cli, args_global, args_local))
        decided('main_metric', None)
        if main is not None:
            args['main_metric'], origins['main_metric'] = main, where
        chosen, where = selection_metric_among(args, what_gives('selection_metric', args_cli, args_global, args_local))
        decided('selection_metric', None)
        if chosen is not None:
            args['selection_metric'], origins['selection_metric'] = chosen, where
    except NotAScore as error:
        raise Refused(str(error))

    # The epoch whose model a run keeps is the one of the best score of its validation set. A run that fine-tunes an encoder
    # says which one for the tasks whose runs did not always keep this one. A similarity: the epoch of its highest EDRM, the
    # score of the task, after the RMSE chose it, of which the runs kept the epoch of the highest value and do not say it, then
    # the one of the lowest. A classification: the epoch of its highest weighted F1, the score of its table, after the accuracy
    # chose it, and questions that have several right answers: the epoch of their highest Hamming score, after the same
    # accuracy. The runs of before are other runs, under other names. A decoder that is trained keeps the epoch of its lowest
    # loss, whatever its task.
    # A run that is given another score than the one of its task for its model, `selection_metric`, says the epoch that this
    # score keeps, and is another run too: the name of a run has the score that chooses its model in this way, and no other.
    # The score of a task of the benchmark is known here, `metrics.registry.CHECKPOINTS`, and the run that is given it is the
    # run of the task. The script of a task of one's own may name another score than the one of its kind, which is only known
    # once it is loaded: a run of such a task that is given a score says the epoch that this score keeps, and what trains it
    # stops when this would be the name of the run of the task for another score, see `trainer.training_arguments`
    chosen = args['selection_metric']
    if args['architecture'] == DECODER:
        decided('kept_epoch', None)
    elif chosen is None or chosen == scores_registry.checkpoint_of(args['task'] or ""):
        decided('kept_epoch', scores_registry.kept_epoch_of(args['task'] or ""), "the score of the validation set that chooses the model of the task")
    else:
        decided('kept_epoch', scores_registry.kept_epoch_with(chosen), "the score of the validation set that chooses the model of the run")

    # The label of a word is the one that the model gives to its first sub-token. FlauBERT is given the words of a sentence
    # one by one, and each sub-token of a word learns the label of the word: a run that fine-tunes it for a task that labels
    # words says that it scores one label per word, as the runs of the other models. The runs that were computed before
    # scored one label per sub-token: they do not say it, are other runs, and have other names
    kind = scores_registry.kind_of(args['task'] or "")
    one_by_one = args['architecture'] != DECODER and kind is scores_registry.TOKEN_CLASSIFICATION and encoders.word_by_word(args['model'])
    decided('label_of_a_word', "first sub-token" if one_by_one else None, "every sub-token of a word has a label for this model")

    # The seed of a run that trains its model draws the weights that are added to the model, a head or small matrices, then
    # the order of the examples of each epoch and what the training drops: see `trainer.arguments_of_the_trainer`. The runs that
    # were computed before only drew these weights with it: the library that trains seeded the rest again, with one seed for
    # every run. They do not say what their seed draws: they are other runs, and have other names. A run that trains nothing
    # draws nothing of this: the examples that it shows are chosen by a digest of its seed
    trains = args['method'] not in methods.WITHOUT_TRAINING
    decided('seed_draws', ORDER_AND_DROPOUT if trains else None, "what the seed of the run draws while the run trains")

    # What the run is computed on: one GPU, unless it is said otherwise
    try:
        if args['devices'] is None:
            decided('devices', 1, "one GPU, the first one that is visible, or the CPU")
        else:
            args['devices'] = devices(args['devices'])
    except argparse.ArgumentTypeError as error:
        raise Refused(f"`devices`: {error}")
    if args['strategy'] is not None and args['devices'] in ("cpu", 1):
        raise Refused(f"`--strategy {args['strategy']}` shares a run between several GPUs: give their number, `--devices 2` for instance.")
    if args['devices'] not in ("cpu", 1):
        if args['strategy'] is None:
            raise Refused(
                f"`--devices {args['devices']}`: a run uses several GPUs with `--strategy ddp`. Without it, the command that trains, "
                "`python -m drbenchmark.train.cli`, gives one GPU to each run.")
        if args['batch_size'] % args['devices']:
            raise Refused(
                f"The batch size of the run, {args['batch_size']}, cannot be divided between {args['devices']} GPUs: "
                "each of them reads the same number of examples of a batch.")

    return args


def show_computed(args):
    """Show what a run that is already computed got on its test set, as the run did when it ended, and where its results are.

    Results that cannot be read as the ones of a run are still said to be there: the run is not computed again.
    """
    path = get_run_path(args)
    try:
        with open(path, encoding="utf-8") as f:
            results = json.load(f)
        scores, examples = shown_scores(args["task"], results["metrics"], args.get("main_metric")), len(results["predictions"]["real_labels"])
        # The answers of a decoder that could not be read, which its results count
        unread = (results.get("answers") or {}).get("unread")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        display.write(f"Results: {display.shown_path(path)}")
        return
    display.test_scores(scores, examples, display.shown_path(path), unread=unread)


def test_computed(args):
    """Evaluate the model that a computed run kept on the test set of the tasks that the run is asked for, `--test`.

    An evaluation whose results exist is not computed again: the libraries that predict are only
    loaded when one is to compute. The script stops, with what is wrong, when the run did not
    keep its model. The model of a decoder is what its run asked with: the examples that it showed,
    which are chosen again, or what it kept of its training (`model.decoders.elsewhere`).

    A task that is not one for the model of the run is said and left, as the run left it: a run
    that is given the list of several runs is started again with it. It is left before anything
    is loaded when the run says what it reads a test set with: the run of a decoder, and the one
    of an encoder that kept no model, by its task and the classes of its corpus.
    """
    names = args.get('test')
    if not names:
        return
    from ..predict import evaluation, predictor

    path = get_run_path(args)
    of_a_decoder, known = args['architecture'] == DECODER, {}

    def computed():
        """The computed run of a decoder, as what asks it again reads it: once."""
        if 'run' not in known:
            from ..model.decoders import elsewhere

            known['run'] = elsewhere.computed(argparse.Namespace(**args), path)
        return known['run']

    def reader():
        """What the run of an encoder that kept no model read its test set with: the task of its script, and the classes of its corpus."""
        from ..corpus import store as corpus_store
        from ..task import registry

        task = registry.load_script(os.path.realpath(sys.argv[0]))
        try:
            dataset = corpus_store.load(task.dataset, args['subset'], args['data_dir'], args['offline'])
        except corpus_store.CorpusError:
            # Without its corpus, nothing tells the tasks that the run would leave: what is wrong is that it kept no model
            raise not_kept(evaluation.missing(path, names))
        known['reader'] = evaluation.Reader(task, task.label_names(dataset))
        return known['reader']

    def not_kept(tasks):
        return evaluation.NotTested(
            f"The run did not keep its model (`--keep_model false`), which cannot be evaluated on {', '.join(tasks)}. "
            f"The run is computed again, and tested, once its results are removed: {display.shown_path(path)}")

    def to_evaluate(read_with):
        """The tasks that are still to evaluate, among the ones that are ones for the model of the run."""
        return evaluation.suited(evaluation.missing(path, names), read_with, args['task'], args['data_dir'], args['offline'])

    with open(path, encoding="utf-8") as f:
        kept = json.load(f).get("model_name")

    def loaded():
        if kept is None:
            raise not_kept(to_evaluate(known['reader']))
        # The task is the one of the run: a model that the first scripts kept has nothing that says it
        return predictor.load(task=args['task'], model_dir=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), kept))).predictor

    if of_a_decoder:
        load, reads = (lambda: computed().asked(to_evaluate(computed()))), computed
    else:
        # The model of an encoder says what it reads with, once it is loaded: it is small, and its directory is enough to predict
        load, reads = loaded, reader if kept is None else None
    try:
        evaluation.of_a_run(path, names, load, args['data_dir'], args['offline'], lenient=True, reads=reads)
    except (evaluation.NotTested, predictor.PredictError) as error:
        sys.exit(str(error))


def parse_args():
    """The arguments of the run that the script is started for: its seed is drawn when it has none, and the script stops when its results exist.

    The script first says where the values of its run come from, as soon as they are read: a run that
    is already computed says it too. The processes of a distributed training read the same ones, and say nothing.
    """
    origins = {}
    args = read_arguments(origins=origins)
    use_devices(args['devices'])
    if not is_distributed_worker():
        display.configuration([display.shown_path(os.path.abspath(args["config"])), display.shown_path(paths.CONFIG_FILE)], typed_options())

    if args["offline"]:
        os.environ["WANDB_DISABLED"] = "true"
        os.environ['TRANSFORMERS_OFFLINE'] = '1'  # transformers<4.42
        os.environ['HF_HUB_OFFLINE'] = '1'  # datasets>=2.21, transformers>=4.42

    if args['seed'] is None:
        # If no seed was provided: Pick a seed
        args['seed'] = random.randrange(2**32)
        # Check if it already was computed
        while os.path.exists(get_run_path(args)):
            # If yes pick another seed
            args['seed'] = (args['seed'] + 1) % (2**32)
        origins['seed'] = f"{IMPLICIT}: drawn, for a run that is given none"
    elif not is_distributed_worker():
        # If a seed was provided: checl whether it was already computed
        if os.path.exists(get_run_path(args)):
            # If yes do nothing
            display.write(f"This configuration was already computed (seed: {args['seed']}, model: {args['model']}).")
            show_computed(args)
            test_computed(args)
            report_status(ALREADY_COMPUTED, get_run_path(args))
            exit(0)

    if not is_distributed_worker():
        # Every argument of the run that starts, with the ones that nothing gave to it
        display.parameters(args, origins)

    return argparse.Namespace(**args)
