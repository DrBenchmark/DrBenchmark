"""A run: its name, the files that it writes, and what it is computed with.

The script of a task loads this module before the libraries that train: it must not import
what is slow to load (`torch`, `transformers`, `numpy`).
"""

import os
import json
import hashlib
import argparse
import platform
import subprocess
import dataclasses
import importlib.metadata

from .. import paths


# Arguments that do not take part in the name of a run. The name is built from what the run computes:
# its task, its model, its seed and its hyper-parameters. Where its files are, whether the network is
# used, what is kept of it and what it is computed on do not change what it computes: a run has the
# same name wherever the repository is, with or without the network, on every machine. The model is
# named by `model`: see `model.store.resolve`. The prompt of a decoder is named by what it has, `prompt_digest`, and neither
# by its name nor by its file: see `model.decoders.prompts`. The main score of a task, `main_metric`, is the one that is
# shown first among the scores that a run computes: it changes none of them. And the score that a run is given to choose its
# model, `selection_metric`, is in its name by what the run says of the epoch that it keeps, `kept_epoch`: the run that is
# given the score of its task is the run of the task. The tasks whose test set the model of a run is also evaluated on, `test`,
# change nothing to the run: each of these evaluations has results of its own, see `predict.evaluation`.
NOT_IN_RUN_NAME = (
    "config", "model_name", "hub_model_name", "output_dir", "run_dir", "data_dir", "offline", "keep_model", "devices", "strategy", "prompt", "prompt_file",
    "main_metric", "selection_metric", "test")

# The arguments that had another name: {name: earlier name}. `train_ratio`, the proportion of the training set that a
# run uses, was `fewshot`. A run is still named with the earlier name: the runs that were computed before the argument
# was renamed keep their names, and are not computed again. Their results have the earlier name too: see `written`.
EARLIER_NAMES = {"train_ratio": "fewshot"}

# The values that a run is not named with: the ones of every run that was computed before the argument existed, which
# keep their names. `method`, what a run does with its model, was the fine-tuning of all the weights of an encoder: the
# model was an encoder, had no prompt, was shown no example, and no small matrix was added to its layers.
# `kept_epoch` is the epoch whose model a run keeps, for the runs that say it: a similarity task, whose runs kept the
# epoch of the highest error of the validation set until they said which one they keep, the one of the lowest error then
# the one of the highest score of the task, and a classification or questions, whose runs kept the epoch of their highest
# accuracy before they kept the one of their highest weighted F1, or Hamming score. These runs are other runs than the
# ones of before, under other names: see `arguments.read_arguments`.
# `label_of_a_word` is the sub-token whose label is the one of its word, for the runs that say it: the ones of a model
# that is given its words one by one, FlauBERT, on a task that labels words. They scored one label per sub-token
# until they said that they score the one of the first sub-token of each word: other runs too, under other names.
# `half_precision` is asked by the runs that fine-tune an encoder with numbers of 16 bits: the other ones have no value for it.
# `shot_selection` is how a run chooses the examples that it shows to a decoder, when it does not draw them with its seed
# as every run did before there was a choice, and `shot_encoder` the encoder of the ones that are the closest to an example.
# `seed_draws` is what the seed of a run draws while the run trains, for the runs that say it: the order of the examples of
# each epoch and what the training drops. The runs that were computed before only drew with their seed the weights that
# are added to their model, a head or small matrices: they were all trained with the order and the dropout of one seed,
# the one of the library that trains. A run that says it is another run, under another name.
# `thinking` is the number of tokens that a decoder is given to think with before each answer: a run that gives it none asks
# it for its answer alone, as every run did before a run could give some.
# `trained_on` is the task that a model was trained for, in the results of its evaluation on the test set of another task,
# and `trained_on_subset` the subset of the corpus of this task: these results are named as a run is, with them. A run has
# none: its model is tested on the corpus that it was trained on.
# `optimizer` is what updates the weights of a run that trains its model, for the runs that ask for another one than the
# AdamW of the library that trains, which updated the weights of every run before a run could ask: see `OPTIMIZERS`.
UNNAMED_VALUES = {
    "method": "full_finetuning", "architecture": "encoder", "prompt_digest": None, "shots": None, "lora_r": None, "lora_alpha": None, "lora_dropout": None,
    "kept_epoch": None, "label_of_a_word": None, "half_precision": None, "shot_selection": None, "shot_encoder": None, "seed_draws": None, "thinking": None,
    "trained_on": None, "trained_on_subset": None, "optimizer": None}

# What a run that trains its model says of its seed, `seed_draws`: see `UNNAMED_VALUES`
ORDER_AND_DROPOUT = "order and dropout"

# What updates the weights of a run that trains its model, `--optimizer`. `adamw` is the optimizer of the library that
# trains, as it gives it to every training: the run that asks for it is the run that asks for none, which has no value for
# its optimizer. `muon` updates the matrices of the hidden layers of the model with Muon, and its other weights with this
# AdamW: see `optimizers`, which builds the ones that the library does not. A run that is trained with another optimizer
# than AdamW is another run, under another name.
ADAMW, MUON = "adamw", "muon"
OPTIMIZERS = (ADAMW, MUON)

# What follows the name of a run in the name of the directory of its checkpoints, which is removed at its end
CHECKPOINTS = ".checkpoints"


# `drbenchmark.train.cli` gives, in this variable of the environment, the path of a file where the run it starts
# writes what it did: it counts this way the runs that it did not have to compute again
STATUS_FILE = "DRBENCHMARK_RUN_STATUS"


ALREADY_COMPUTED, COMPUTED = "already computed", "computed"


# The libraries whose version is written in the results of a run: the ones that train and evaluate
LIBRARIES = ("torch", "transformers", "tokenizers", "datasets", "accelerate", "numpy", "scipy", "scikit-learn", "seqeval")


# The file, next to a model that a run kept, which says what the model is: `drbenchmark.predict` reads it
DESCRIPTION = "drbenchmark.json"


def report_status(status, run_path):
    """Write what the run did in the file that `drbenchmark.train.cli` asks for, when it is the one that started the run."""
    path = os.environ.get(STATUS_FILE)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"status": status, "results": os.path.abspath(run_path)}, f)


def create_run_name(args):
    if isinstance(args, argparse.Namespace):
        args = args.__dict__
    # Creating the hash using the parameters (including the seed, dataset, model, ...). An argument that was renamed
    # is hashed under its earlier name: the name of a run does not change with the name of an argument
    hashed = {
        EARLIER_NAMES.get(name, name): value for name, value in args.items()
        if name not in NOT_IN_RUN_NAME and not (name in UNNAMED_VALUES and UNNAMED_VALUES[name] == value)
    }
    hash_ = hashlib.shake_128(
        json.dumps(hashed, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest(8)
    output_name = f'DrBenchmark-{args["task"]}-{hash_}'
    return output_name


def written(hyperparameters, name):
    """The value of an argument among the hyper-parameters that the results of a run have: None when they do not have it.

    A run that was computed before an argument was renamed wrote it under its earlier name: see `EARLIER_NAMES`.
    """
    value = hyperparameters.get(name)
    if value is None and name in EARLIER_NAMES:
        value = hyperparameters.get(EARLIER_NAMES[name])
    return value


def get_run_path(args):
    if isinstance(args, argparse.Namespace):
        args = args.__dict__
    output_name = create_run_name(args)
    return os.path.join(args['run_dir'], f'{output_name}.json')


def get_model_path(args):
    """The directory of the model that a run keeps: the one of its checkpoints is this one with `CHECKPOINTS`."""
    if isinstance(args, argparse.Namespace):
        args = args.__dict__
    output_name = create_run_name(args)
    return os.path.join(args['output_dir'], f'{output_name}')


@dataclasses.dataclass
class Run:
    """What a script needs to know about the run it is doing."""
    args: object
    # Dataset with its splits: train and test, and validation for a corpus that has a validation set
    dataset: object
    # Name of the run, built from its arguments
    name: str
    # File where the results of the run are written
    path: str
    # Directory of the model that the run keeps
    model_path: str
    # The task that is trained, and the names of the outputs of its model
    task: object = None
    labels: object = None
    # What the manifest of the corpus says of where it comes from: it is written in the results
    corpus: object = None
    # What the run was trained on, once it is trained: it is written in the results too
    hardware: object = None

    @property
    def checkpoints(self):
        """Directory of the checkpoints of the training: the best one is kept as the model of the run."""
        return self.model_path + CHECKPOINTS


def code_version():
    """Commit of the repository, and whether its files were changed since: None when they are not known.

    They are not known when the repository was not cloned with git, or when git is not installed.
    """
    def git(*arguments):
        completed = subprocess.run(["git", "-C", paths.REPO_DIR, *arguments], capture_output=True, text=True, timeout=60)
        return completed.stdout.strip() if completed.returncode == 0 else None

    commit, modified = None, None
    try:
        top_level = git("rev-parse", "--show-toplevel")
        # A copy of the scripts in the repository of something else has no commit of its own
        if top_level is not None and os.path.realpath(top_level) == paths.REPO_DIR:
            commit = git("rev-parse", "HEAD")
            changes = git("status", "--porcelain", "--untracked-files=no")
            modified = None if changes is None else bool(changes)
    except (OSError, subprocess.SubprocessError):
        pass
    return {"commit": commit, "modified": modified}


def environment():
    """What the run is computed with: the versions of Python, of the libraries and of the code of the repository.

    It is written in the results of the run. Two runs that have the same arguments may not have
    been computed in the same way: by other versions of the libraries, or of the scripts.
    """
    versions = {"python": platform.python_version()}
    for library in LIBRARIES:
        try:
            versions[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            versions[library] = None
    return {**versions, **code_version()}
