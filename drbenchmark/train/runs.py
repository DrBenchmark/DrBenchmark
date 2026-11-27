"""The runs that were computed, read from their results: `runs/<task>/*.json`."""

import dataclasses
import json
import os
from glob import glob

from .. import paths
from ..metrics import registry
from ..model.methods import WITH_ADAPTERS, WITHOUT_TRAINING
from ..model.store import is_same, name_in_results
from .run import written


# ---------------------------------------------------------------------------------------------
# The runs, and the models that they kept
# ---------------------------------------------------------------------------------------------

# What the directory of a kept model has: the configuration of a model, or the one of the small matrices that a decoder trained
KEPT_FILES = ("config.json", "adapter_config.json")
# The score of the validation set that chooses the epoch of a decoder which is trained
LOSS = "loss"
DECODER = "decoder"


def of_a_decoder(run):
    """Whether a run is the one of a decoder: what it kept of its training is not a model that the command which predicts loads."""
    return run.hyperparameters.get("architecture") == DECODER


# The options that give a run at most a number of examples of a split, and how each split is named when they are displayed
LIMITS = {"max_train_samples": "train", "max_val_samples": "validation", "max_test_samples": "test"}


def limits_of(hyperparameters):
    """The numbers of examples that a run was given for its splits: {option: number}, empty for a run that was given none.

    `--max_train_samples`, `--max_val_samples` and `--max_test_samples` are there to try a command
    quickly. A run that was given one is a try: it was not trained, validated or tested on the
    whole sets, so its model is not taken to predict and its scores are not the ones of its task.
    """
    return {name: hyperparameters[name] for name in LIMITS if hyperparameters.get(name) is not None}


def described_limits(limits):
    """The numbers of examples that a run was given, as they are displayed: `train 8, validation 3, test 3`."""
    return ", ".join(f"{split} {limits[name]}" for name, split in LIMITS.items() if name in limits)


def main_scores(metrics):
    """The scores of a run that are numbers, and the averaged F1 of a classification: {name: score}."""
    scores = {}
    for name, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            scores[name] = value
        elif isinstance(value, dict) and name in ("macro avg", "weighted avg") and "f1-score" in value:
            scores[f"{name} f1-score"] = value["f1-score"]
    return scores


def shown_scores(task, metrics, main=None):
    """The scores of the test set that a run shows: the ones that are kept of a task of its kind, or else its scores that are numbers.

    `main` is the main score that the task is given: it is shown first, before the ones that are kept.
    """
    if registry.kind_of(task or "") is not None:
        try:
            return registry.scores_of(task, metrics, main)
        except (KeyError, TypeError):
            pass
    return main_scores(metrics)


def train_ratio_of(hyperparameters):
    """The proportion of the training set that a run used, from the hyper-parameters of its results: 1.0 when they do not say it.

    A run that was computed before the option was renamed wrote it as `fewshot`: see `run.EARLIER_NAMES`.
    """
    ratio = written(hyperparameters, "train_ratio")
    return 1.0 if ratio is None else ratio


@dataclasses.dataclass
class Run:
    """A run, from its results."""
    path: str
    task: str
    model: str
    seed: int
    # Proportion of the training set that was used
    train_ratio: float
    hyperparameters: dict
    metrics: dict
    # Score on the validation set of the checkpoint that the run kept, and the name of this score when it is known
    validation: float
    validation_metric: str
    lower_is_better: bool
    # Directory of the model that the run kept: None when it is not there
    model_dir: str
    # Why the model is not there
    missing: str = None
    # The numbers of examples that the run was given for its splits, when it is a try: see `limits_of`
    limits: dict = dataclasses.field(default_factory=dict)
    # For the results of an evaluation, the task that the model was trained for: None for a run, whose model is tested on its own corpus
    trained_on: str = None


def read_run(path):
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    hyperparameters = results["hyperparameters"]

    state = results.get("trainer_state") or {}
    validation = results.get("validation") or {}
    metric = validation.get("metric")
    # The error of a similarity score is the only score of the benchmark that is better when it is lower, with the loss
    # that chooses the epoch of a decoder which is trained
    lowest = registry.LOWER_IS_BETTER | {LOSS}
    lower_is_better = metric in lowest if metric else any(f"eval_{name}" in entry for name in registry.LOWER_IS_BETTER for entry in state.get("log_history") or [])

    model_dir, missing = None, None
    trained_on = hyperparameters.get("trained_on")
    if trained_on is not None:
        # The results of an evaluation: a model that a run trained for another task, on the test set of this one
        missing = f"the one of a run of {trained_on}"
    elif results.get("model_name") is None:
        # A run that trained nothing, as the one of a decoder that is only asked its answers, has no model of its own,
        # and the one of a decoder that was trained keeps none
        method = hyperparameters.get("method")
        if method in WITHOUT_TRAINING:
            missing = f"not trained ({method})"
        elif hyperparameters.get("architecture") == DECODER and not (method in WITH_ADAPTERS and hyperparameters.get("keep_model") is False):
            # All the weights of a decoder are only kept when it is asked, and a run of before kept nothing of a decoder
            missing = "not kept (a decoder)"
        else:
            missing = "not kept (--keep_model false)"
    else:
        # The run wrote the path from the directory of its results
        model_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), results["model_name"]))
        # A model, or the small matrices that a decoder trained
        if not any(os.path.isfile(os.path.join(model_dir, name)) for name in KEPT_FILES):
            model_dir, missing = None, "not here"

    return Run(
        path=path,
        task=hyperparameters["task"],
        model=name_in_results(hyperparameters),
        seed=hyperparameters["seed"],
        train_ratio=train_ratio_of(hyperparameters),
        hyperparameters=hyperparameters,
        metrics=results["metrics"],
        validation=validation.get("score", state.get("best_metric")),
        validation_metric=metric,
        lower_is_better=lower_is_better,
        model_dir=model_dir,
        missing=missing,
        limits=limits_of(hyperparameters),
        trained_on=trained_on,
    )


def is_model(run, model):
    """Whether a run is the one of a model, given by its name on the HuggingFace Hub or by its path: see `model.store.is_same`."""
    hyperparameters = run.hyperparameters
    return is_same(model, (run.model, hyperparameters.get("model"), hyperparameters.get("hub_model_name"), hyperparameters.get("model_name")))


def read_runs(task=None, model=None, evaluations=False):
    """The runs whose results are in `runs/<task>/`, sorted by task, model and seed.

    The results of the evaluation of a model on the test set of another task than its own are with
    the runs of the task that is tested: they are read with `evaluations`, and are not runs of this
    task, whose model was trained for it.
    """
    runs = [read_run(path) for path in sorted(glob(os.path.join(paths.RUNS_DIR, task or "*", "*.json")))]
    runs = [run for run in runs if (task is None or run.task == task) and (model is None or is_model(run, model)) and (evaluations or run.trained_on is None)]
    # The runs on the whole sets first, then the ones on a part of the training set, then the tries
    return sorted(runs, key=lambda run: (run.task, run.model, run.trained_on or "", bool(run.limits), run.train_ratio != 1.0, run.train_ratio, run.seed))


def on_the_whole_corpus(run):
    """Whether a run read the whole sets of its corpus: neither a part of the training set (`--train_ratio`), nor at most a number of examples."""
    return run.train_ratio == 1.0 and not run.limits


def best_run(runs):
    """The run whose kept model is taken among the ones of a task for a model: the best one on the validation set.

    The runs on a part of the training set are not taken, nor the tries, which were given a
    number of examples: their score on the validation set is not the one of the other runs. The
    runs of a decoder are not taken either: what they kept is not a model that predicts as the one
    of an encoder does. None when no run kept such a model.
    """
    candidates = [run for run in runs if run.model_dir is not None and on_the_whole_corpus(run) and not of_a_decoder(run)]
    if not candidates:
        return None

    def rank(run):
        if run.validation is None:
            return (1, 0, run.seed)
        return (0, run.validation if run.lower_is_better else -run.validation, run.seed)

    return min(candidates, key=rank)
