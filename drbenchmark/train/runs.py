"""The runs that were computed, read from their results: `recipes/<recipe>/runs/*.json`."""

import dataclasses
import json
import os
from glob import glob

from .. import paths
from ..metrics import registry


# ---------------------------------------------------------------------------------------------
# The runs, and the models that they kept
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Run:
    """A run, from its results."""
    path: str
    task: str
    model: str
    seed: int
    # Proportion of the training set that was used
    fewshot: float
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


def read_run(path):
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    hyperparameters = results["hyperparameters"]
    scripts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "scripts")

    state = results.get("trainer_state") or {}
    validation = results.get("validation") or {}
    metric = validation.get("metric")
    # The error of a similarity score is the only score of the benchmark that is better when it is lower
    lowest = registry.LOWER_IS_BETTER
    lower_is_better = metric in lowest if metric else any(f"eval_{name}" in entry for name in lowest for entry in state.get("log_history") or [])

    model_dir, missing = None, None
    if results.get("model_name") is None:
        missing = "not kept (--keep_model false)"
    else:
        # The run wrote the path from the directory of its script
        model_dir = os.path.normpath(os.path.join(scripts_dir, results["model_name"]))
        if not os.path.isfile(os.path.join(model_dir, "config.json")):
            model_dir, missing = None, "not here"

    return Run(
        path=path,
        task=hyperparameters["task"],
        model=str(hyperparameters.get("hub_model_name") or hyperparameters["model_name"]),
        seed=hyperparameters["seed"],
        fewshot=hyperparameters.get("fewshot") if hyperparameters.get("fewshot") is not None else 1.0,
        hyperparameters=hyperparameters,
        metrics=results["metrics"],
        validation=validation.get("score", state.get("best_metric")),
        validation_metric=metric,
        lower_is_better=lower_is_better,
        model_dir=model_dir,
        missing=missing,
    )


def is_model(run, model):
    """Whether a run is the one of a model, given by its name on the HuggingFace Hub or by its path.

    A run in offline mode has the directory of the copy of its model, `models/<organisation>_<name>`
    in lower case, and its name on the Hub when it was computed by the recent scripts.
    """
    path = str(run.hyperparameters.get("model_name") or "")
    local_copy = os.path.basename(path.rstrip("/"))
    return model in (run.hyperparameters.get("hub_model_name"), path) or local_copy == model.lower().replace("/", "_")


def read_runs(task=None, model=None):
    """The runs whose results are in `recipes/<recipe>/runs/`, sorted by task, model and seed."""
    recipe = task.split("-")[0] if task else "*"
    runs = [read_run(path) for path in sorted(glob(os.path.join(paths.RECIPES_DIR, recipe, "runs", "*.json")))]
    runs = [run for run in runs if (task is None or run.task == task) and (model is None or is_model(run, model))]
    return sorted(runs, key=lambda run: (run.task, run.model, run.fewshot != 1.0, run.fewshot, run.seed))


def best_run(runs):
    """The run whose kept model is taken among the ones of a task for a model: the best one on the validation set.

    The runs on a part of the training set are not taken. None when no run kept its model.
    """
    candidates = [run for run in runs if run.model_dir is not None and run.fewshot == 1.0]
    if not candidates:
        return None

    def rank(run):
        if run.validation is None:
            return (1, 0, run.seed)
        return (0, run.validation if run.lower_is_better else -run.validation, run.seed)

    return min(candidates, key=rank)
