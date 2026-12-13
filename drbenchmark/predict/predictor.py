"""The runs that kept a model, and a model that is loaded to predict, with its task.

The libraries that predict are only loaded when a model is: listing the runs does not need them.
"""

import json
import os
import re

from .. import paths
from ..metrics import registry as metrics_registry
from ..model import store as model_store
from ..task import registry
from ..train.run import DESCRIPTION
from ..train.runs import best_run, described_limits, limits_of, of_a_decoder, on_the_whole_corpus, read_runs


# The words of a sentence, as most datasets of the benchmark split it: the punctuation is
# apart, and the article of "l'examen" is a word with its apostrophe
WORD = re.compile(
    r"aujourd['’]hui"          # one word
    r"|\d+(?:[.,]\d+)+"        # 7,5 or 10.25
    r"|\w+['’](?=\w)"          # l' d' qu'
    r"|\w+(?:-\w+)*"           # a word, with its hyphens: glairo-sanglantes
    r"|\.{2,}"                 # ...
    r"|[^\w\s]",               # a punctuation sign
    re.IGNORECASE,
)


class PredictError(Exception):
    """What is asked for cannot be done: the message says why."""


def split_words(text):
    """The words of a sentence that is typed as a text."""
    return WORD.findall(text)


def script_of(task):
    """Path of the script that trains the models of a task of the benchmark."""
    if not registry.is_task(task):
        raise PredictError(f"{task} is not a task of the benchmark. {registry.its_tasks([task])}")
    return registry.script_of(task)


def script_for(description):
    """Path of the script that defines the task of a model, from what describes the model.

    The description that a run writes next to its model names the script, from the root of
    the repository. It is only loaded when it is a script of the recipes of this repository:
    a model, and what describes it, may come from somewhere else. Otherwise the script is
    the one of the task in the table of the tasks.

    A model that was kept before the recipes were in the directory of their language names
    its script where it was, `recipes/<recipe>/scripts/`: when it is not there any more, it
    is the same script of `recipes/fr/<recipe>/scripts/`, where the recipes of the benchmark went.
    """
    script = description.get("script")
    if script is not None:
        recipes = os.path.realpath(paths.RECIPES_DIR)
        script = os.path.realpath(os.path.join(paths.REPO_DIR, script))
        if script.endswith(".py") and os.path.commonpath([script, recipes]) == recipes:
            for place in (script, os.path.realpath(os.path.join(recipes, registry.FRENCH, os.path.relpath(script, recipes)))):
                if os.path.isfile(place) and os.path.commonpath([place, recipes]) == recipes:
                    return place
    return script_of(description["task"])


def load_task(script):
    """The task that a script of a recipe defines: what is specific to it, to train and to predict."""
    try:
        return registry.load_script(script)
    except AttributeError:
        raise PredictError(f"{script} does not define its task: a line `TASK = ...`, as the scripts of recipes/ do")


def main_scores(metrics, task=None):
    """The scores of a run that are kept for its task, or for the kind of task that its metrics are the ones of: {name: score}."""
    scores = metrics_registry.shown_scores(metrics, task)
    return scores if scores is not None else {name: value for name, value in metrics.items() if isinstance(value, float)}


def number(value):
    return "-" if value is None else f"{value:.4f}"


def list_runs(task=None, model=None):
    """A table of the runs: their scores, whether their model is there, and the one that is taken for each model."""
    # With the evaluations of the models that were trained for another task: their line says whose model they read
    runs = read_runs(task, model, evaluations=True)
    if not runs:
        return f"No run in {os.path.join(paths.RUNS_DIR, task or '*')}" \
            + (f" for the task {task}" if task else "") + (f" for the model {model}" if model else "") + "."

    taken = set()
    for name in sorted({(run.task, run.model) for run in runs}):
        best = best_run([run for run in runs if (run.task, run.model) == name])
        if best is not None:
            taken.add(best.path)

    parts, tries = any(run.train_ratio != 1.0 for run in runs), any(run.limits for run in runs)
    header = ["task", "model", "seed"] + (["train"] if parts else []) + (["max examples"] if tries else []) + ["validation", "test", "kept model"]
    rows = []
    for run in runs:
        validation = number(run.validation) + (f" ({run.validation_metric})" if run.validation_metric and run.validation is not None else "")
        test = ", ".join(f"{name} {number(score)}" for name, score in main_scores(run.metrics, run.task).items())
        kept = ("yes, taken" if run.path in taken else "yes") if run.model_dir is not None else run.missing
        part = ([f"{run.train_ratio:g}"] if parts else []) + ([described_limits(run.limits) or "-"] if tries else [])
        rows.append([run.task, run.model, str(run.seed)] + part + [validation, test, kept])

    widths = [max(len(row[column]) for row in [header] + rows) for column in range(len(header))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in [header] + rows]
    lines.append("")
    lines.append("validation: score, on the validation set, of the checkpoint that the run kept. For a task and a model, "
                 "the model that is taken is the one of the run with the best one, among the runs on the whole training set.")
    if tries:
        lines.append("max examples: the number of examples that a run was given for a split (`--max_train_samples`, `--max_val_samples`, "
                     "`--max_test_samples`). Such a run is a try: its model is not taken.")
    return "\n".join(lines)


def chosen_run(task, model, seed=None):
    """The run of a task for a model whose kept model is used, and the runs it was chosen among."""
    of_the_model = read_runs(task, model)
    if of_the_model and all(of_a_decoder(run) for run in of_the_model):
        kept = sorted(run.model_dir for run in of_the_model if run.model_dir is not None)
        raise PredictError(
            f"The runs of {task} for {model} are the ones of a decoder: the command that predicts takes the model of a run that fine-tuned an encoder.\n"
            + ("What they kept of their training is in " + ", ".join(kept) + f": {DESCRIPTION} and README.md say there how it is loaded." if kept
               else "They kept nothing of a training."))
    # The model of an encoder, when the model also has runs that asked it as a decoder
    of_the_model = [run for run in of_the_model if not of_a_decoder(run)]
    runs = [run for run in of_the_model if on_the_whole_corpus(run)]
    if not runs and of_the_model:
        raise PredictError(
            f"No run of {task} for {model} read the whole sets of its corpus: the ones of {os.path.join(paths.RUNS_DIR, task)} were given a part of the "
            "training set (`--train_ratio`) or a number of examples (`--max_train_samples`, `--max_val_samples`, `--max_test_samples`), "
            "and the model of such a run is not taken.\n"
            f"A run is computed with `python -m drbenchmark.train.cli --tasks {task} --models {model}`. `--model-dir` gives the directory of the model of another run."
        )
    if not runs:
        others = sorted({run.model for run in read_runs(task)})
        raise PredictError(
            f"No run of {task} for {model} in {os.path.join(paths.RUNS_DIR, task)}.\n"
            + ("The models that have runs of this task: " + ", ".join(others) if others else "No model has a run of this task.")
            + f"\nA run is computed with `python -m drbenchmark.train.cli --tasks {task} --models {model}`."
        )
    names = sorted({run.model for run in runs})
    if len(names) > 1:
        raise PredictError(f"{model} is the name of several models that have runs of {task}: {', '.join(names)}")

    if seed is not None:
        with_seed = [run for run in runs if run.seed == seed]
        if not with_seed:
            raise PredictError(f"No run of {task} for {model} has the seed {seed}: the seeds of its runs are "
                               + ", ".join(str(run.seed) for run in runs) + ".")
        run = with_seed[0]
        if run.model_dir is None:
            raise PredictError(f"The model of the run of {task} for {model} with the seed {seed} is {run.missing}: {run.path}")
        return run, runs

    run = best_run(runs)
    if run is None:
        raise PredictError(
            f"No run of {task} for {model} kept its model:\n"
            + "\n".join(f"  seed {run.seed}: {run.missing} ({run.path})" for run in runs)
            + "\nA run keeps its model unless it is given `--keep_model false`."
        )
    return run, runs


class Predictor:
    """A model that a run kept, loaded to predict.

    Args:
        task: the task of the model.
        directory: where the model and its tokenizer were saved.
        max_length: number of sub-word tokens the texts are cut at: the one of the run that trained the model.
        model_name: name of the model that was fine-tuned, as `task.base.model_of` gives it.
    """

    def __init__(self, task, directory, max_length=None, model_name=None):
        from transformers import AutoTokenizer

        self.task = task
        self.max_length = max_length
        # A model that was fine-tuned from one that has the code of its own classes was kept with this code:
        # it is executed when `config.yaml` names the model that was fine-tuned, as for a run
        fine_tuned = model_store.Model(model_name or str(directory), str(directory), model_name)
        if model_store.untrusted_code(fine_tuned) is not None:
            raise PredictError(model_store.untrusted_code(fine_tuned))
        code = model_store.code_options(fine_tuned)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, **code)
        # Without the name of the model that was fine-tuned, the one of its tokenizer says which model it is
        self.model_name = model_name or type(self.tokenizer).__name__
        self.model = task.model_class.from_pretrained(directory, **code)
        self.model.eval()
        self.labels = labels_of(self.model, task)

    @classmethod
    def of(cls, task, model, tokenizer, labels, max_length=None, model_name=None):
        """What predicts with a model that is already loaded, as the one that a run has just trained: nothing is read from a directory."""
        loaded = cls.__new__(cls)
        loaded.task, loaded.model, loaded.tokenizer, loaded.labels = task, model, tokenizer, list(labels)
        loaded.max_length, loaded.model_name = max_length, model_name or type(tokenizer).__name__
        return loaded

    def __call__(self, examples):
        """Predictions for examples: dictionaries that have the columns of `task.inputs`."""
        return predictions_of(self.model, self.tokenizer, self.task, self.labels, examples, self.max_length, self.model_name)


def labels_of(model, task):
    """The names that a run gave to the outputs of its model, in their order."""
    labels = [model.config.id2label[index] for index in range(model.config.num_labels)]
    unnamed = labels == [f"LABEL_{index}" for index in range(len(labels))]
    if unnamed and task.labels is not None and len(task.labels) == len(labels):
        # A model that the first scripts saved without these names, for a task that knows them without its dataset
        return list(task.labels)
    return labels


def predictions_of(model, tokenizer, task, labels, examples, max_length=None, model_name=None):
    """What a model predicts for examples, one after the other, on the device that it is on.

    `task` is what reads the examples, dictionaries that have the columns of its `inputs`: the task
    of the model, or another one of its kind, whose examples the model gives its own classes,
    `labels`. A model that was being trained goes back to its training afterwards.
    """
    import torch

    device, training = next(model.parameters()).device, model.training
    model.eval()
    predictions = []
    try:
        with torch.no_grad():
            for example in examples:
                encoded = task.encode(example, tokenizer, max_length, model_name)
                inputs = {name: torch.tensor([values], device=device) for name, values in encoded["inputs"].items()}
                logits = model(**inputs).logits[0]
                predictions.append(task.decode(logits.float().cpu().numpy(), encoded, labels))
    finally:
        model.train(training)
    return predictions


# ---------------------------------------------------------------------------------------------
# A model that is loaded
# ---------------------------------------------------------------------------------------------

class Model:
    """A model that a run kept, with the task it was trained for.

    Attributes:
        name: the name of the task, e.g. `cas-pos`.
        task: what the script of the task defines.
        labels: the names of the outputs of the model.
        description: what is known of the model: the model that was fine-tuned, the seed, the scores.
    """

    def __init__(self, name, task, predictor, description):
        self.name = name
        self.task = task
        self.predictor = predictor
        self.labels = predictor.labels
        self.description = description

    def example(self, *texts, words=False):
        """An example of the task, from the texts that it reads, in the order of `task.inputs`.

        A text which is the words of a sentence is split into words: at its spaces when
        `words` says that it is already split, as the datasets of the benchmark are otherwise.
        """
        columns = self.task.inputs
        if len(texts) != len(columns):
            raise PredictError(
                f"{self.name} reads {len(columns)} text{'s' if len(columns) > 1 else ''} ({', '.join(columns)}): {len(texts)} given")
        return {
            column: (text.split() if words else split_words(text)) if kind == "words" else text
            for (column, kind), text in zip(columns.items(), texts)
        }

    def predict(self, examples):
        """The predictions for examples: dictionaries that have the columns of `task.inputs`."""
        return self.predictor(examples)


def load(task=None, model=None, seed=None, model_dir=None):
    """Load the model that a run kept: the one of a task for a model, or the one of a directory."""
    description = {}
    if model_dir is not None:
        if os.path.isfile(os.path.join(model_dir, "adapter_config.json")):
            raise PredictError(f"{model_dir} has the small matrices that a decoder trained (adapter_config.json): the command that predicts takes the model of a run "
                               f"that fine-tuned an encoder. README.md says there how they are loaded.")
        if not os.path.isfile(os.path.join(model_dir, "config.json")):
            raise PredictError(f"{model_dir} is not the directory of a model: it has no config.json")
    else:
        if task is None or model is None:
            raise PredictError("give the task and the model that was fine-tuned, or the directory of a kept model")
        run, runs = chosen_run(task, model, seed)
        model_dir = run.model_dir
        description = {
            "task": run.task, "model": run.model, "seed": run.seed, "max_length": run.hyperparameters.get("max_position_embeddings"),
            "validation": {"metric": run.validation_metric, "score": run.validation},
            "metrics": run.metrics, "results": run.path,
            # The number of runs the model was chosen among: one when its seed is given
            "chosen_among": 1 if seed is not None else len([other for other in runs if other.model_dir is not None]),
        }

    # What the run wrote next to its model
    written = os.path.join(model_dir, DESCRIPTION)
    if os.path.isfile(written):
        with open(written, encoding="utf-8") as f:
            description = {**description, **json.load(f)}
    elif task is not None:
        description.setdefault("task", task)
    if "task" not in description:
        raise PredictError(
            f"{model_dir} has no {DESCRIPTION}, which says what the task of the model is: "
            "it was kept by an earlier version of the scripts. Give its task with --task.")
    if description.get("architecture") == "decoder":
        raise PredictError(f"{model_dir} has the weights of a decoder that a run trained ({description.get('method')}): the command that predicts takes the model of a run "
                           "that fine-tuned an encoder. README.md says there how they are loaded.")

    # Once the model is found: what predicts is slow to load
    script = script_for(description)
    task_of_the_model = load_task(script)
    predictor = Predictor(task_of_the_model, model_dir, max_length=description.get("max_length"), model_name=description.get("model"))
    description["directory"] = model_dir
    return Model(description["task"], predictor.task, predictor, description)


def what_is_loaded(model):
    """A line that says which model predicts."""
    description = model.description
    name = description.get("model") or description["directory"]
    if os.path.isabs(name):
        # A model that is not one of the HuggingFace Hub: the name of its directory
        name = os.path.basename(os.path.normpath(name))
    line = f"Model: {name} fine-tuned on {model.name}"
    if description.get("seed") is not None:
        line += f", seed {description['seed']}"
    validation = description.get("validation") or {}
    if validation.get("score") is not None:
        line += f" (validation{' ' + validation['metric'] if validation.get('metric') else ''}: {validation['score']:.4f}"
        if description.get("chosen_among", 1) > 1:
            line += f", the best of the {description['chosen_among']} runs that kept their model"
        line += ")"
    # A try is only taken when its directory is given
    limits = limits_of(description.get("hyperparameters") or {})
    if limits:
        line += f". It is the model of a try, which was given a number of examples: {described_limits(limits)}"
    return line
