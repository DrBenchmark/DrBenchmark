"""The benchmark from Python: train a model on a task, predict with the model that a run kept, and read a corpus.

    from drbenchmark import train, predict, load_corpus

    run = train("cas-pos", "DrBERT-FS", epochs=2)
    run.metrics["overall_f1"]
    predict("cas-pos", "DrBERT-FS", ["Le patient présente une toux sèche."])
    corpus = load_corpus("CAS", "pos")

These functions do what the commands do, `python -m drbenchmark.train.cli`,
`python -m drbenchmark.predict.cli` and `python -m drbenchmark.corpus.cli`, with the same files.
The libraries that train are only loaded when a function needs them.
"""

import subprocess

import yaml

from . import paths


class TrainError(Exception):
    """A run did not end as it should: the message says which one."""


def options_of_a_run():
    """The names of the options of a run: the ones of the script of a task, but what says which run it is."""
    import argparse

    from .train import arguments

    names = arguments.add_arguments(argparse.ArgumentParser(), but=("config", "model_name", "seed"))
    return names


def train(task, model, seed=0, quiet=False, **options):
    """Train a model on a task and evaluate it, as the command that trains does for one run: the run, read from its results.

    - `task` is a name of task of the benchmark, and `model` a short name of `models.yaml`, a
      name of the HuggingFace Hub or the path of a directory.
    - `options` are the options of a run, the ones of `python -m drbenchmark.train.cli --help`:
      `epochs=2`, `offline=False`, `devices="cpu"`...
    - A run whose results exist is not computed again: it is returned as it was computed.
    - `quiet` keeps what the run prints: it is in the message of the error of a run that fails.

    The run has its scores (`metrics`), the score of its checkpoint on the validation set, the
    file of its results (`path`) and the directory of the model that it kept (`model_dir`).
    """
    from .task.registry import TASKS, command
    from .train import arguments, run as run_module, runs

    if task not in TASKS:
        raise ValueError(f"{task} is not a task of the benchmark. Its tasks are: {', '.join(sorted(TASKS))}")
    # An option that is given under its earlier name is read, `fewshot` for `train_ratio`: a line says its name of today
    options = arguments.renamed(options, "the options of the run")
    unknown = sorted(set(options) - set(options_of_a_run()))
    if unknown:
        raise TypeError(f"{', '.join(unknown)}: not an option of a run. The options of a run are: {', '.join(options_of_a_run())}")
    # An option that takes several values, as the tasks that the model of the run is also tested on, is given them one by one
    given = [argument for name, value in options.items() if value is not None
             for argument in (f"--{name}", *([str(one) for one in value] if isinstance(value, (list, tuple)) else [str(value)]))]
    script = command(task, str(model), ["--seed", str(seed), *given])
    try:
        path = run_module.get_run_path(arguments.read_arguments(script[2:]))
    except SystemExit as stopped:
        # An option whose value the script of the task refuses: it wrote why
        raise ValueError(f"The options of the run are refused: {stopped.code}" if isinstance(stopped.code, str) else "The options of the run are refused.")

    completed = subprocess.run(script, capture_output=quiet, text=True)
    if completed.returncode != 0:
        said = f":\n{(completed.stdout + completed.stderr)[-3000:]}" if quiet else "."
        raise TrainError(f"The run of {task} for {model} with the seed {seed} failed with the exit code {completed.returncode}{said}")
    return runs.read_run(path)


def predict(task, model, texts, seed=None, words=False):
    """The predictions, for texts, of the model that a run of a task kept for a model.

    - The model is the one of the run with the best score on the validation set, or of the run of `seed`.
    - `texts` has one text for each example, or the texts of each example for a task that reads
      several: `[("first sentence", "second sentence")]`.
    - `words`: the sentences are already split into words, at their spaces.

    A prediction is what a person reads: the labels of the words of a sentence, the name of a
    class, the names of several classes, a score, or the letters of the right answers. To
    predict several times with the same model, load it once: `drbenchmark.predict.load(task, model)`.
    """
    from .predict import predictor

    loaded = predictor.load(task, model, seed)
    examples = [loaded.example(*((text,) if isinstance(text, str) else text), words=words) for text in texts]
    return loaded.predict(examples)


def load_corpus(corpus, subset=None, offline=None):
    """A corpus, with its splits, read where it is saved: `load_corpus("CAS", "pos")["test"]`.

    - `corpus` is the name of a corpus of the benchmark (`python -m drbenchmark.corpus.cli list`),
      of a corpus that was imported, or of a dataset of the HuggingFace Hub (`organisation/dataset`).
    - A corpus of the Hub that is not saved yet is downloaded and saved first, unless `offline`
      forbids it: without a value, the one of `config.yaml`.
    """
    from .corpus import store

    if offline is None:
        with open(paths.CONFIG_FILE, encoding="utf-8") as f:
            offline = bool((yaml.safe_load(f) or {}).get("offline", False))
    return store.load(corpus, subset, offline=offline)
