"""DrBenchmark: a benchmark of French biomedical language understanding.

- `corpus`: the datasets of the tasks, and the command that saves them
- `model`: the models to evaluate, and the command that saves them
- `task`: the kinds of tasks, and the table of the tasks of the benchmark
- `train`: the command that trains and evaluates a model on tasks, and what a run is
- `predict`: the command that predicts with a model that a run kept
- `metrics`: the scores of the tasks
- `tools`: what turns the results of the runs into the scores and the tables of the benchmark

Each command is run with `python -m`, e.g. `python -m drbenchmark.train.cli --help`.

From Python, `train` and `predict` are also functions, and `load_corpus` reads a corpus:

    from drbenchmark import train, predict, load_corpus

    run = train("cas-pos", "DrBERT-FS", epochs=2)
    predict("cas-pos", "DrBERT-FS", ["Le patient présente une toux sèche."])
    corpus = load_corpus("CAS", "pos")

See `drbenchmark.api`. Importing the package loads none of the libraries that train.
"""

__version__ = "0.1.0"


def load_corpus(corpus, subset=None, offline=None):
    """A corpus, with its three splits, read where it is saved: see `drbenchmark.api.load_corpus`."""
    from . import api

    return api.load_corpus(corpus, subset, offline)
