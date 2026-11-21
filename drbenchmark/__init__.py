"""DrBenchmark: a benchmark of French biomedical language understanding.

- `corpus`: the datasets of the tasks, and the command that saves them
- `model`: the models to evaluate, and the command that saves them
- `task`: the kinds of tasks, and the table of the tasks of the benchmark
- `train`: the command that trains and evaluates a model on tasks, and what a run is
- `predict`: the command that predicts with a model that a run kept
- `metrics`: the scores of the tasks
- `tools`: what turns the results of the runs into the scores and the tables of the benchmark

Each command is run with `python -m`, e.g. `python -m drbenchmark.train.cli --help`.
"""

__version__ = "0.1.0"
