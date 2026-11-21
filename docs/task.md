# Tasks

A task of the benchmark is a Python script and a YAML file in the recipe of its corpus, with a line in the table of the tasks.

| What                                                   | Where                                                                                          |
|:-------------------------------------------------------|:-----------------------------------------------------------------------------------------------|
| The table of the tasks                                 | `TASKS`, in [drbenchmark/task/registry.py](../drbenchmark/task/registry.py)                    |
| The script of a task                                   | `recipes/<recipe>/scripts/<task>.py`: `pos.py`, `cls.py`, `ner.py`, `regr.py`, `mcqa.py`       |
| Its hyper-parameters, its name and its dataset         | `recipes/<recipe>/yaml/<task>.yaml`                                                            |
| Its launcher, a shortcut for a shell                   | `recipes/<recipe>/scripts/run_<task>.sh`                                                       |
| The description of the corpus and of its tasks         | `recipes/<recipe>/README.md`, and the table of [recipes/README.md](../recipes/README.md)       |

- **A task is named `<recipe>-<task>`**: `cas-pos`, `quaero-ner_medline`. The name says its kind: `pos` and `ner` label words, `cls` gives a class or several labels, `regr` a similarity score, `mcqa` the answers of a question.
- **A script only states what is specific to its task**, in a line `TASK = ...`: the dataset, the columns, the text that the model reads. The code that trains and evaluates is in the package, with one module for each kind of task.
- **The same script trains and predicts**: the command that predicts loads it, and builds what the model reads with the same function.

| Kind of task                         | Module of [drbenchmark/task/](../drbenchmark/task/)   |
|:-------------------------------------|:------------------------------------------------------|
| A label for each word (POS, NER)     | `token_classification`                                |
| One class for a text                 | `sequence_classification`                             |
| Several labels for a text            | `multi_label_classification`                          |
| A similarity score for two sentences | `regression`                                          |

`base` has what a task is for the package (`Task`): how an example is given to a model (`encode`), how its output is read (`decode`), what a model should predict for an annotated example (`reference`), and its scores (`metrics`).

[adding_a_task.md](./adding_a_task.md) adds a task in seven steps, from a template recipe. The scores of each kind of task are in [metrics.md](./metrics.md).
