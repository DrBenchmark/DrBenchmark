# Documentation

The [main README](../README.md) presents the benchmark and how to run it. These pages go further.

| Page                                    | What it is                                                                                              |
|:----------------------------------------|:--------------------------------------------------------------------------------------------------------|
| [tutorial.md](./tutorial.md)            | One task and one model, step by step, with what each command prints: train, collect the scores, predict |
| [adding_a_task.md](./adding_a_task.md)  | A guide to add a task, from a template recipe                                                           |
| [corpus.md](./corpus.md)                | The corpora: the format they are saved in, their catalogue, the command that manages them, a corpus of your own |
| [languages.md](./languages.md)          | The corpora that the catalogue has in other languages than French, and their tasks                      |
| [model.md](./model.md)                  | The models: `models.yaml` and its short names, the copies, the models that the runs kept                |
| [decoders.md](./decoders.md)            | The models that generate a text: their methods, the prompts of a task, how an answer is read            |
| [task.md](./task.md)                    | What a task is: its script, its YAML file and its kind                                                  |
| [train.md](./train.md)                  | The command that trains: the runs, their names and their results, the GPUs, SLURM                       |
| [predict.md](./predict.md)              | Predicting with a model that a run kept                                                                 |
| [metrics.md](./metrics.md)              | The scores of each kind of task, and the command that scores predictions                                |
| [tools.md](./tools.md)                  | The tools: from the runs to the tables, the errors of a run, the analyses                               |
| [api.md](./api.md)                      | The benchmark from Python: `from drbenchmark import train, predict, load_corpus`                        |
| [migration.md](./migration.md)          | Coming from the layout of the repository before the package `drbenchmark`                               |

The package has one sub-package for each of these subjects, and each of them has its command:

```bash
python -m drbenchmark.corpus.cli --help
python -m drbenchmark.model.cli --help
python -m drbenchmark.train.cli --help
python -m drbenchmark.predict.cli --help
python -m drbenchmark.metrics.cli --help
python -m drbenchmark.tools.cli
```

The commands are run from the root of the repository, or from any directory once the package is installed (`pip install -e .`): they find the files of the repository from the location of the package.

| Directory of the repository     | What it has                                                                      |
|:--------------------------------|:---------------------------------------------------------------------------------|
| `drbenchmark/`                  | The package                                                                      |
| `recipes/fr/<recipe>/`          | The script, the YAML file and the prompts of each task of a corpus, and its description |
| `recipes/<language>/<recipe>/`  | The same for a corpus of another language: `recipes/es/pharmaconer/`             |
| `corpora/<corpus>/<subset>/`    | The corpora that are saved, in one format, with their manifests                  |
| `models/pretrained/`            | The copies of the models that are fine-tuned, under their names                  |
| `models/fine_tuned/<task>/`     | The models that the runs kept                                                    |
| `runs/<task>/`                  | The results of the runs: one JSON file per run                                   |
| `reports/`                      | What the tools write: the scores, the tables and the figures                     |
| `slurm/`                        | The profiles of the SLURM clusters                                               |
| `logs/`                         | The logs of the jobs, and of the runs that are done at the same time             |
| `notebooks/`                    | A notebook that shows the predictions of a model                                 |
| `tests/`                        | The tests, laid out as the package                                               |
