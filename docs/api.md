# From Python

```python
from drbenchmark import train, predict, load_corpus

run = train("cas-pos", "DrBERT-FS", epochs=2)
run.metrics["overall_f1"]

predict("cas-pos", "DrBERT-FS", ["Le patient présente une toux sèche."])

corpus = load_corpus("CAS", "pos")
corpus["test"][0]
```

The functions do what the commands do, with the same files: a run that `train` computes is one that `python -m drbenchmark.train.cli` finds, and the other way round. The package is the one of the repository: run Python from its root, or install it (`pip install -e .`). Importing it loads none of the libraries that train.

## `train(task, model, seed=0, quiet=False, **options)`

Trains a model on a task and evaluates it, as the command does for one run, and returns the run, read from its results.

- `task` is a name of task of the benchmark, and `model` a short name of `models.yaml`, a name of the HuggingFace Hub or the path of a directory.
- `options` are the options of a run: `epochs=2`, `offline=False`, `devices="cpu"`, `keep_model=False`... They are the ones of `python -m drbenchmark.train.cli --help`, and the directories `run_dir`, `output_dir` and `data_dir`. A decoder is evaluated in the same way, `train("cas-cls", "mistralai/Mistral-7B-Instruct-v0.3", architecture="decoder", prompt="default")`: see [decoders.md](./decoders.md).
- A run whose results exist is not computed again: it is returned as it was computed.
- A run that fails raises `drbenchmark.api.TrainError`. With `quiet=True`, what the run prints is kept, and is in the message of the error.

| Attribute of the run          | What it has                                                                 |
|:------------------------------|:----------------------------------------------------------------------------|
| `task`, `model`, `seed`       | Which run it is                                                             |
| `metrics`                     | Its scores on the test set                                                  |
| `validation`, `validation_metric` | The score of the validation set of the checkpoint that it kept, and its name |
| `hyperparameters`             | Its arguments                                                               |
| `path`                        | The file of its results                                                     |
| `model_dir`                   | The directory of the model that it kept: `None` when it is not there        |

## `predict(task, model, texts, seed=None, words=False)`

Returns the predictions, for texts, of the model that a run of a task kept for a model: the one of the run with the best score on the validation set, or of the run of `seed`.

- `texts` has one text for each example, or the texts of each example for a task that reads several: `[("first sentence", "second sentence")]`.
- A prediction is what a person reads: the labels of the words of a sentence, the name of a class, the names of several classes, a score, or the letters of the right answers.
- `words=True`: the sentences are already split into words, at their spaces.

`predict` is also the package that has the functions of the command: `predict.load(task, model)` loads a model once, to predict several times with it, and `predict.list_runs()` lists the runs. See [predict.md](./predict.md).

## `load_corpus(corpus, subset=None, offline=None)`

Returns a corpus, with its three splits, read where it is saved: a `DatasetDict` of the library `datasets`.

- `corpus` is the name of a corpus of the benchmark (`python -m drbenchmark.corpus.cli list`), of a corpus that was imported, or of a dataset of the HuggingFace Hub (`organisation/dataset`).
- A corpus of the Hub that is not saved yet is downloaded and saved first, unless `offline` forbids it: without a value, the one of `config.yaml`. A corpus that cannot be read raises `drbenchmark.corpus.store.CorpusError`, whose message says which command saves it.

See [corpus.md](./corpus.md).
