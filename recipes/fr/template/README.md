# MyCorpus

This directory is the template of a recipe: [docs/adding_a_task.md](../../../docs/adding_a_task.md) says how to make a task of the benchmark of it. This file is the README of the recipe, to fill in.

TODO: what the corpus is, where it comes from and how to cite it.

## Data

TODO: where the corpus is hosted, e.g. on the HuggingFace Hub ([DrBenchmark/MyCorpus](https://huggingface.co/datasets/DrBenchmark/MyCorpus)), and the size of its splits.

| Train | Validation | Test |
|------:|-----------:|-----:|
|  TODO |       TODO | TODO |

The corpus is saved in `corpora/mycorpus/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download DrBenchmark/MyCorpus`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first.

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks mycorpus-cls --models "Dr-BERT/DrBERT-7GB"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/fr/mycorpus/scripts/run_cls.sh "Dr-BERT/DrBERT-7GB"
```

## Classification

TODO: what a model has to predict for a text, and the classes.

- **Launcher**: `run_cls.sh` (configuration: `yaml/cls.yaml`)
- **Metric**: weighted F1
