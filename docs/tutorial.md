# Tutorial: train a task, collect its scores, test the model on a sentence

This tutorial goes through the benchmark with one task and one model, from the installation to a model that labels a sentence of yours:

1. [train a model on a task](#1-train-a-model-on-a-task): [DrBERT](https://huggingface.co/Dr-BERT/DrBERT-7GB) learns to recognise the entities of the MEDLINE titles of [QUAERO](../recipes/fr/quaero/), which is the task `quaero-ner_medline`;
2. [do a second run](#2-do-a-second-run), as a score of the benchmark is the average of several runs;
3. [collect the scores](#3-collect-the-scores) of the runs;
4. [test the model on a sentence](#4-test-the-model-on-a-sentence) that is typed;
5. [look at the errors of the model](#5-look-at-the-errors-of-the-model) on the test set;
6. [free the disk space](#6-free-the-disk-space) that the models take.

The task is a small one, with 833 titles to train on, and the tutorial trains for 5 epochs: a run takes a little more than one minute on a laptop with a GPU, and more without one, once the model and the dataset are downloaded. The outputs that are shown are the ones of such a laptop, a MacBook Pro (M1 Pro). Yours have other dates and other paths, and scores that are close to these ones: a training does not give exactly the same numbers on every machine.

## Before starting

```bash
git clone https://github.com/DrBenchmark/DrBenchmark
cd DrBenchmark
conda create -n DrBenchmark python pip
conda activate DrBenchmark
pip install -r requirements.txt
```

The commands of the tutorial are typed at the root of the repository. The first run downloads the model and the corpus from the HuggingFace Hub: nothing else has to be prepared. Each run keeps a model of 445 MB.

## 1. Train a model on a task

```bash
python -m drbenchmark.train.cli --tasks quaero-ner_medline --models Dr-BERT/DrBERT-7GB --offline false --epochs 5
```

- `--tasks`: the task, one of the 34 names that [recipes/README.md](../recipes/README.md) describes. `python -m drbenchmark.train.cli --help` lists them, with the same tasks in the other languages of two corpora (`e3c-ner_clinical@en`). Several names can be given, or `all` for the 34 tasks.
- `--models`: the model to fine-tune, by its name on the HuggingFace Hub, by its short name of `models.yaml` (`DrBERT-FS`) or by the path of its directory. Without `--models`, the models are the ones of `models.yaml`.
- `--offline false`: the network is used. The corpus is downloaded from the HuggingFace Hub and saved in `corpora/quaero/medline/`, where the next runs read it, and the model is read from the Hub. Without it nothing is downloaded: the corpus and the model have to be saved first. This is the default mode of the repository, for a machine without network access (see [Running the benchmark](../README.md#running-the-benchmark)).
- `--epochs 5`: 5 epochs instead of the 15 of the task, to make the tutorial short. The hyper-parameters of a task are in its YAML file, [recipes/fr/quaero/yaml/ner.yaml](../recipes/fr/quaero/yaml/ner.yaml): a run of the benchmark is given none on its command line.

```plain
2026-11-26 18:46:19 INFO::Run 1 of 1: quaero-ner_medline, Dr-BERT/DrBERT-7GB, seed 0
...
Configuration: recipes/fr/quaero/yaml/ner.yaml, then config.yaml, then the command line (--model_name Dr-BERT/DrBERT-7GB --seed 0 --epochs 5 --subset medline --offline false)
...
Training: 833 examples, 5 epochs, 265 steps

                    validation set (832 examples)
 epoch  train loss    loss  overall precision  overall recall  overall f1  overall accuracy  macro f1
     1      0.8764  0.6365             0.4920          0.4953      0.4937            0.8144    0.3183  *
     2      0.4132  0.5982             0.5027          0.5381      0.5198            0.8285    0.3838  *
     3      0.2016  0.6705             0.4981          0.5812      0.5365            0.8256    0.4077
     4      0.0965  0.6954             0.5571          0.5705      0.5638            0.8456    0.4485  *
     5      0.0424  0.7424             0.5636          0.5781      0.5707            0.8459    0.4609  *

* The model of epoch 5 is kept: overall accuracy 0.8459 on the validation set.
...
Test set: 833 examples
    overall f1        0.5671
    overall accuracy  0.8412
Results: runs/quaero-ner_medline/DrBenchmark-quaero-ner_medline-66765a58aa49255c.json
2026-11-26 18:47:32 INFO::1 run(s): 1 computed, 0 already computed, 0 failed
```

The run first says where its values come from: the YAML file of its task, then `config.yaml`, whose values are the ones of every task, then the options of its command line, which the command gives it. Each one takes the place of the values before it: `--epochs 5` is here instead of the 15 epochs of the YAML file. It then lists every argument that it has, `Parameters:`, with where each value comes from: one of these files, the command line, or `implicit` for what nothing gave to it, as its method and the device that it is computed on ([train.md](./train.md) shows this list).

The model is trained on the training set, and evaluated on the validation set after each epoch: each line of the table is an epoch, with the loss of the training, then the loss and the scores of the validation set, under the title that names it. A star marks an epoch whose model is the best one so far, by the score that chooses the model of the task: the accuracy for this one. The best one is the model of the run: it is evaluated on the test set, whose scores come last, and kept. The run writes:

- its results, `runs/quaero-ner_medline/DrBenchmark-quaero-ner_medline-66765a58aa49255c.json`: its scores and its predictions on the test set, its hyper-parameters and the versions that computed it;
- its model, `models/fine_tuned/quaero-ner_medline/DrBenchmark-quaero-ner_medline-66765a58aa49255c/`.

The name of a run is built from what it computes: its task, its model, its seed and its hyper-parameters. The same command names the same run, on every machine, with or without the network.

## 2. Do a second run

The same command, a second time, computes nothing: the results of its run exist. It shows the scores that the run got on its test set, and where its results are.

```bash
python -m drbenchmark.train.cli --tasks quaero-ner_medline --models Dr-BERT/DrBERT-7GB --offline false --epochs 5
```

```plain
2026-11-26 18:47:32 INFO::Run 1 of 1: quaero-ner_medline, Dr-BERT/DrBERT-7GB, seed 0
...
This configuration was already computed (seed: 0, model: Dr-BERT/DrBERT-7GB).

Test set: 833 examples
    overall f1        0.5671
    overall accuracy  0.8412
Results: runs/quaero-ner_medline/DrBenchmark-quaero-ner_medline-66765a58aa49255c.json
2026-11-26 18:47:32 INFO::1 run(s): 0 computed, 1 already computed, 0 failed
```

A score of the benchmark is the average of several runs that only differ by their seed: 4 runs in the paper. The command gives the seed 0 to the first run of a task for a model, the seed 1 to the second one, and so on. With `--nb-run 2`, the first run is skipped and the second one is computed:

```bash
python -m drbenchmark.train.cli --tasks quaero-ner_medline --models Dr-BERT/DrBERT-7GB --offline false --epochs 5 --nb-run 2
```

```plain
2026-11-26 18:47:32 INFO::Run 1 of 2: quaero-ner_medline, Dr-BERT/DrBERT-7GB, seed 0
...
This configuration was already computed (seed: 0, model: Dr-BERT/DrBERT-7GB).
...
2026-11-26 18:47:33 INFO::Run 2 of 2: quaero-ner_medline, Dr-BERT/DrBERT-7GB, seed 1
...

task                model               seed  run               test set
quaero-ner_medline  Dr-BERT/DrBERT-7GB  0     already computed  overall f1 0.5671, overall accuracy 0.8412
quaero-ner_medline  Dr-BERT/DrBERT-7GB  1     computed          overall f1 0.5653, overall accuracy 0.8399
2026-11-26 18:48:47 INFO::2 run(s): 1 computed, 1 already computed, 0 failed
```

With several runs, the command ends with a table of them: what each run did, and what it got on its test set.

A benchmark that was interrupted is resumed in the same way: the same command only computes the runs that are missing. A run with other options, `--epochs 15` for instance, is another run, with its own results and its own model.

## 3. Collect the scores

```bash
python -m drbenchmark.tools.cli collect-and-average-scores
```

```plain
Reading run results...
Dumping to reports/results.json
Averaging runs...
Dumping to reports/overall_averaged_metrics.json
Dumping to reports/overall_std_metrics.json
```

The tool reads the results of every run of every task. `reports/results.json` has the scores of each run on the test set, by model then by task. The two other files have their averages and their standard deviations.

```json
{
    "Dr-BERT/DrBERT-7GB": {
        "quaero|ner_medline|1.0": {
            "overall_f1": [
                0.5653355634538993,
                0.567062818336163
            ],
            "overall_accuracy": [
                0.8399411277711342,
                0.8412289577775733
            ]
        }
    }
}
```

`1.0` is the part of the training set that the runs were trained on: the whole of it.

The table of the benchmark has one row for each score of each task and one column for each model, with the average of its runs:

```bash
python -m drbenchmark.tools.cli build-excel-table-of-scores --nb-run 2 --csv --std
```

```plain
dataset,task,metric,Dr-BERT/DrBERT-7GB,Dr-BERT/DrBERT-7GB (std)
CAS,POS,F1,,
ESSAI,POS,F1,,
QUAERO,NER EMEA,F1,,
QUAERO,NER MEDLINE,F1,56.62,0.12
E3C,NER Clinical,F1,,
...
```

The F1 of the two runs is 56.62 on average, and their standard deviation is 0.12. The other tasks have no run. The table expects 4 runs for a task: `--nb-run 2` is for the two runs of the tutorial. Without `--csv`, it is written in an Excel file, `reports/overall_results_2runs.xlsx`. The other tools that read the runs are described in [tools.md](./tools.md).

## 4. Test the model on a sentence

Each run kept its best model. The command that predicts lists the runs and their models:

```bash
python -m drbenchmark.predict.cli --list
```

```plain
task                model               seed  validation                 test                        kept model
quaero-ner_medline  Dr-BERT/DrBERT-7GB  0     0.8459 (overall_accuracy)  f1 0.5671, accuracy 0.8412  yes, taken
quaero-ner_medline  Dr-BERT/DrBERT-7GB  1     0.8416 (overall_accuracy)  f1 0.5653, accuracy 0.8399  yes

validation: score, on the validation set, of the checkpoint that the run kept. For a task and a model, the model that is taken is the one of the run with the best one, among the runs on the whole training set.
```

The model that predicts is the one of the run of seed 0, which has the best score on the validation set. `--seed 1` takes the other one.

```bash
python -m drbenchmark.predict.cli --task quaero-ner_medline --model Dr-BERT/DrBERT-7GB "Une femme de 44 ans était hospitalisée pour une toux sèche."
```

```plain
Model: Dr-BERT/DrBERT-7GB fine-tuned on quaero-ner_medline, seed 0 (validation overall_accuracy: 0.8459, the best of the 2 runs that kept their model)
Une [femme de 44 ans]/LIVB était hospitalisée/PROC pour une [toux sèche]/DISO .
```

An entity is followed by its class, and its words are between brackets when it has several: a living being (`LIVB`), a procedure (`PROC`) and a disorder (`DISO`), three of the ten classes of QUAERO, which [its README](../recipes/fr/quaero/README.md) lists. The other words are in no entity.

- Without a sentence, the command asks for sentences, until an empty line.
- `--input sentences.txt` labels the sentences of a file, and `--evaluate corpus.conll` scores the model on an annotated corpus of yours: [predict.md](./predict.md#files) has the forms of these files.
- The notebook [predict_demo.ipynb](../notebooks/predict_demo.ipynb) highlights the entities of a sentence that is typed.

## 5. Look at the errors of the model

```bash
python -m drbenchmark.tools.cli show-prediction-errors --task quaero-ner_medline --model Dr-BERT/DrBERT-7GB --max-confusions 5 --max-examples 2
```

```plain
Run: /path/to/DrBenchmark/runs/quaero-ner_medline/DrBenchmark-quaero-ner_medline-66765a58aa49255c.json
Task quaero-ner_medline, model Dr-BERT/DrBERT-7GB, seed 0 (other seeds: 1)
833 examples of the test set, 630 with an error

Confusions: 1726 wrong labels among the ones of 10871 words
    expected -> predicted: number of times
    I-DISO -> O: 132
    B-PROC -> O: 92
    I-PROC -> O: 84
    O -> B-PROC: 78
    O -> B-DISO: 66
    ... and 161 other confusions, 1274 times in all

Examples with an error: 2 of 630

[0] 2 wrong labels
    Etude du contenu du trou [O -> B-ANAT] transversaire [O -> I-ANAT] chez l' Africain à Dakar

[2] 5 wrong labels
    Note concernant les récents cas de tuberculose bovine [I-DISO -> B-LIVB] ( Mycobacterium [B-DISO -> B-LIVB] bovis [I-DISO -> I-LIVB] ) observés [B-PROC -> O] à l' abattoir [B-OBJC -> B-PROC] de Dakar
```

The results of a run have its predictions on the test set. The tool takes the run with the lowest seed (`--seed` takes another one), reads the test set again, and shows the labels that the run confused, then the sentences where it was wrong: a wrong word is followed by the label that was expected and by the one that was predicted. `B-` is the label of the first word of an entity, `I-` the one of its next words, and `O` the one of a word that is in no entity.

## 6. Free the disk space

The two runs kept 890 MB of models, and one of them is taken to predict. The command of the models lists the other ones:

```bash
python -m drbenchmark.model.cli remove --fine-tuned
```

```plain
/path/to/DrBenchmark/models/fine_tuned/quaero-ner_medline/DrBenchmark-quaero-ner_medline-349383b8efbd1cfb  445.3 MB  (quaero-ner_medline, Dr-BERT/DrBERT-7GB, seed 1)
1 model to remove, 445.3 MB: 1 model stays. Nothing was removed: give --yes to remove them.
```

`--yes` removes them. The results of the runs stay: their scores are collected as before. With `--keep_model false`, the command that trains does not keep the model of a run at all.

## What next

**The runs of the tutorial are not runs of the benchmark**: they were trained for 5 epochs. The scores of runs that were not trained in the same way are not averaged: `collect-and-average-scores` stops, and lists what differs. Before the benchmark is run for this task and this model, remove the two runs of the tutorial: the models that the runs of the task kept for the model, then their results.

```bash
python -m drbenchmark.model.cli remove --fine-tuned --task quaero-ner_medline --model Dr-BERT/DrBERT-7GB --all --yes
rm runs/quaero-ner_medline/DrBenchmark-quaero-ner_medline-66765a58aa49255c.json runs/quaero-ner_medline/DrBenchmark-quaero-ner_medline-349383b8efbd1cfb.json
```

- **The whole benchmark**: `python -m drbenchmark.train.cli --tasks all --nb-run 4` does 4 runs of every task for each model of `models.yaml`, which is where [other models](../README.md#evaluate-other-models) are added. With `--devices 4`, four runs are done at the same time, each on a GPU of its own, and on a cluster `--slurm <profile>` writes a job array with one job per run: see [What the runs are computed on](../README.md#what-the-runs-are-computed-on) and [Running with SLURM](../README.md#running-with-slurm).
- **Without network access**: `python -m drbenchmark.corpus.cli download` and `python -m drbenchmark.model.cli download` save the corpora and the models where the runs read them, on a machine that has the network. The command that trains is then typed without `--offline false`: the offline mode is the default one, and a run has the same name in both modes.
- **Your own data**: the command that predicts labels the sentences of a file, and scores a model on an annotated corpus: see [predict.md](./predict.md).
- **A task of your own**: [adding_a_task.md](./adding_a_task.md) adds a task to the benchmark, from a template recipe.
