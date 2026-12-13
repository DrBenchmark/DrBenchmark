# Metrics

The scores of the tasks are computed by [drbenchmark/metrics/](../drbenchmark/metrics/), with one module for each kind of scores and one function for each score.

| Module            | Scores                                                                                                     |
|:------------------|:-----------------------------------------------------------------------------------------------------------|
| `seqeval`         | The labels of words: precision, recall and F1 of the entities (`seqeval`), accuracy of the labels          |
| `classification`  | One class: accuracy, and precision, recall and F1 of each class with their averages (`scikit-learn`)       |
| `multi_label`     | Several labels: the same scores for each label, the accuracy and the area under the ROC curve of all of them |
| `similarity`      | A similarity score: RMSE, EDRM and the correlation of Spearman                                             |
| `multiple_choice` | The answers of a question: the Hamming score and the exact match, and the accuracy of one right answer     |
| `stored`          | The scores of a run, computed again by its task from the predictions that it wrote in its results          |

## What each kind of task does with its scores

[drbenchmark/metrics/registry.py](../drbenchmark/metrics/registry.py) is the one place that says, for each kind of task, the scores that are kept of a run, the ones that the table of the benchmark shows, which are the main scores of a task, the score of the validation set that chooses the checkpoint which a run keeps, and the scores of the validation set that a training shows at each epoch. The kind of a task is read in its name: `ner` in `cas-ner_neg`. A task may be given another main score, and a run another score for its checkpoint: see [below](#choosing-the-main-score-of-a-task-and-the-score-of-its-checkpoint).

| Kind of task                          | Its name has    | Scores that are kept                 | In the table                         | Checkpoint                    |
|:--------------------------------------|:----------------|:-------------------------------------|:-------------------------------------|:------------------------------|
| A label for each word                 | `pos`, `ner`    | `overall_f1`, `overall_accuracy`     | `overall_f1`                         | `overall_f1`                  |
| One class, or several labels          | `cls`           | `macro_f1`, `weighted_f1`            | `weighted_f1`                        | `weighted_f1`, named `f1_weighted` for several labels |
| MCQA, several answers                 | `mcqa`          | `hamming_score`, `exact_match`       | `hamming_score`, `exact_match`       | `hamming_score`               |
| MCQA, one answer                      | `mcqa`          | `accuracy`                           | `accuracy`                           | `accuracy`                    |
| A similarity score                    | `regr`          | `edrm`, `spearman_correlation_coef`  | `edrm`, `spearman_correlation_coef`  | `edrm`                        |

The script of a task that labels words may name another score for its checkpoint, among the ones that a training computes on its validation set, `overall_precision`, `overall_recall`, `overall_f1`, `overall_accuracy` and `macro_f1`: `metric_for_best_model="overall_accuracy"`, as the tasks of E3C, MantraGSC, QUAERO, DEFT-2019 and DEFT-2021 do. The first four are the scores of the test set, computed on the validation set by the same function: they were named `precision`, `recall`, `f1` and `accuracy` there, and a script that names one of them in this way still chooses its checkpoint with it. The checkpoint that a run keeps is the one of the highest value of its score, and of the lowest one for an error, as the RMSE: the registry says which scores are errors (`LOWER_IS_BETTER`), and the Trainer is told. The runs of the similarity tasks chose their checkpoint on the RMSE, and kept the epoch of the highest one, before they chose it on the EDRM, and the runs of the classifications chose it on the accuracy before the weighted F1: see [train.md](./train.md). The questions, `mcqa`, are answered as classes are, a class for each set of answers. The ones that have several right answers chose their checkpoint on the accuracy of these classes, which is their exact match ratio, before their Hamming score. The ones that have one right answer are scored by this accuracy, the proportion of the questions whose answer is the right one, on the test set and for their checkpoint. It is their exact match ratio, and one number with the Hamming score of an encoder, which gives one answer to a question. A decoder writes the letters of its answers, and may name several of them to such a question: it is a wrong answer for the accuracy, and counts for a part in the Hamming score. The name of a task does not say how many right answers its questions have: the registry lists the tasks of the benchmark whose questions have one (`ONE_ANSWER`: `mediqal-mcqa_mcqu`, `medexpqa-mcqa` and `frbmedqa-mcqa`), and the questions of the corpora of the other languages, which all have one. The results of a run of such a task have its accuracy under this name, and under `exact_match`, where the runs of before have it: they are read as they are.

**The EDRM of a score that is outside of the scale.** A similarity score is between 0 and 5, and a model that predicts a number is not held between them: it may give 5.1 to a pair whose score is 5. For the EDRM, a predicted score below 0 or above 5 is brought back to 0 or to 5 before its distance to the expected score is measured. It was counted as an answer that is missing, the farthest that an answer can be, as the script of DEFT 2020 does for what a participant sends: the numbers of the paper for the two similarity tasks were computed in this way. A pair that has no prediction, as the answer of a decoder that could not be read, still has nothing. The correlation of Spearman is the one of the scores as they are predicted, and the results of a run have them as they are: its EDRM can be computed again from them.

A training shows a line for each epoch, with the scores of the validation set: every score that it computes, but for the questions, whose line has the Hamming score and the exact match ratio, or the accuracy alone when they have one right answer. They are computed on the validation set as they are on the test set, with the scores of the classes that a classification computes.

## Choosing the main score of a task, and the score of its checkpoint

Two values say otherwise than the table above. Without them, nothing changes: the scores are the ones of the benchmark.

| Value              | What it chooses                                                                                      | A run that is given it                                    |
|:-------------------|:-----------------------------------------------------------------------------------------------------|:----------------------------------------------------------|
| `main_metric`      | The main score of a task, among the scores of its test set: the one of the tables                    | computes the same scores, and keeps its name              |
| `selection_metric` | The score of the validation set that chooses the model of a run: the one of the epoch whose score is the best | is another run, under another name, unless the score is the one of its task |

They are given as every value of a run ([train.md](./train.md)): in the YAML file of a task, for this task; in `config.yaml`, for every task that has this score, and the other tasks leave it; or on a command line, `--main_metric` and `--selection_metric`, for the runs of a command.

```bash
# The model of the epoch of the highest accuracy, and the macro F1 first among the scores of the test set
python -m drbenchmark.train.cli --tasks cas-cls --models DrBERT-FS --selection_metric accuracy --main_metric macro_f1
```

```yaml
# In recipes/fr/cas/yaml/cls.yaml, for this task, or in config.yaml, for every task that has these scores
main_metric: macro_f1
selection_metric: accuracy
```

| Kind of task                 | `main_metric`: one of                                               | `selection_metric`: one of                                                             |
|:-----------------------------|:--------------------------------------------------------------------|:---------------------------------------------------------------------------------------|
| `pos`, `ner`                 | `overall_f1`, `overall_accuracy`, `overall_precision`, `overall_recall` | `overall_precision`, `overall_recall`, `overall_f1`, `overall_accuracy`, `macro_f1`, `loss` |
| `cls`, one class             | `macro_f1`, `weighted_f1`, `accuracy`                               | `accuracy`, `weighted_f1`, `precision`, `recall`, `loss`                               |
| `cls`, several labels (`morfitt-cls`, `deft2021-cls`) | `macro_f1`, `weighted_f1`, `accuracy`      | `f1_macro`, `f1_micro`, `f1_weighted`, `accuracy`, `roc`, `loss`                       |
| `mcqa`, several answers      | `hamming_score`, `exact_match`                                      | `hamming_score`, `exact_match`, `accuracy`, `weighted_f1`, `precision`, `recall`, `loss` |
| `mcqa`, one answer           | `accuracy`, `hamming_score`, `exact_match`                          | `accuracy`, `hamming_score`, `exact_match`, `weighted_f1`, `precision`, `recall`, `loss` |
| `regr`                       | `edrm`, `spearman_correlation_coef`                                 | `edrm`, `rmse`, `loss`                                                                 |

- **`selection_metric`** is one of the scores that the training of the task computes on its validation set, the ones of a line of an epoch, or `loss`, the loss of this set. The model that a run keeps is the one of the epoch whose score is the highest, and the lowest for `loss` and for `rmse`. A run that is given another score than the one of its task says the epoch that it keeps, `kept_epoch: highest accuracy`, and is named with it: it is another run than the one of the task, which the command that trains computes, and `collect-and-average-scores` does not average the two together. A run that is given the score of its task is the run of the task, under its name. The precision and the recall of a classification are the weighted ones, and the scores of the classes that a question is answered with come after the ones of the questions.
- **Who chooses on what.** A run that fine-tunes an encoder chooses on any of these scores. A decoder that is trained computes the loss of its validation set alone, and keeps the epoch of its lowest loss: another score is refused on its command line, and the one of a file is for the encoders. A run that trains nothing chooses no model, and a corpus without a validation set has nothing to choose on ([train.md](./train.md)). **A task of one's own**, also once it is in the table of the tasks, is known by its name and by its script. Its script may name a score for its checkpoint that is not the one of its kind (`metric_for_best_model`), which is only known once it is loaded: a run of such a task that is given a score says the epoch that this score keeps, and stops when it would then have the name of the run of the task for another score. A classification of one's own may be given the scores of one class and the ones of several labels, since its name does not say which it is: a score that its training does not compute stops the run once its first epoch is evaluated, with the scores that it computes. A task whose name says no kind takes the score that its own command line or its YAML file gives, and leaves the one of `config.yaml`.
- **`main_metric`** is one of the scores of the test set that are kept of a run, or one of a few more: the accuracy of a classification, the precision and the recall of the entities, the Hamming score and the exact match ratio of the questions that have one right answer. A run shows it first among the scores of its test set, and the command that trains in its table of the runs. It changes nothing to what a run computes: the name of a run does not have it, and no run is computed again.
- **The tables read it in the files**, the YAML file of a task and `config.yaml`, and not on the command line of a run: [collect-and-average-scores](./tools.md#collect-and-average-scores) collects the main score of a task with the scores that are kept, the two tables show it for the task in the place of the scores of its kind, and the confidence intervals and the figures are the ones of this score. A task whose kind has two scores in the table, as the questions, then has one. Collect the scores again after a file is changed.
- A score that a task does not have is refused when it is given for this task, on a command line or in its YAML file, with the list of its scores. In `config.yaml`, it is the score of the tasks that have it: `main_metric: macro_f1` is the main score of the classifications, and `selection_metric: accuracy` the score of the checkpoint of the classifications and of the questions, whose trainings both compute an accuracy.

## Scoring predictions that are in a file

```bash
python -m drbenchmark.metrics.cli --task cas-pos --predictions predicted.conll --references annotated.conll
python -m drbenchmark.metrics.cli --task cas-cls --predictions predicted.csv --references annotated.csv
```

No model is needed: the predictions may be the ones of another system. The scores are the ones that a run of the task computes on its test set, for the whole file then for each class.

- For a task that labels words, CoNLL files: one word per line with its label at the end of the line, and an empty line after each sentence.
- For the other tasks, CSV or TSV files whose first line names the columns. The references are in the column of the answers of the dataset of the task, and the predictions in the column `prediction`, or in the one of `--column`.
- These are the files that `python -m drbenchmark.predict.cli` reads with `--evaluate` and writes with `--output`. One file can be given twice when it has both.
