# Metrics

The scores of the tasks are computed by [drbenchmark/metrics/](../drbenchmark/metrics/), with one module for each kind of scores and one function for each score.

| Module            | Scores                                                                                                     |
|:------------------|:-----------------------------------------------------------------------------------------------------------|
| `seqeval`         | The labels of words: precision, recall and F1 of the entities (`seqeval`), accuracy of the labels          |
| `classification`  | One class: accuracy, and precision, recall and F1 of each class with their averages (`scikit-learn`)       |
| `multi_label`     | Several labels: the same scores for each label, the accuracy and the area under the ROC curve of all of them |
| `similarity`      | A similarity score: RMSE, EDRM and the correlation of Spearman                                             |
| `multiple_choice` | The answers of a question: the Hamming score and the exact match                                           |
| `stored`          | The scores of a run, computed again by its task from the predictions that it wrote in its results          |

## What each kind of task does with its scores

[drbenchmark/metrics/registry.py](../drbenchmark/metrics/registry.py) is the one place that says, for each kind of task, the scores that are kept of a run, the ones that the table of the benchmark shows, the score of the validation set that chooses the checkpoint which a run keeps, and the scores of the validation set that a training shows at each epoch. The kind of a task is read in its name: `ner` in `cas-ner_neg`.

| Kind of task                          | Its name has    | Scores that are kept                 | In the table                         | Checkpoint                    |
|:--------------------------------------|:----------------|:-------------------------------------|:-------------------------------------|:------------------------------|
| A label for each word                 | `pos`, `ner`    | `overall_f1`, `overall_accuracy`     | `overall_f1`                         | `overall_f1`                  |
| One class, or several labels          | `cls`           | `macro_f1`, `weighted_f1`            | `weighted_f1`                        | `weighted_f1`, named `f1_weighted` for several labels |
| Multiple-choice question answering    | `mcqa`          | `hamming_score`, `exact_match`       | `hamming_score`, `exact_match`       | `hamming_score`               |
| A similarity score                    | `regr`          | `edrm`, `spearman_correlation_coef`  | `edrm`, `spearman_correlation_coef`  | `edrm`                        |

The script of a task that labels words may name another score for its checkpoint, among the ones that a training computes on its validation set, `overall_precision`, `overall_recall`, `overall_f1`, `overall_accuracy` and `macro_f1`: `metric_for_best_model="overall_accuracy"`, as the tasks of E3C, MantraGSC, QUAERO, DEFT-2019 and DEFT-2021 do. The first four are the scores of the test set, computed on the validation set by the same function: they were named `precision`, `recall`, `f1` and `accuracy` there, and a script that names one of them in this way still chooses its checkpoint with it. The checkpoint that a run keeps is the one of the highest value of its score, and of the lowest one for an error, as the RMSE: the registry says which scores are errors (`LOWER_IS_BETTER`), and the Trainer is told. The runs of the similarity tasks chose their checkpoint on the RMSE, and kept the epoch of the highest one, before they chose it on the EDRM, and the runs of the classifications chose it on the accuracy before the weighted F1: see [train.md](./train.md). The questions, `mcqa`, are answered as classes are, a class for each set of answers: they chose their checkpoint on the accuracy of these classes, which is their exact match ratio, before their Hamming score.

**The EDRM of a score that is outside of the scale.** A similarity score is between 0 and 5, and a model that predicts a number is not held between them: it may give 5.1 to a pair whose score is 5. For the EDRM, a predicted score below 0 or above 5 is brought back to 0 or to 5 before its distance to the expected score is measured. It was counted as an answer that is missing, the farthest that an answer can be, as the script of DEFT 2020 does for what a participant sends: the numbers of the paper for the two similarity tasks were computed in this way. A pair that has no prediction, as the answer of a decoder that could not be read, still has nothing. The correlation of Spearman is the one of the scores as they are predicted, and the results of a run have them as they are: its EDRM can be computed again from them.

A training shows a line for each epoch, with the scores of the validation set: every score that it computes, but for the questions, whose line has the Hamming score and the exact match ratio. They are computed on the validation set as they are on the test set, with the scores of the classes that a classification computes: the model that is kept is still chosen by the accuracy of the classes, which is the exact match ratio.

## Scoring predictions that are in a file

```bash
python -m drbenchmark.metrics.cli --task cas-pos --predictions predicted.conll --references annotated.conll
python -m drbenchmark.metrics.cli --task cas-cls --predictions predicted.csv --references annotated.csv
```

No model is needed: the predictions may be the ones of another system. The scores are the ones that a run of the task computes on its test set, for the whole file then for each class.

- For a task that labels words, CoNLL files: one word per line with its label at the end of the line, and an empty line after each sentence.
- For the other tasks, CSV or TSV files whose first line names the columns. The references are in the column of the answers of the dataset of the task, and the predictions in the column `prediction`, or in the one of `--column`.
- These are the files that `python -m drbenchmark.predict.cli` reads with `--evaluate` and writes with `--output`. One file can be given twice when it has both.
