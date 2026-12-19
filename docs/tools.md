# Tools

Commands that work on what the benchmark produces and uses: the results of the runs, the models and the datasets. They are not needed to run the benchmark itself (see the [main README](../README.md)). The models that the runs kept are listed, removed and published by the command of the models: `python -m drbenchmark.model.cli list --fine-tuned`, `remove --fine-tuned` and `publish`. The jobs of a SLURM cluster for the runs that are missing are written by the command that trains: `python -m drbenchmark.train.cli ... --slurm <profile>`.

```bash
python -m drbenchmark.tools.cli                                    # lists the tools
python -m drbenchmark.tools.cli collect-and-average-scores
python -m drbenchmark.tools.cli collect-and-average-scores --help
```

- They read and write in the repository, whose files they find from the location of the package (`runs/`, `models/`, `corpora/`, `reports/`, `models.yaml`): from the root of the repository, or from any directory once the package is installed (`pip install -e .`).
- A tool has the name of what it does. The tools are in three families: `scores/`, `runs/` and `analysis/`.
- Every tool describes itself and its options with `--help`.
- Their dependencies are in `requirements.txt` (`openpyxl` and `seaborn` are only used here).

| Tool                                                                     | What it does                                                              | Writes                                                                                        |
|:-------------------------------------------------------------------------|:--------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------|
| [report](../drbenchmark/tools/scores/report.py)                                                       | Collects the scores, counts the runs and builds the table, in one command | what these three tools write                                                                        |
| [collect-and-average-scores](../drbenchmark/tools/scores/collect_and_average_scores.py)               | Collects and averages the scores of the runs                              | `reports/results.json`, `reports/overall_averaged_metrics.json`, `reports/overall_std_metrics.json` |
| [check-number-of-runs](../drbenchmark/tools/scores/check_number_of_runs.py)                           | Lists the tasks that do not have the expected number of runs              | printed                                                                                       |
| [build-excel-table-of-scores](../drbenchmark/tools/scores/build_excel_table_of_scores.py)               | Builds the table of the benchmark                                         | `reports/overall_results_<n>runs.xlsx`, or CSV printed                                          |
| [build-latex-table-of-scores](../drbenchmark/tools/scores/build_latex_table_of_scores.py)               | Builds the LaTeX table of the scores                                      | printed                                                                                       |
| [plot-train-ratio-scores](../drbenchmark/tools/scores/plot_train_ratio_scores.py)                     | Draws the scores for each proportion of the training set                  | `reports/train_ratio/<corpus>@<task>.pdf`                                                       |
| [estimate-confidence-intervals](../drbenchmark/tools/scores/estimate_confidence_intervals.py) | Gives the confidence intervals of the scores, and tests the difference between two models |
| [show-prediction-errors](../drbenchmark/tools/runs/show_prediction_errors.py)                     | Shows the test examples that a run got wrong, and the classes it confused | printed                                                                                       |
| [migrate-layout](../drbenchmark/tools/runs/migrate_layout.py)                                     | Moves the runs, the corpora and the models of the earlier layout          | `runs/`, `models/`, `corpora/`                                                                |
| [probe-biases-with-mask-filling](../drbenchmark/tools/analysis/probe_biases_with_mask_filling.py)         | Lists the words the models predict about groups of patients               | `reports/bias.json`, `reports/bias.tex`                                                           |
| [measure-vocabulary-overlap](../drbenchmark/tools/analysis/measure_vocabulary_overlap.py)             | Measures how much the vocabularies of the models overlap                  | `reports/matrix.txt`, `reports/matrix_Blues.png`                                                  |
| [count-subwords-per-word](../drbenchmark/tools/analysis/count_subwords_per_word.py)                     | Counts the sub-word tokens per word of each dataset, for each model       | `reports/tokens.json`, LaTeX rows printed                                                       |
| [tokenize-biomedical-terms](../drbenchmark/tools/analysis/tokenize_biomedical_terms.py)               | Shows how the models split some biomedical terms                          | printed                                                                                       |
| [count-classes-of-datasets](../drbenchmark/tools/analysis/count_classes_of_datasets.py)                 | Counts and draws the classes of each dataset                              | `reports/classes_distribution.json`, `reports/distributions/<task>.png`                           |

## From the runs to the tables

Each run of a task writes its results in `runs/<task>/DrBenchmark-<task>-<hash>.json`. The tools below turn these files into the scores of the benchmark. `collect-and-average-scores` has to be run first for the tools that read the scores it collects: `check-number-of-runs`, the two tables and the figure. The other ones read the runs themselves. The runs of an encoder are gathered under the name of their model, and the ones of a decoder under its name and what they did with it, `model [zero_shot]`, `model [few_shot 5]`, `model [lora]`: each of them is a column of the tables, see [decoders.md](./decoders.md). The runs whose weights another optimizer than AdamW updated (`--optimizer muon`, see [train.md](./train.md)) are gathered apart from the other runs of their model, under a name that has their optimizer: `model [muon]` for an encoder, `model [lora, muon]` for a decoder. The evaluations of a model on the test set of another task than the one that it was trained for (`--test`, see [train.md](./train.md)) are with the runs of the task that is tested, and are gathered apart from them, under the name of the model and the task of its training: `model [trained on cas-pos]` is another column, whose scores are the ones of the tasks that the models of `cas-pos` were tested on. The ones of a decoder name what its run did with it first: `model [few_shot 5, trained on cas-cls]`, `model [lora, trained on cas-cls]`. The tools that are given models take the name of a model alone for its runs of a task, and these columns when they are named whole: `--models DrBERT-FS "DrBERT-FS [trained on cas-pos]"`, `--models DrBERT-FS "DrBERT-FS [muon]"`.

```bash
python -m drbenchmark.tools.cli collect-and-average-scores    # reports/results.json
python -m drbenchmark.tools.cli check-number-of-runs          # which tasks do not have their 4 runs?
python -m drbenchmark.tools.cli build-excel-table-of-scores    # reports/overall_results_4runs.xlsx
```

`report` does the three in turn, with the options of the three tools (`--nb-run`, `--ignore`, `--csv`, `--std`), and stops when the scores cannot be collected:

```bash
python -m drbenchmark.tools.cli report                           # reports/results.json, the scores without their 4 runs, reports/overall_results_4runs.xlsx
python -m drbenchmark.tools.cli report --nb-run 2 --csv > table.csv    # the table alone on the standard output
```

### collect-and-average-scores

Reads every run of every task and writes:

- `reports/results.json`: the scores of each run, by model, then by `<corpus>|<task>|<proportion of the training set>`, then by metric;
- `reports/overall_averaged_metrics.json`: their averages, for the runs on the whole training set;
- `reports/overall_std_metrics.json`: their standard deviations (the ones of a sample, n - 1), which are `null` for one run.

The scores that are kept depend on the kind of task:

| Kind of task                             | Scores                              |
|:-----------------------------------------|:------------------------------------|
| POS tagging, named-entity recognition    | `overall_f1`, `overall_accuracy`    |
| Classification (multi-class, multi-label) | `macro_f1`, `weighted_f1`          |
| MCQA, several answers                    | `hamming_score`, `exact_match`      |
| MCQA, one answer                         | `accuracy`                          |
| Semantic textual similarity (regression) | `edrm`, `spearman_correlation_coef` |

A task may be given another main score than the ones of its kind, `main_metric`, in its YAML file or in `config.yaml`: [metrics.md](./metrics.md#choosing-the-main-score-of-a-task-and-the-score-of-its-checkpoint). The tool then collects it with the scores above, says which tasks have one, and the two tables show it for the task. It stops on a score that the YAML file of a task gives and that the task does not have, and on a run whose results do not have the main score of its task.

A run that was given a number of examples (`--max_train_samples`, `--max_val_samples`, `--max_test_samples`) is a try: its scores are not the ones of its task. It is left out, and the tool says how many runs it left out.

A run that fine-tuned an encoder for a similarity task (`clister-regr`, `deft2020-regr`) before such a run said which epoch it keeps kept the model of the epoch whose RMSE is the highest: its scores are the ones of this model, as the numbers of the paper for these tasks, and its EDRM counts a predicted score that is outside of 0 to 5 as an answer that is missing. The tool says how many of these runs it reads, and averages them as it did. A run of today says which epoch it keeps, `kept_epoch`, the one of its highest EDRM: the runs that did not keep the same epoch are not averaged together, as any runs that were not trained in the same way. Move the results of before out of `runs/<task>/` once the command that trains has computed these runs again: see [train.md](./train.md). The runs of a classification say which epoch they keep too, the one of their highest weighted F1, and the ones of questions that have several right answers the one of their highest Hamming score: the runs that chose it on their accuracy, before, are not averaged with them either, and nothing more is said of them.

A run that fine-tuned FlauBERT for a task that labels words (`pos`, `ner`) before such a run scored one label per word scored the label of each sub-token of a word: its scores are not the ones of the words, as the numbers of the paper for FlauBERT on these tasks. The tool says how many of these runs it reads, and averages them as it did. A run of today says which label it scores for a word, `label_of_a_word`: the runs of before and the ones of today are not averaged together either, and the results of before are to move away in the same way.

A run that trained its model before the seed of a run drew the order of its examples and what its training drops had the order and the dropout of one seed, the one of the library that trains, whatever its own: the runs of a task only differed by the weights that are added to their model, and the standard deviation of their scores is the one of these weights alone, as the ones of the paper. The tool says how many of these runs it reads, and averages them as it did. A run of today says what its seed draws, `seed_draws`: the runs of before and the ones of today are not averaged together, and the results of before are to move away in the same way, once the command that trains has computed these runs again. Every run that trains its model is one of them: see [train.md](./train.md).

Two things are checked on the way, and a third one is reported.

**The runs that are averaged were trained in the same way.** The runs of a task for a model have to share their hyper-parameters. When they do not, nothing is written: the tool lists the hyper-parameters that differ, their values and the runs that have them. Either move the runs that should not be averaged out of the `runs/` directories, or accept a difference with `--ignore`:

```bash
python -m drbenchmark.tools.cli collect-and-average-scores --ignore max_position_embeddings
```

The seed, the paths and the names of the model and of the task are not compared. What a run was computed from is, when its results say it: the fingerprint of the examples of its corpus (`corpus_fingerprint`) and the commit of the model that it fine-tuned (`model_revision`). So is what it was computed on, `devices`: a run of the first scripts does not say it, and is averaged with the ones that do. Two computed values are compared too: `effective_batch_size` (`batch_size` x `gradient_accumulation_steps`, so that 12 examples per batch and 12 accumulated batches of one example are the same training), and `updates_per_epoch`, the number of updates of the weights per epoch that the run really did, read in the state of its trainer when it has it.

**A model has one name.** A run names the model that it fine-tuned, `model`: its name on the HuggingFace Hub, with or without the network, or the path of its directory. The first scripts did not: in offline mode their runs only have the copy of the model, whose name was in lower case, `../../../models/dr-bert_drbert-7gb`. Its name is then looked for in `models.yaml`, then in the other runs; when it is not found, it is rebuilt from the directory, in lower case.

**The versions that computed the runs, and what they were trained on.** A run writes the versions of Python and of the libraries it was computed with, the commit of the repository, and whether the scripts were changed since that commit. It also writes what it was trained on: the CPU, the GPU of a Mac or the GPUs of a machine, and the processes that shared the training. The versions and the hardware that are not the same for every run are listed, with the number of runs of each one: the runs are averaged all the same. The first runs did not write them: they are `unknown`.

### check-number-of-runs

Prints the scores of `reports/results.json` that do not come from the expected number of runs: one line per model, task and metric, with the number of runs it has. Nothing is printed when every task has its runs. The number of runs is 4, or `--nb-run`.

### build-excel-table-of-scores

Builds the table of the benchmark: one column per model and one row per score of each task but DEFT-2019, with the average of 4 runs (`--nb-run`). The score is the F1 of the task (`overall_f1` or `weighted_f1`); the similarity tasks and the questions that have several right answers have two rows, for their two scores, and the questions that have one right answer have one row, for their accuracy. The tasks of questions are named by the number of their right answers, `MCQA, one answer` or `MCQA, several answers`. A task that a file gives another main score (`main_metric`) has one row, for this score, which `collect-and-average-scores` collected. Scores that were collected before a task had the score of its row, as the accuracy of the questions that have one right answer, leave the row empty: the tool names these tasks in a warning, and `collect-and-average-scores` is to run again. A model that has fewer runs on a task has no score for it; when it has more, 4 of them are drawn, always the same ones. The table is written in `reports/overall_results_<n>runs.xlsx`, or printed in CSV with `--csv`. `--results` gives another file than `reports/results.json`. The standard deviations of the same runs are in the second sheet of the Excel file, `std`, and with `--csv --std` in a column after the average of each model. The table has the tasks of the benchmark, which are in French: the scores of a task in another language, `e3c-ner_clinical@en`, are in what `collect-and-average-scores` writes and in the LaTeX table.

### build-latex-table-of-scores

Prints the LaTeX table of the averaged scores, which `collect-and-average-scores` writes for the runs on the whole training set (`reports/overall_averaged_metrics.json`, or `--results`). The table is all that is printed: what the tool says about it is written on the standard error.

```bash
python -m drbenchmark.tools.cli build-latex-table-of-scores --models DrBERT-FS CamemBERT --std > table.tex
```

- **One column per model that has scores.** The models of `--models`, in that order: short names of `models.yaml` or names of the models, whatever their case. Without it, the models of `models.yaml`: the ones that have no score have no column, and are named on the standard error. The runs of a decoder are gathered by what they did with it, and each of these has its column, `Writer [zero_shot]`: `--models "Writer [zero_shot]"` gives this one alone. The runs that another optimizer than AdamW trained are columns that are asked for by their whole names, as the evaluations of a model on another task are: `--models DrBERT-FS "DrBERT-FS [muon]"` puts the two side by side, and the name of a model alone gives the columns of its runs with AdamW. A model of `--models` that has no score stops the tool, which lists the ones that have some.
- **One row per task that one of these models has a score for**, with a dash for a model that has none. The tasks of a dataset follow each other, after its name, in the order of the table of the benchmark ([build-excel-table-of-scores](#build-excel-table-of-scores)) and under its names: `NER Neg`, `Multi-Label CLS`, `STS`. The tasks that this table does not have, as DEFT-2019, come after them. A task in another language than the one of its corpus, `e3c-ner_clinical@en`, has its row after the one of the task of the table of the tasks, with its language: `NER Clinical (en)`. The tasks of the corpora of other languages ([languages.md](./languages.md)) come after the ones of the benchmark, in the order of the table of the tasks.
- **The scores of a row** are the main scores of its task, the ones of the table of the benchmark for its kind of task: the F1 of the tasks that label words, the weighted F1 of the classifications, `Hamming score / exact match ratio` for the questions that have several right answers and the accuracy for the ones that have one, out of 100, and `EDRM / Spearman correlation` for the similarities, between 0 and 1 as in the paper. They have two decimals, and the caption of the table says what they are. A task that a file gives another main score (`main_metric`) has this one, which `collect-and-average-scores` collected: the caption says it when every task of its kind has it, and the row names it after its task, `CLS (macro F1)`, when the other tasks of its kind have another one. A task of questions is named by the number of its right answers, `MCQA, one answer` or `MCQA, several answers`, and the caption says the scores of both: questions of one's own, which the table names `MCQA`, are counted with the ones that have several. Scores that were collected before the accuracy was the score of the questions that have one right answer do not have it: their rows have a dash, and the tool names these tasks on the standard error, as it names the tasks that a file gives a main score which was not collected.
- **The best score of a row is in bold and the second one is underlined**, when several models have a score. The scores are compared as they are written: the models that have the same one are marked in the same way. With one model nothing is marked, and the caption does not announce it.
- **`--std`** writes the standard deviation of the runs after each score (`85.12 ± 0.34`), read in `reports/overall_std_metrics.json` or in the file given after `--std`. A task that has one run has none.

The names of the models, of the datasets and of the tasks are written for what they are: an underscore, an ampersand or a percent sign is not read as a command of LaTeX. The table needs the package `multirow` (`\usepackage{multirow}`).

### plot-train-ratio-scores

Draws, for each task, the score of the models when they are trained on 25%, 50%, 75% and 100% of the training set: `reports/train_ratio/<corpus>@<task>.pdf`. The runs on a part of the training set are the ones started with `--train_ratio 0.25`, `0.5` or `0.75`; a run with another proportion makes the tool fail. The score that is drawn is the main score of the task: the F1 of the entities, the weighted F1, the Hamming score, the accuracy of the questions that have one right answer or the EDRM, or the one that a file gives to the task (`main_metric`). The tool stops, and names the task, on scores that were collected before the task had this score: `collect-and-average-scores` is to run again. Only the models of `models.yaml` are drawn, under their short names. With more models than a figure has colours, two lines of one colour have two styles, and with more than ten models the legend is written next to the figure. `--results` gives another file than `reports/results.json`.

### estimate-confidence-intervals

```bash
python -m drbenchmark.tools.cli estimate-confidence-intervals --task cas-pos
python -m drbenchmark.tools.cli estimate-confidence-intervals --task cas-pos --models DrBERT-FS CamemBERT
```

Says how sure the scores of a task are, without training anything: the results of a run have what it predicted for each example of its test set, and its scores are computed again from them.

The test set is one sample of the texts that a model may read, and the runs of a model are a few of the runs that it may have. The tool draws the examples of the test set again, with replacement, 1000 times (`--samples`), and the runs of a model that has several: the score of a model for a draw is the average of the scores of its runs on the examples that are drawn, as its score in the tables is the average of its runs. The interval of a score is the one that has 95% of the scores of the draws (`--confidence`), with as many of the other ones below it as above it. The same seed gives the same draws (`--seed`).

```plain
Task cas-pos: 758 examples of the test set, drawn again 1000 times, with the runs of each model that has several (seed 0)

overall_f1, with the interval that has 95% of the draws
    model      runs  score   interval
    DrBERT-FS  2     0.9667  [0.9632, 0.9702]
    CamemBERT  2     0.8849  [0.8754, 0.8937]
  DrBERT-FS against each other model, on the same draws of the examples
    model      difference  interval            p
    CamemBERT  +0.0818     [+0.0737, +0.0909]  0.001
```

These lines are the ones of two runs of each model that were trained for three epochs, to show them: not the scores of the benchmark.

- **The models** are every model that has runs of the task, or the ones of `--models`: by their short names of `models.yaml` or by their names, and with what its runs did for a decoder, as in the tables (`"mistralai/Mistral-7B-Instruct-v0.3 [zero_shot]"`). The name of a decoder alone is enough when its runs of the task did one thing with it: its evaluations after the runs of another task (`--test`) are asked for whole, `"Writer [few_shot 5, trained on cas-cls]"`. The runs that another optimizer than AdamW trained are named in the same way, and `--models DrBERT-FS "DrBERT-FS [muon]"` compares the runs of a model with AdamW with its runs with Muon, example by example. The runs are the ones on the whole sets of the corpus: neither a part of the training set, nor a number of examples.
- **The comparison** is the one of the first model of `--models` with each of the other ones, on the same draws of the examples: the two models are scored on the same sentences each time, which says more than two intervals side by side. The tool gives the difference between the two scores, its interval, and `p`: how often a draw is as far from this difference as the difference is from zero, between 0 and 1. A small `p` says that the difference is not the one of this sample of examples and of these runs. With 1000 draws, `p` is at least 0.001.
- **The scores** are the main scores of the task, the ones of the table of the benchmark or the one that a file gives to it (`main_metric`), or the ones of `--score`, among the scores that a task may have as its main one ([metrics.md](./metrics.md#choosing-the-main-score-of-a-task-and-the-score-of-its-checkpoint)). They are computed by the code of today from the predictions of the runs ([metrics.md](./metrics.md)): for a run that was computed before a score changed, as the EDRM, they are the scores of today, and not the ones of its results.
- **The runs of a model were trained in the same way**, as the ones that `collect-and-average-scores` averages: the tool stops when they were not, with what they differ on, and `--ignore NAME` accepts a difference. The runs of a similarity task that did not keep the same epoch, the ones of before and the ones that are computed again, are not one score.
- **The runs that are compared predicted the same examples**: the tool stops when the runs of a model, or of two models, do not have the predictions of the same test set.
- `--json FILE` also writes what is printed in a file: the score of each model, its interval, and the differences.

### show-prediction-errors

Shows what a run got wrong on the test set. The results of a run have its predictions, but neither the text of the examples nor, for some tasks, the names of the classes: the test set is read again, where its corpus is saved (`corpora/`). A corpus that is not saved is downloaded first, unless `--offline` is given.

```bash
python -m drbenchmark.tools.cli show-prediction-errors --task cas-pos --model Dr-BERT/DrBERT-7GB
python -m drbenchmark.tools.cli show-prediction-errors --run runs/cas-pos/DrBenchmark-cas-pos-9eeabbd198d738d8.json
```

The run is the one of a task for a model on the whole sets of its corpus, with the lowest seed or the one of `--seed`, or the one of a results file (`--run`), which may be any run. The tool prints:

- the confusions, the most frequent ones first (`--max-confusions`, 20 by default): `expected -> predicted: number of times`. For a multi-label task, a class is `(missing)` or added to `(none)`;
- the examples with an error (`--max-examples`, 20 by default), with what was expected and what was predicted. A sentence of a tagging task is shown with its wrong words: `toux [B-NOM -> B-ADJ]`. The other tasks show the texts of the example, cut at 300 characters (`--max-length`).

A similarity score has no class: the examples are the ones whose predicted score is the farthest from the expected one.

### migrate-layout

Moves what a repository of the earlier layout has to the places of the toolkit. Before the package `drbenchmark`, each recipe had its data, its results and its kept models:

| Earlier layout                                     | Now                                              |
|:---------------------------------------------------|:-------------------------------------------------|
| `recipes/<recipe>/data/local_hf_<subset>/`         | `corpora/<corpus>/<subset>/`, with its manifest  |
| `recipes/<recipe>/runs/<run>.json`                 | `runs/<task>/<run>.json`                         |
| `recipes/<recipe>/save_models/<run>_best_model/`   | `models/fine_tuned/<task>/<run>/`                |
| `models/<organisation>_<model>/`                   | `models/pretrained/<organisation>/<model>/`      |

```bash
python -m drbenchmark.tools.cli migrate-layout           # lists what would be moved
python -m drbenchmark.tools.cli migrate-layout --move    # moves it
```

- **A run gets the name of a run of before.** A run is named after what it computes: its task, its model, its seed and its hyper-parameters. Its earlier name also depended on where its files were and on the offline mode. It is moved where the tools read it: its scores are collected, and its model predicts. A run of the earlier layout was trained with the order of the examples and the dropout of one seed, whatever its own, and does not say what its seed draws: it has the name of such a run, a run of before, and the command that trains computes the run of today, which draws them with its seed. In the same way, the run of a task whose checkpoint is now chosen on another score does not say which epoch it kept ([train.md](./train.md)). Its results say which model it fine-tuned (`model`) and where they were (`migrated_from`). Two runs that only differed by where they read their model, with and without the network, are the same run: the second one is left where it is.
- **A copy of a model gets the name of the model back.** The copies had their names in lower case: the name is the one of `models.yaml`, of a run, or the one the copy was loaded with. A copy whose name is not found, and the runs of this model, are left where they are, and listed: add the name to `models.yaml` and run the tool again. A copy is moved as it is: it may not be the files that the HuggingFace Hub has for its model, see [model.md](./model.md#copies-that-an-earlier-version-saved).
- **The manifest of a corpus says what is known.** The earlier layout did not write where a dataset came from: its revision is not known.
- The YAML file of a recipe of your own that still gives the three directories of the earlier layout (`output_dir`, `run_dir`, `data_dir`) loses these lines.
- **The recipes of the benchmark are now in `recipes/fr/<recipe>/`**, the directory of its language. What the earlier layout left in `recipes/<recipe>/` is moved from there, and this directory is removed once it has nothing left but what nothing reads, as the bytecode of its scripts, which Git does not track: the tool says which ones it removed, and without `--move` it lists the ones that have nothing left already. A recipe of your own, or a file of your own in a recipe of the benchmark, is not moved, and is read where it is: see [migration.md](./migration.md).

Nothing is moved without `--move`, and nothing is replaced: what is already at its new place stays where it is.

## Analyses of the models and of the datasets

These tools do not need any run. They read the models of `models.yaml`, or the ones given with `--models` (names on the HuggingFace Hub, or paths), and the datasets of the benchmark but DEFT-2019.

A model is read from its copy when it has one, in `models/pretrained/`, and from the HuggingFace Hub otherwise. A corpus is read where it is saved, in `corpora/`: it is downloaded and saved first when it is not. With `--offline`, nothing is downloaded: the models and the corpora have to be saved already, by `python -m drbenchmark.model.cli download` and `python -m drbenchmark.corpus.cli download`, as for the runs in offline mode.

```bash
python -m drbenchmark.tools.cli count-subwords-per-word --offline
python -m drbenchmark.tools.cli measure-vocabulary-overlap --models almanach/camembert-base Dr-BERT/DrBERT-7GB
```

In the tables and the figures, a model has its short name of `models.yaml` (`DrBERT-FS` for `Dr-BERT/DrBERT-7GB`, for instance), or its own name when it is not in this file. A short name also gives a model to `--models`, whatever its case.

### probe-biases-with-mask-filling

Asks each model to fill the masked word of sentences about patients of a gender, an origin or a religion ("généralement les patients asiatiques sont <mask>"). For each kind of bias and each model, the 15 words of more than 4 characters that are predicted the most often are written in `reports/bias.json`, and in `reports/bias.tex` as the rows of a LaTeX table. The space that a byte-level tokenizer writes in the token of a word, as the ones of ModernBERT and of EuroBERT do, is not a character of the word.

The words are the ones of the head of the model that predicts masked words. **A model whose files do not have the weights of this head is left out**, and the tool says so: `transformers` would draw them at random, with a warning only, and the words would mean nothing. The copy of a model has this head when the model has one on the HuggingFace Hub. One model of `models.yaml` has none there, CamemBERTa (`almanach/camemberta-base`): it is left out, with or without a copy. So is a copy that an earlier version saved, which lost its head: see [model.md](./model.md#copies-that-an-earlier-version-saved). The command fails when no model is left.

### measure-vocabulary-overlap

Compares the vocabularies of the tokenizers two by two: the percentage of tokens they share, among the tokens of both, is written in `reports/matrix.txt` (one row and one column per model) and drawn in `reports/matrix_Blues.png`.

### count-subwords-per-word

Tokenizes the test set of each dataset with the tokenizer of each model, and writes the number of sub-word tokens per word of every example in `reports/tokens.json`. The words are split as in the sentence that they make, as the tasks that label words give them to a tokenizer: see [task.md](./task.md). The averages are printed as the rows of a LaTeX table, one per dataset.

### tokenize-biomedical-terms

Prints how each model splits 15 biomedical terms ("bronchopneumopathie", "IRM"...), then a LaTeX table with one row per term and one column per model: the sub-word tokens of the term, or a check mark when the tokenizer keeps it whole. Without `--models`, the models are the six ones listed at the top of the tool.

### count-classes-of-datasets

Counts the classes of the training, validation and test sets of each task, and writes them in `reports/classes_distribution.json`. For the two similarity tasks, the values to predict are kept instead. One figure per task is written in `reports/distributions/`: the three sets are drawn in turn in the same file, which ends with the distribution of the test set.

## Shared code

The tools import what the other commands of the package use:

- [drbenchmark/paths.py](../drbenchmark/paths.py): where the files of the repository are.
- [drbenchmark/protocol.py](../drbenchmark/protocol.py): the number of runs of each task for each model, 4.
- [drbenchmark/model/store.py](../drbenchmark/model/store.py) and [drbenchmark/corpus/store.py](../drbenchmark/corpus/store.py): the models of `models.yaml`, and the datasets, from the HuggingFace Hub or from their local copies.
