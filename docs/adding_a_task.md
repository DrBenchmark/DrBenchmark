# Adding a task

A task of the benchmark is a Python script and a YAML file in a recipe, with a line in the table of the tasks. This guide adds the classification task of a corpus called MyCorpus, from the recipe in [recipes/fr/template/](../recipes/fr/template/): the same steps add a task of another kind.

```bash
cp -r recipes/fr/template recipes/fr/mycorpus
```

The recipes are in `recipes/fr/`, the directory of the language of the benchmark, which is in French: the table of the tasks looks for a recipe there. The template is next to them, and is the recipe of no task. The recipe of a corpus in another language is in the directory of its language, `recipes/es/mycorpus/`, with its prompts in this language, and its tasks are lines of `IN_LANGUAGES`, the tasks of the other languages, in the same file as `TASKS`: [languages.md](./languages.md).

| File of the recipe                | What it is                                                                         |
|:----------------------------------|:-----------------------------------------------------------------------------------|
| `scripts/cls.py`                  | The script of the task: it states what is specific to the task, in `TASK = ...`    |
| `yaml/cls.yaml`                   | Its hyper-parameters, its name and its dataset                                     |
| `run_cls.sh`                      | Its launcher, a shortcut for a shell: the script with its YAML file                |
| `README.md`                       | The description of the corpus and of its tasks                                     |

What is to change in these files is marked `TODO`. A recipe has nothing else: the corpora, the results of the runs and the models that they keep are in the directories of the repository, `corpora/`, `runs/` and `models/`.

## 1. Choose the kind of the task

The code that trains and evaluates is in the package, with one module for each kind of task: [drbenchmark/task/](../drbenchmark/task/) has what a task is, and [drbenchmark/model/encoders/](../drbenchmark/model/encoders/) what fine-tunes an encoder for it. The script of a task creates the `Task` of its kind. For a decoder to answer the task too, when its kind is one that a decoder answers, the recipe has a file of prompts, `prompts/<task>.yaml`: see [decoders.md](./decoders.md).

| Kind of task                         | Module                         | What the script gives                                                   | Columns of the dataset                                                                                         | Its name has    |
|:-------------------------------------|:-------------------------------|:------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|:----------------|
| A label for each word (POS, NER)     | `token_classification`         | the column of the tags (`ner_tags` by default), the score that chooses the checkpoint | `id`, `tokens` (the words of a sentence) and the tags: the classes of the words                  | `pos` or `ner`  |
| One class for a text                 | `sequence_classification`      | `build_text`, the columns it reads (`inputs`), the column of the class (`label` by default) | an identifier (`id` by default), the class, and what `build_text` reads                      | `cls`           |
| Several labels for a text            | `multi_label_classification`   | the column of the text                                                  | `id`, the text, `specialities` (the labels of the text) and `specialities_one_hot` (0 or 1 for each label)     | `cls`           |
| A similarity score for two sentences | `regression`                   | the two columns of the sentences, the column of the score               | `id`, the two sentences and a score between 0 and 5                                                            | `regr`          |
| The right answers of a question      | `multiple_choice`              | `build_text`, the columns it reads, the classes of the model (`labels`: the sets of answers) | `id`, the question, its answers (`answer_a`, ...) and `correct_answers`, the right ones           | `mcqa`          |

- A dataset has the splits `train` and `test`, and `validation` when it has a validation set: the model that a run keeps is chosen on it, and is the one of its last epoch for a dataset that has none ([corpus.md](./corpus.md)). Its classes are `ClassLabel` features: their names are the ones a model is saved with.
- **The name of a task says its kind.** A name is `<recipe>-<task>`, with one hyphen: `mycorpus-cls`. The recipe is the name of its directory. The scores that are kept of a run, the ones of the table of the benchmark and the score that chooses its checkpoint are the ones of the kind of its task, which is read after the hyphen (`kind_of` in [drbenchmark/metrics/registry.py](../drbenchmark/metrics/registry.py)): it has to have `pos`, `ner`, `cls`, `regr` or `mcqa`. The YAML file of the task may give it another main score, `main_metric`, and another score for its checkpoint, `selection_metric`, among the ones of its kind: see [metrics.md](./metrics.md).
- A question whose answers are chosen among the ones that it gives is one class for the model, the set of its right answers: `ab`. The script gives the classes, `multiple_choice.sets_of_answers()` for every set of answers among five, and may build its text with `multiple_choice.question_and_answers`, as [FrenchMedMCQA](../recipes/fr/frenchmedmcqa/scripts/mcqa.py) does. Questions that have one right answer have their answers as classes, `multiple_choice.LETTERS`, as the ones of [MedExpQA](../recipes/fr/medexpqa/scripts/mcqa.py): their checkpoint is chosen on their accuracy, which is also their score, for a run and in the tables, once the name of the task is in `ONE_ANSWER`, in [drbenchmark/metrics/registry.py](../drbenchmark/metrics/registry.py). Until then they are scored as the questions that have several right answers, by their Hamming score and their exact match ratio, which is this accuracy.
- A task of another kind has a class of its own in its script: the class of a kind, which changes what differs for the task, as its classes or its scores. The task of [FrBMedQA](../recipes/fr/frbmedqa/scripts/mcqa.py), whose answer is one of numbered candidates, is a classification that has the scores of the questions.

## 2. Write the script and the YAML file

In `scripts/cls.py`, the task of the template is the classification of a text:

```python
def build_text(e, tokenizer):
    return e["text"]


TASK = sequence_classification.Task(dataset="DrBenchmark/MyCorpus", build_text=build_text, inputs={"text": "text"}, label_column="label")
```

- `dataset` is the name of the dataset on the HuggingFace Hub.
- `build_text` returns the text that the model reads for an example. `inputs` names the columns that it reads, and says whether each is a `"text"` or the `"words"` of a sentence: the command that predicts asks for them, and builds the text with the same function.
- The first lines of the script are the ones of every script: they find the shared code, and read the arguments of the run before the libraries that train are loaded.

In `yaml/cls.yaml`, `task` is the name of the task, `dataset` the same dataset, and `subset` the subset that is read when the dataset has several. The hyper-parameters are the values of a run: an option of the command line takes the place of one of them (`--epochs 5`). A run that lacks one of these values stops with its name; without `train_ratio`, it uses the whole training set.

A script and its YAML file are named after the task: `cls.py` and `cls.yaml` for `mycorpus-cls`. The launcher and the README name these files: change them when the files are renamed.

## 3. Add the task to the table of the tasks

A line of `TASKS`, in [drbenchmark/task/registry.py](../drbenchmark/task/registry.py), with the script and the YAML file:

```python
    'mycorpus-cls': Script('cls.py', 'cls.yaml'),
```

One script can do several tasks, each with a YAML file of its own, as the two scope detection tasks of CAS. A script that reads several subsets of a dataset with one YAML file has the subset as a third value, as E3C: the YAML file names what the tasks share, `e3c-ner`, and a run is the one of the task of the table that reads its subset and whose name begins with it, `e3c-ner_clinical`.

## 4. Give the data

A run reads the corpus of its task where it is saved, whatever the corpus comes from: `corpora/mycorpus/default/`. The directory of a corpus is the name of its dataset, without `DrBenchmark/` and in lower case; `default` is the directory of a dataset without subset.

- **A corpus that is in files** is imported from one file for each split:

```bash
python -m drbenchmark.corpus.cli import --name mycorpus --train train.csv --validation dev.csv --test test.csv --class-column label
```

  The files are CSV, TSV or JSON lines files, whose columns are the ones of the dataset, or CoNLL files for the labels of words. `--class-column`, `--labels-column`, `--score-column` and `--words-column` say what the columns have: the classes of a column are the values that it has in the files. `--url` reads the files in an archive of the web. `python -m drbenchmark.corpus.cli import --help` describes these options.
- **A dataset of the HuggingFace Hub** is downloaded and saved the first time a run reads it, with `offline: False` in `config.yaml` or `--offline false`. With `offline: True`, the default value, nothing is downloaded: `python -m drbenchmark.corpus.cli download DrBenchmark/MyCorpus` saves it first.
- **A corpus of the benchmark** has a module of its own in the catalogue, [drbenchmark/corpus/catalogue/](../drbenchmark/corpus/catalogue/), in the directory of its language: `fr/mycorpus.py`, with its class, a `Corpus` named `MyCorpus`. The corpora are the ones of the modules: there is no list to add it to. The class of a corpus that is in the organisation of the benchmark on the Hub gives its source, `Hub("DrBenchmark/MyCorpus")`, and its subsets, as the one of [CAS](../drbenchmark/corpus/catalogue/fr/cas.py). `python -m drbenchmark.corpus.cli download` then saves it with the other ones.
- **A corpus that is read where its authors distribute it** has a class that gives its files, each with its SHA-256, `Zenodo(record, files)` for a record of Zenodo, `HubFiles(repository, commit, files)` for a repository of the Hub and `GitHub(repository, commit, files)` for one of GitHub, its licence and its page. Its method `convert(directory, subset)` makes the three splits of these files, with the columns of the kind of the task: the class of [FRACCO](../drbenchmark/corpus/catalogue/fr/fracco.py) is one of them. The module loads no library when it is imported: `convert` imports the ones that it needs. `download` saves the corpus as the other ones. The YAML file names it as a corpus of the benchmark: `dataset: "DrBenchmark/MyCorpus"`. [corpus.md](./corpus.md#the-catalogue) describes the catalogue.

`python -m drbenchmark.corpus.cli list` shows the corpora that are saved, and `info mycorpus` what the manifest of one of them says: where it comes from, the size of its splits, its columns and the names of its classes.

## 5. Try the task

```bash
python -m drbenchmark.train.cli --tasks mycorpus-cls --models Dr-BERT/DrBERT-7GB --epochs 1
python -m drbenchmark.tools.cli collect-and-average-scores
python -m drbenchmark.predict.cli --task mycorpus-cls --model Dr-BERT/DrBERT-7GB "Le patient présente une toux sèche."
```

The first command trains and evaluates a model: it writes its results in `runs/mycorpus-cls/` and keeps its model in `models/fine_tuned/mycorpus-cls/`. The second one collects the scores in `reports/results.json`. The third one predicts the class of a sentence with the model that the run kept. [tutorial.md](./tutorial.md) shows what these commands print, for a task of the benchmark.

## 6. Add it to the tests

The tests run every task of the benchmark with a tiny model, on synthetic datasets that have the columns of the real ones: add the one of the recipe to `build_all`, in [tests/synthetic.py](../tests/synthetic.py), with a key for each of its subsets (`None` without subset).

```python
        "mycorpus": {
            None: build(
                {"id": str, "text": text, "label": lambda i: i % 3},
                {"id": Value("string"), "text": Value("string"), "label": ClassLabel(names=["first", "second", "third"])},
            ),
        },
```

`pytest` then trains the task, predicts with its model and gives its results to the tools. `pytest -m "not e2e"` only does the fast checks, which say what is missing for a task of the benchmark:

- the YAML file has the keys of the other ones, and its dataset is `DrBenchmark/<Corpus>`, for a recipe named `<corpus>`;
- the README of the recipe names the task, its launcher (`` `run_cls.sh` ``), its YAML file (`` `yaml/cls.yaml` ``) and its subset;
- the table of [README.md](../recipes/README.md) has a row for the task, with the command of its launcher;
- every script, launcher and YAML file of the recipe belongs to a task;
- its corpus is in the catalogue, with the subset of the task;

## 7. Add it to the tables

- [build-excel-table-of-scores](../drbenchmark/tools/scores/build_excel_table_of_scores.py) lists the rows of the table of the benchmark: add the task to `order`, and its corpus to `dataset2pretty`.
- The main [README.md](../README.md) has the table of the tasks and a description of each dataset, which begins with the name of the dataset, as a link to its page: the page that the class of its corpus gives (`homepage`).
- The tools that analyse the datasets, [count-classes-of-datasets](../drbenchmark/tools/analysis/count_classes_of_datasets.py) and [count-subwords-per-word](../drbenchmark/tools/analysis/count_subwords_per_word.py), have their own lists of datasets.
