# Predicting

```bash
python -m drbenchmark.predict.cli --list
python -m drbenchmark.predict.cli --task cas-pos --model DrBERT-FS "Le patient présente une toux sèche."
python -m drbenchmark.predict.cli --task cas-pos --model DrBERT-FS --input sentences.txt --output labels.conll
python -m drbenchmark.predict.cli --task cas-pos --model DrBERT-FS --evaluate corpus.conll
python -m drbenchmark.predict.cli --task cas-pos --model DrBERT-FS --evaluate essai-pos
python -m drbenchmark.predict.cli --model-dir models/fine_tuned/cas-pos/<run> "Le patient présente une toux sèche."
```

Each run that fine-tunes an encoder keeps its best model in `models/fine_tuned/<task>/`. The command predicts with one of them, on your own data: the forms of the files that it reads and writes, and what is kept with a model, are below.

- **Which model**: the one of a task (`--task`) for a model that was fine-tuned (`--model`: its short name, its name on the HuggingFace Hub, or its path). When several runs kept their model, the one with the best score on the validation set is taken, among the runs on the whole training set, or the one of `--seed`. The runs of a corpus without a validation set have no such score: the one of the lowest seed is taken, after any run that has one. A run that was given a number of examples (`--max_train_samples`, `--max_val_samples`, `--max_test_samples`) is a try: its model is not taken. `--list` shows the runs, their scores and the one that is taken. `--model-dir` gives the directory of a kept model instead, wherever it is: the model of a try too, which the command then says.
- **What the model reads** is built by the script of the task, by the code that built it when the model was trained: the stop words of DiaMED are removed, the question and the five answers of FrenchMedMCQA are joined, and so on. A task that reads several texts is given them in their order, which the command says when their number is wrong: two sentences for CLISTER, a question and its five answers for FrenchMedMCQA.
- **A sentence, a file, or annotated data**: texts on the command line, or typed when none is given; `--input` for the examples of a file; `--evaluate` for annotated examples, which are scored with the metrics of the task.
- **The test set of another task**: `--evaluate` also takes the names of tasks of the benchmark, of the kind of the one of the model. The model of each run of the task that kept one, on its whole corpus, or the one of `--seed`, is evaluated on the test set of each of them, and the results of each evaluation are written with the runs of the task that is tested, `runs/essai-pos/`, as the command that trains writes them with `--test` ([train.md](./train.md)): an evaluation that is written is shown, and not computed again. `--list` shows these evaluations with the runs of the task that is tested, and says whose model each of them read. The model is given by `--task` and `--model`: the results are written next to the ones of its runs, the corpora are read where its run read its own, and the split is the test set (`--split`, `--output`, `--format` and `--words` go with a file or a saved corpus). The runs of a decoder are tested by the command that trains, which has what they ask with ([decoders.md](./decoders.md#the-test-set-of-another-task)): this command says so. A task in another language of its corpus is a task as another one, for `--task` as for `--evaluate`: `--task e3c-ner_clinical --model DrBERT-FS --evaluate e3c-ner_clinical@en` evaluates the models that were trained in French on the English test set.

The scores are the ones of [metrics.md](./metrics.md): `python -m drbenchmark.metrics.cli` computes them without a model, from two files.

## What is shown

A sentence with the labels of its words, `word/LABEL`, or `[several words]/LABEL` for an entity of several words; the name of a class; the names of the labels of a multi-label task; a similarity score; the letters of the answers of FrenchMedMCQA. For instance, the same sentence for `cas-pos` and for `quaero-ner_medline`, by two models fine-tuned from `Dr-BERT/DrBERT-7GB`:

```plain
Une/DET:ART femme/NOM de/PRP 44/NUM ans/NOM était/VER:impf hospitalisée/VER:pper pour/PRP une/DET:ART toux/NOM sèche/ADJ ./SENT
Une [femme de 44 ans]/LIVB était hospitalisée pour une [toux sèche]/DISO .
```

**Words**: for the tasks that read the words of a sentence, the sentence is split as most datasets of the benchmark are: the punctuation is apart, and `l'examen` gives `l'` and `examen`. With `--words`, the sentence is only split at its spaces: its words are given as they are.

## Files

`--input` reads the examples to predict and `--evaluate` annotated examples, in one of these forms (`--format` says which one when the name of the file does not):

| Form                              | Tasks                                 | Content                                                                                                                                       |
|:----------------------------------|:--------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------|
| Text file                         | all, without annotation               | One example per line. A tabulation between the texts of a task that reads several                                                             |
| CoNLL file (`.conll`)             | the ones that label words (POS, NER)  | One word per line, an empty line after each sentence. With `--evaluate`, the label of a word at the end of its line                           |
| CSV or TSV file (`.csv`, `.tsv`)  | the other ones                        | A first line that names the columns: the ones of the dataset of the task. With `--evaluate`, the column of the answer: the name of the class, the names of the labels separated by `\|`, the score, or the letters of the right answers |
| Directory                         | all                                   | A corpus that is saved, `corpora/<corpus>/<subset>/`, or a dataset saved by `datasets` (`save_to_disk`), with the columns of the dataset of the task. `--split` chooses its split (`test` by default) |

The predictions of `--input` are written on the standard output, or in the file of `--output`: in the CoNLL format for the tasks that label words (the word, then its label), in CSV for the other ones (the columns that were read, then `prediction`). `--evaluate` prints the scores of the task: the ones a run computes on its test set, for the whole corpus then for each class. The command computes in single precision, as a run does unless it is given `--half_precision true`: with the model of a run in half precision, the predictions are close to the ones that the run wrote, and not the same ([train.md](./train.md#what-the-runs-are-computed-on)). With `--output`, it also writes its predictions, next to what was expected.

**Predictions of another system**: `python -m drbenchmark.metrics.cli --task cas-pos --predictions predicted.conll --references annotated.conll` scores predictions that are in a file with the scores of a task, without any model: the two files are the ones that `--evaluate` reads and that `--output` writes. The scores of each kind of task, the ones of the table of the benchmark and the one that chooses the checkpoint of a run are in [drbenchmark/metrics/registry.py](../drbenchmark/metrics/registry.py).

## The models that are kept

A model of the size of BERT base takes about 440 MB, and every run that fine-tunes an encoder keeps one.

- `--keep_model false`, given to the command that trains or to a launcher, does not keep the model of a run: only its results stay. It is the same run, with the same name: to get its model later, remove its results file and run it again.
- `python -m drbenchmark.model.cli remove --fine-tuned` lists the kept models that are not taken to predict (for each task and each fine-tuned model, all but the one of the best run), and removes them with `--yes`. `python -m drbenchmark.model.cli list --fine-tuned` shows every kept model, with its size.
- What the run of a decoder kept of its training, its small matrices or all its weights, is in the same directory and is listed with the models: the command that predicts does not take it, and it is only removed with `--all` ([decoders.md](./decoders.md)).

**What is kept with a model**: the names of its classes, in its `config.json`, a description for programs, `drbenchmark.json` (task, model that was fine-tuned, seed, hyper-parameters, scores, script that builds what the model reads), and the same as a model card, `README.md`. The directory is enough to predict (`--model-dir`), and can be published on the HuggingFace Hub as it is: `python -m drbenchmark.model.cli publish --task <task> --model <model> --repository <your name>/<name of the model>` shows what it would send, and sends it with `--yes`. Outside this repository a model is given the text as it is typed, without what the script of its task does to it (the stop words that DiaMED removes, the texts that other tasks join): `drbenchmark.predict` is what gives a model what it was trained on.

**A model is kept as it was built**: the config of a kept model gives its special tokens the ids of the model that was fine-tuned, which the model was built with. When a training starts, the library gives the config of the model the ids of its tokenizer where they differ, and says so (`The tokenizer has new PAD/BOS/EOS tokens`): the run gives them back, and says it too. A model of the kind of RoBERTa counts the positions of its tokens from the id of its padding token: kept with the one of its tokenizer, it would not predict what its run predicted once it is loaded again. AliBERT is such a model, whose config says 1 and whose tokenizer 4.

**Models kept before the command that predicts existed**: the ones of the tasks that label words, of the similarity tasks and of `frenchmedmcqa-mcqa` predict as the recent ones. The classification models were saved without the names of their classes: a class is shown as `LABEL_<number>`. A directory given with `--model-dir` needs its task (`--task`).

## In Python

```python
from drbenchmark import predict

predict("cas-pos", "DrBERT-FS", ["Le patient présente une toux sèche."])

# To predict several times with the same model, load it once
model = predict.load("cas-pos", "DrBERT-FS")
example = model.example("Le patient présente une toux sèche.")
model.predict([example])
print(predict.list_runs())
```

The notebook [notebooks/predict_demo.ipynb](../notebooks/predict_demo.ipynb) highlights the entities of a sentence that is typed (`pip install notebook`).

The modules are in [drbenchmark/predict/](../drbenchmark/predict/): `cli` (the command), `predictor` (the runs that kept a model, and a model that is loaded with its task), `files` (the examples that are read and the predictions that are written) and `display` (a prediction as it is shown).
