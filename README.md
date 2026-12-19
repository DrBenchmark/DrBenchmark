<p align="center">
  <img src="./assets/logo.svg" alt="DrBenchmark" width="250"/>
</p>

# DrBenchmark: A Large Language Understanding Evaluation Benchmark for French Biomedical Domain

DrBenchmark is a benchmark of language understanding for the French biomedical domain, and the toolkit that runs it. It has 34 tasks, built on 19 corpora: part-of-speech tagging, named-entity recognition, classification, multiple-choice question answering and semantic textual similarity. Two kinds of models are evaluated on them, on the same test sets and with the same scores:

- **encoders**, as CamemBERT, DrBERT or ModernBERT, which are fine-tuned for each task;
- **decoders**, the large language models, which are asked a prompt for each example: as they are, after a few examples, or once they are trained to write the answers (full fine-tuning, LoRA, QLoRA, DoRA).

Each run writes its scores, its predictions and what it was computed with, and the tools turn the runs into the tables of the benchmark. The benchmark was first published at LREC-COLING 2024, with 20 tasks and 8 masked language models, pre-trained on general or on biomedical data, with English models among them to assess what they transfer to French: no single model excelled across all the tasks, and the generalist models were sometimes still competitive. See [the paper](https://hal.science/hal-04470938) and [how to cite it](#citing-drbenchmark).

**Contents**: [Quick start](#quick-start) · [Running the benchmark](#running-the-benchmark) · [Encoders and decoders](#encoders-and-decoders) · [Scores and tables](#scores-and-tables) · [Using a trained model](#using-a-trained-model) · [Evaluate other models](#evaluate-other-models) · [Add a task](#add-a-task) · [Tasks](#tasks) · [Datasets](#datasets) · [Documentation](#documentation) · [Tests](#tests) · [Citing DrBenchmark](#citing-drbenchmark)

## Quick start

```bash
git clone https://github.com/DrBenchmark/DrBenchmark
cd DrBenchmark
conda create -n DrBenchmark python pip
conda activate DrBenchmark
pip install -r requirements.txt
```

```bash
# One task and one model: the corpus and the model are downloaded from the HuggingFace Hub
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models Dr-BERT/DrBERT-7GB --offline false
# Every task, for every model of models.yaml, with four seeds
python -m drbenchmark.train.cli --tasks all --nb-run 4
# The scores of the runs, averaged, and the table of the benchmark
python -m drbenchmark.tools.cli report
```

**New to the benchmark?** [docs/tutorial.md](./docs/tutorial.md) goes through one task step by step, with what each command prints: it trains a model, collects the scores of its runs and tests the model on a sentence.

About the installation:

- **With conda**, `conda env create -f environment.yml` creates the `DrBenchmark` environment and installs the dependencies of `requirements.txt` in it: it does what the two commands above do.
- **The versions**: `requirements.txt` bounds each dependency below the next major release after the one the tests were run with, and the tests are also run with the lowest versions that it allows. `pip install -r requirements.txt -c constraints.txt` installs exactly the versions of a tested environment (Python >= 3.12 is needed). If a GLIBC or CMake error occurs, try `pip install -r requirements.txt "pyarrow<20" "safetensors<0.7"`.
- **The commands** of the package `drbenchmark` are run with `python -m`, from the root of the repository. Once the package is installed (`pip install -e .`), they can be run from any directory: they find the files of the repository from the location of the package, and a relative path that is given to them, as the one of a local model, is relative to the current directory.
- **The Python that runs them** is the one of the environment that has the libraries. In a terminal where it is not activated, a command says which library is not installed, and for which Python: activate the environment and run it again.
- **Bash** is only needed by the launchers of the recipes (`run*.sh`) and by the jobs for SLURM. The benchmark has not been tested on Windows.

## Running the benchmark

A run is a task, a model and a seed. `python -m drbenchmark.train.cli` starts the script of the task for each run, and each run writes its results in `runs/<task>/`.

```bash
# Two tasks, two models of models.yaml by their short names, four runs of each
python -m drbenchmark.train.cli --tasks cas-pos quaero-ner_medline --models DrBERT-FS CamemBERT --nb-run 4
# The options of the recipes are given to every run
python -m drbenchmark.train.cli --tasks cas-pos --epochs 1 --train_ratio 0.25
```

| Option                               | What it gives                                                                                              |
|:-------------------------------------|:-----------------------------------------------------------------------------------------------------------|
| `--tasks`                            | Names of tasks, or `all`: `--help` lists them, and [recipes/README.md](./recipes/README.md) describes them |
| `--models`                           | Short names of `models.yaml`, names on the HuggingFace Hub or directories (default: the models of `models.yaml`) |
| `--nb-run`, `--seed`                 | The number of runs of each task for each model, and the seed of the first one: 0, then 1, and so on        |
| `--epochs`, `--learning_rate`, ...   | The options of the recipes, which take the place of the values of the YAML file of a task and of `config.yaml` |
| `--devices`, `--strategy`, `--slurm` | What the runs are computed on: see [below](#what-the-runs-are-computed-on)                                 |

- **A run that is computed is not computed again.** Its results are looked for in `runs/<task>/` before anything is loaded: the same command resumes a benchmark that was interrupted, and `--nb-run 4` after `--nb-run 2` only computes the two runs that are missing. The last message of the command says how many runs were computed, were already computed and failed. A launcher of a recipe that is given no seed draws one: the command does not take such a run for one of its own.
- **A run is named after what it computes**: its task, its model, its seed and its hyper-parameters. A run with other hyper-parameters is another run, with its own results. `--offline`, `--keep_model` and `--devices` do not make another run: they say whether the network is used, what is kept and what the run is computed on.
- **What a run shows**: the files that its values come from, then every parameter that it has, with the ones that nothing gave to it (its method, its device, what it keeps), one line for each epoch, and the scores of its test set. [docs/train.md](./docs/train.md) shows these lines.
- **The model of a run** is the one of the epoch whose score on the validation set is the best: the highest F1, weighted F1, accuracy, Hamming score or EDRM, and the lowest loss for a decoder that is trained. A corpus may have no validation set, a training set and a test set alone: a run then evaluates nothing while it trains, and keeps the model of its last epoch. The two similarity tasks, which now keep the epoch of the highest EDRM, kept the one of the highest RMSE in the first version of the benchmark, and the numbers of the paper for them are the ones of such models: [docs/train.md](./docs/train.md) says what a run does now, and what becomes of the runs of before.
- **What an encoder reads of a text** is its first 512 sub-word tokens, whatever the model: `max_position_embeddings` of `config.yaml`, the value of the paper. A model that reads more, as ModernBERT (8,192 tokens), is given longer texts with `--max_position_embeddings 8192`: it is another run, which needs more memory. This number is not checked against what a model reads: CamemBERT and BERT read 512 tokens, and fail on a longer text.

### Without network access

`offline` is `True` by default in `config.yaml`: nothing is downloaded, and the corpora and the models have to be saved first, in `corpora/` and `models/pretrained/`. This is the mode of a machine or a cluster without network access.

```bash
python -m drbenchmark.corpus.cli download                      # the corpora of the benchmark
python -m drbenchmark.corpus.cli download E3C --languages en   # the English subsets of a corpus that has other languages
python -m drbenchmark.model.cli download                       # the models of models.yaml
python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB    # or some of them
```

With `offline: False` in `config.yaml`, or `--offline false` given to the command that trains, a corpus that is not saved yet is downloaded from the HuggingFace Hub and saved, and a model that has no copy is read from the Hub. A run is the same one in both modes: it has the same name, and is not computed twice. The access to **DEFT-2019** is restricted: once its data is acquired, `python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory of its files>` saves the corpus where the runs read it (see [its README](./recipes/fr/deft2019/README.md)).

### What the runs are computed on

| Option                          | What it does                                                                                                         |
|:--------------------------------|:---------------------------------------------------------------------------------------------------------------------|
| nothing                         | One run after the other, each on one GPU: the first one that is visible, even on a machine that has several. Without a GPU, the one of a Mac, or the CPU |
| `--devices cpu`                 | One run after the other, on the CPU, whatever the machine has                                                         |
| `--devices N`                   | N runs at the same time, each on one of N GPUs. What each run prints is written in a file of `logs/`                  |
| `--devices N --strategy ddp`    | One run after the other, each trained on N GPUs that share each batch (DistributedDataParallel)                       |
| `--slurm <profile>`             | Nothing is computed: a job array for SLURM is written, with one job for each run that is not computed yet             |

- **One GPU for a run, unless it is asked otherwise.** Without this, a machine with several GPUs gives all of them to a run, and each of them reads a batch: the run does not train with the batch size of its task any more.
- **A shared training keeps the batch size of the task.** With `--strategy ddp`, N processes train a run together, and each of them reads `batch_size / N` examples: the weights are updated as often as on one GPU. The run then evaluates the model that they trained on the test set and writes its results, alone. The training of a decoder is shared in the same way (`full_finetuning`, `lora`, `dora`).
- **Half precision is an option, for an encoder.** `--half_precision true` fine-tunes with numbers of 16 bits where numbers of 32 bits are not needed, on a GPU: mixed precision, which a GPU of NVIDIA computes faster and in less memory, and which the GPU of a Mac computes no faster. Its numbers are slightly different: it is another run than the one in single precision, under another name, and the tools do not average the two together: see [docs/train.md](./docs/train.md#what-the-runs-are-computed-on).
- **A run is the same one on every machine**: what it is computed on is not part of its name. Its results say what it was trained on, and the tools say when the runs that they average were not trained on the same hardware.

### Running with SLURM

`--slurm <profile>` writes a job array instead of doing the runs: one job for each run that is asked for and whose results do not exist yet. It is printed, or given to `sbatch` with `--submit`:

```bash
python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm default > jobs.sh    # look at it, then: sbatch jobs.sh
python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm default --submit
```

- A job is the command for one run, with the options that were given. It goes to the repository first: the job array can be submitted from any directory, and SLURM writes the logs of the jobs in `logs/`.
- As a run whose results exist has no job, the same command, once the jobs are done, only writes the jobs of the runs that failed or were not done.
- A profile is a YAML file of [slurm/](./slurm/), named after its cluster: what each job asks SLURM for, how many jobs run at the same time, and what a job runs before the command (the modules to load, the environment to activate). Copy [slurm/default.yaml](./slurm/default.yaml) to make the one of your cluster.
- With `--devices N --strategy ddp`, each job trains its run on N GPUs: the profile has to ask for them (`gpus-per-node: N`).

On **Jean-Zay**: find your account identifier with the command `idr_compuse`, replace `<ACCOUNT>` by it in [slurm/jean-zay.yaml](./slurm/jean-zay.yaml), then run `python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm jean-zay --submit`.

## Encoders and decoders

`models.yaml` has a part for each kind of model, and a run does with its model what its method says:

| Model   | Method                  | What the run does                                                                                                 |
|:--------|:------------------------|:------------------------------------------------------------------------------------------------------------------|
| Encoder | `full_finetuning`       | A head is added to the model for the task, and all its weights are fine-tuned                                     |
| Decoder | `zero_shot`             | The model is asked the prompt of the task for each example, and its answer is read                                |
| Decoder | `one_shot`, `few_shot`  | The same, after examples of the training set with their answers (`--shots`), chosen as `--shot_selection` says    |
| Decoder | `full_finetuning`       | All the weights of the model are trained to write the answers of the training set                                 |
| Decoder | `lora`, `qlora`, `dora` | Small matrices that are added to its layers are trained: on its weights, on weights of 4 bits, or with magnitudes |

```bash
# A model that models.yaml does not have: the run says that it is a decoder. It is asked as it is
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder
# Five examples of the training set before each question, drawn with each of four seeds
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --shots 5 --nb-run 4
# The five examples that balance the classes, or the five closest ones to each question for an encoder
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --shots 5 --shot_selection balanced
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --shots 5 --shot_selection semantic --shot_encoder DrBERT-FS
# The model is first trained to write the answers of the training set, with LoRA
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models mistralai/Mistral-7B-Instruct-v0.3 --architecture decoder --method lora
```

- **The prompts** of a task are in a file of its recipe, `recipes/fr/<recipe>/prompts/<task>.yaml`: every task of the benchmark has one, and `--prompt` chooses another prompt of the file.
- **The answers** are read as the predictions of the task: letters for a question, the name of a class, a score, a label for each word. An answer that cannot be read is a wrong prediction, and the run says how many there are.
- **A model that thinks before it answers** is asked for its answer alone, unless `--thinking 512` gives it tokens to think with before each answer: see [docs/decoders.md](./docs/decoders.md).
- **What a decoder trained is kept**: the small matrices of `lora`, `qlora` and `dora`, without the weights of the model, in `models/fine_tuned/<task>/`, and all the weights of `full_finetuning` with `--keep_model true`. The command that predicts takes the model of a run that fine-tuned an encoder.
- `lora`, `qlora` and `dora` need the library `peft`, which `requirements.txt` has, and `qlora` also needs `bitsandbytes` and a GPU of NVIDIA.

[docs/decoders.md](./docs/decoders.md) has the methods, the prompts, how an answer is read and what each method costs.

## Scores and tables

```bash
# The scores of every run, their averages, the runs that are missing, and the table of the benchmark
python -m drbenchmark.tools.cli report
# Step by step: the scores and their averages, then the LaTeX table with the standard deviations
python -m drbenchmark.tools.cli collect-and-average-scores
python -m drbenchmark.tools.cli build-latex-table-of-scores --std
# What a run got wrong on its test set
python -m drbenchmark.tools.cli show-prediction-errors --task cas-pos --model Dr-BERT/DrBERT-7GB
```

| Kind of task                              | Scores                              |
|:------------------------------------------|:------------------------------------|
| POS tagging, named-entity recognition     | `overall_f1`, `overall_accuracy`    |
| Classification (multi-class, multi-label) | `macro_f1`, `weighted_f1`           |
| MCQA, several answers                     | `hamming_score`, `exact_match`      |
| MCQA, one answer                          | `accuracy`                          |
| Semantic textual similarity               | `edrm`, `spearman_correlation_coef` |

- **The scores are written in `reports/`**: the ones of each run, their averages and their standard deviations, then the tables. The runs of an encoder are gathered under the name of their model, and the ones of a decoder under its name and what they did with it: `model [zero_shot]`, `model [few_shot 5]`, `model [lora]`. The runs that another optimizer than AdamW trained are gathered apart, under a name that has it: `model [muon]`.
- **The runs that are averaged were trained in the same way.** When the runs of a task for a model do not share their hyper-parameters, their corpus or the revision of their model, nothing is written, and the tool lists what differs.
- **How sure a score is**: `python -m drbenchmark.tools.cli estimate-confidence-intervals --task cas-pos --models DrBERT-FS CamemBERT` gives the confidence interval of the scores of a task, and tests the difference between two models, from the predictions that the runs kept: nothing is trained again.
- **The predictions of another system** are scored with the scores of a task, without any model: `python -m drbenchmark.metrics.cli --task cas-pos --predictions predicted.conll --references annotated.conll`.

[docs/tools.md](./docs/tools.md) describes the tools, and [docs/metrics.md](./docs/metrics.md) the scores of each kind of task.

## Using a trained model

Each run that fine-tunes an encoder keeps its best model in `models/fine_tuned/<task>/`. `python -m drbenchmark.predict.cli` predicts with it on your own data: a sentence, a file or an annotated corpus.

```bash
# The runs, their scores and the models that they kept
python -m drbenchmark.predict.cli --list
# The labels of the words of a sentence
python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB "Le patient présente une toux sèche."
# The sentences of a file, one per line
python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB --input sentences.txt --output labels.conll
# An annotated corpus: the scores of the task, as a run computes them on its test set
python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB --evaluate corpus.conll
```

The same sentence for `cas-pos` and for `quaero-ner_medline`, by two models fine-tuned from `Dr-BERT/DrBERT-7GB`:

```plain
Une/DET:ART femme/NOM de/PRP 44/NUM ans/NOM était/VER:impf hospitalisée/VER:pper pour/PRP une/DET:ART toux/NOM sèche/ADJ ./SENT
Une [femme de 44 ans]/LIVB était hospitalisée pour une [toux sèche]/DISO .
```

- **Which model**: `--task` is the name of a task and `--model` the model that was fine-tuned. When several runs kept their model, the one with the best score on the validation set is taken, and `--seed` takes another one. `--model-dir` gives the directory of a kept model instead, wherever it is.
- **What the model reads** is built by the script of the task, by the code that built it when the model was trained.
- **A kept model takes about 440 MB** for a model of the size of BERT base. `--keep_model false` does not keep the model of a run, and `python -m drbenchmark.model.cli remove --fine-tuned` removes the models that are not taken to predict.
- **A kept model can be published** on the HuggingFace Hub as it is, with the names of its classes, a description and a model card: `python -m drbenchmark.model.cli publish`.

[docs/predict.md](./docs/predict.md) has the forms of the files that are read and written, what is kept with a model, and the same in Python and in a notebook.

## Evaluate other models

1. Open the `./models.yaml` file.
2. Add a line for each model you wish to evaluate, in the part of its architecture: a short name, then the name of its repository on the HuggingFace Hub, or the path of its directory (_prefer absolute file path_). The file has a part for the encoders, `encoders:`, and a part for the decoders, `decoders:`. The lines that start with `#` are ignored.

For example, we chose the following models for the DrBenchmark paper:

```yaml
encoders:
  CamemBERT: almanach/camembert-base
  CamemBERTa: almanach/camemberta-base
  FlauBERT: flaubert/flaubert_base_uncased
  XLM-RoBERTa: FacebookAI/xlm-roberta-base
  PubMedBERT: microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext
  DrBERT-FS: Dr-BERT/DrBERT-7GB
  DrBERT-CP: Dr-BERT/DrBERT-4GB-CP-PubMedBERT
  CamemBERT-BIO: almanach/camembert-bio-base
```

`models.yaml` also has sixteen encoders that were added since the paper, as ModernBERT, EuroBERT and French or biomedical models that were built from them: [docs/model.md](./docs/model.md#the-models-of-the-file) lists them, with what they need.

- **The short name** of a model is its name in the tables and the figures. It also names the model on a command line, whatever its case: `--models drbert-fs` is `--models Dr-BERT/DrBERT-7GB`. The results of a run have the name of its model, not its short name: renaming a model in the file renames no run.
- **A model that the file does not have** is given by its name on the Hub or by the path of its directory, and is an encoder unless the run says otherwise (`--architecture decoder`).
- **`python -m drbenchmark.model.cli`** manages the models: `list` shows the ones of the file and the copies that are saved, `download` saves copies for a machine without network access, and `info`, `verify` and `remove` print, check and remove a copy.

## Add a task

A task is a Python script and a YAML file in a recipe, with a line in the table of the tasks, `drbenchmark/task/registry.py`, and a file of prompts for the decoders. [docs/adding_a_task.md](./docs/adding_a_task.md) is a guide to add one, from the template recipe [recipes/fr/template/](./recipes/fr/template/): its data, its script, its tests and its place in the tables.

## Tasks

|  **Dataset**           | Train | Validation | Test | Task                                       | Metrics             | HuggingFace                                                       |
|:----------------------:| -----:| ----------:| -----:|:------------------------------------------:|:------------------:|:-----------------------------------------------------------------:|
| CAS - Task 1           |  2653 |        379 |  758 | Part-Of-Speech Tagging (POS)               | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/CAS)           |
| CAS - Task 2           |  2653 |        379 |  758 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/CAS)           |
| CAS - Task 3           |  2653 |        379 |  758 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/CAS)           |
| CAS - Task 4           |  2653 |        379 |  758 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/CAS)           |
| ESSAI - Task 1         |  5072 |        725 | 1450 | Part-Of-Speech Tagging (POS)               | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/ESSAI)         |
| ESSAI - Task 2         |  5073 |        725 | 1450 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/ESSAI)         |
| ESSAI - Task 3         |  5072 |        725 | 1450 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/ESSAI)         |
| ESSAI - Task 4         |  4620 |        660 | 1321 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/ESSAI)         |
| QUAERO - EMEA          |   482 |        437 |  427 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/QUAERO)        |
| QUAERO - MEDLINE       |   833 |        832 |  833 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/QUAERO)        |
| E3C - Task 1           |  2087 |        302 | 1109 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/E3C)           |
| E3C - Task 2           |   776 |        111 |  222 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/E3C)           |
| MorFITT                |  1514 |       1022 | 1088 | Multi-label Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/MORFITT)       |
| FrenchMedMCQA - Task 1 |  2171 |        312 |  622 | Multiple-Choice Question Answering (MCQA), several answers | Hamming Score / EMR | [LINK](https://huggingface.co/datasets/DrBenchmark/FrenchMedMCQA) |
| FrenchMedMCQA - Task 2 |  2171 |        312 |  622 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/FrenchMedMCQA) |
| Mantra-GSC - EMEA      |    70 |         10 |   20 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/MANTRAGSC)     |
| Mantra-GSC - MEDLINE   |    70 |         10 |   20 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/MANTRAGSC)     |
| Mantra-GSC - PATENT    |    35 |          5 |   10 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/MANTRAGSC)     |
| CLISTER                |   499 |        101 |  400 | Semantic textual similarity (STS)          | EDRM / Spearman     | [LINK](https://huggingface.co/datasets/DrBenchmark/CLISTER)       |
| DEFT-2019 (restricted) |  3543 |       1340 | 7202 | Named Entity Recognition (NER)             | F1                  | [LINK](https://web.archive.org/web/20221203123027/https://deft.lisn.upsaclay.fr/2019/) |
| DEFT-2020 - Task 1     |   498 |        102 |  410 | Semantic textual similarity (STS)          | EDRM / Spearman     | [LINK](https://huggingface.co/datasets/DrBenchmark/DEFT2020)      |
| DEFT-2020 - Task 2     |   460 |        112 |  530 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/DEFT2020)      |
| DEFT-2021 - Task 1     |  2153 |        793 | 1766 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/DEFT2021)      |
| DEFT-2021 - Task 2     |   118 |         49 |  108 | Multi-label Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/DEFT2021)      |
| DiaMED                 |   509 |         76 |  154 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/DiaMED)        |
| PxCorpus - Task 1      |  1386 |        198 |  397 | Named Entity Recognition (NER)             | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/PxCorpus)      |
| PxCorpus - Task 2      |  1386 |        198 |  397 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/DrBenchmark/PxCorpus)      |
| MediQAl - MCQU         | 10113 |       2561 | 4343 | Multiple-Choice Question Answering (MCQA), one answer | Accuracy            | [LINK](https://huggingface.co/datasets/ANR-MALADES/MediQAl)       |
| MediQAl - MCQM         |  5767 |       1466 | 3384 | Multiple-Choice Question Answering (MCQA), several answers | Hamming Score / EMR | [LINK](https://huggingface.co/datasets/ANR-MALADES/MediQAl)       |
| MedExpQA               |   434 |         63 |  125 | Multiple-Choice Question Answering (MCQA), one answer | Accuracy            | [LINK](https://huggingface.co/datasets/HiTZ/MedExpQA)             |
| PARHAF                 |  4309 |        621 | 1255 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/HealthDataHub/PARHAF)      |
| FRACCO                 | 39521 |       5556 | 11174 | Named Entity Recognition (NER)            | F1                  | [LINK](https://zenodo.org/records/17284817)                       |
| FRASIMED - DISTEMIST-FR |  8534 |       1227 | 2602 | Named Entity Recognition (NER)            | F1                  | [LINK](https://zenodo.org/records/8355629)                        |
| FrBMedQA               | 16310 |       1776 | 1755 | Multiple-Choice Question Answering (MCQA), one answer | Accuracy            | [LINK](https://huggingface.co/datasets/abdellahennajari/FrBMedQA) |

The first version of the benchmark has 20 of these tasks. The tasks 2, 3 and 4 of CAS and ESSAI, and DEFT-2019, are additional tasks, and so are the tasks of the corpora that were added since, which are read where their authors distribute them: MediQAl, MedExpQA, PARHAF, FRACCO, FRASIMED and FrBMedQA. The names of the tasks on a command line, and the way to run each of them separately, are in [recipes/README.md](./recipes/README.md).

## Datasets

[CAS](http://natalia.grabar.free.fr/resources.php) is a corpus of 717 clinical cases, split into 3,790 sentences, annotated for four tasks: (i) part-of-speech tagging (31 tags), (ii) multi-class classification of the sentences according to whether they contain a negation, a speculation, both or none, and the detection of the scope of (iii) negations and (iv) speculations, both handled as named-entity recognition tasks.

[ESSAI](https://web.archive.org/web/20240506123112/http://clementdalloux.fr/?page_id=28) is a corpus of clinical trial protocols, split into 7,247 sentences, annotated for the same four tasks as CAS, with 35 part-of-speech tags.

[QUAERO](https://web.archive.org/web/20240624042319/https://quaerofrenchmed.limsi.fr/) The QUAERO French Medical Corpus introduces an extensive corpus of biomedical documents annotated at the entity and concept levels to provide NER and classification tasks. Three text genres are covered in the original corpus, comprising a total of 103,056 words; DrBenchmark uses two of them: drug leaflets from EMEA and titles from MEDLINE. Ten entity categories corresponding to UMLS Semantic Groups were annotated, using automatic pre-annotations validated by trained human annotators. Overall, a total of 26,409 entity annotations were mapped to 5,797 unique UMLS concepts. To simplify the evaluation process, nested entities are not kept: when several annotations overlap, only the longest one is used. The EMEA documents are also split into sentences, as some of them exceed the maximum input length of the models.

[E3C](https://github.com/hltfbk/E3C-Corpus) is a multilingual corpus of clinical narratives annotated for the named-entity recognition task.  It consists of two types of annotations: (i) clinical entities (e.g., pathologies), (ii) temporal information and factuality (e.g., events). It handles 5 languages (French, English, Italian, Spanish and Basque) but in our case, we are only interested by French. The other languages are not tasks of the benchmark: the toolkit runs them under the name of the task followed by the language, `e3c-ner_clinical@en` ([docs/corpus.md](./docs/corpus.md#other-languages)).

[MorFITT](https://hal.science/hal-04125879) is the first multi-label corpus in French annotated in specialties in the medical field. It is composed of 3,624 abstracts of scientific articles from PubMed, annotated in 12 specialties for a total of 5,116 annotations.

[FrenchMedMCQA](https://aclanthology.org/2022.louhi-1.5.pdf) is a publicly available Multiple-Choice Question Answering (MCQA) dataset in French for medical domain. It contains 3,105 questions coming from real exams of the French medical specialization diploma in pharmacy, integrating single and multiple answers.

[Mantra-GSC](https://doi.org/10.1093/jamia/ocv037) is a multilingual corpus annotated for biomedical named-entity recognition. It handles 5 languages (Spanish, French, German, Dutch and English) but in our case we are focusing only on the French subset: the toolkit runs the other ones under the name of the task followed by the language, `mantragsc-ner_emea@de` ([docs/corpus.md](./docs/corpus.md#other-languages)). The corpus is obtained from three sources which have been partitioned to be evaluated separately since two annotation schemas are used: Medline (11 classes), EMEA and Patents (10 classes).

[CLISTER](https://aclanthology.org/2022.jeptalnrecital-taln.28.pdf) is a French clinical Semantic Textual Similarity (STS) corpus of 1,000 sentence pairs manually annotated by multiple annotators according to their similarity scores ranging from 0 to 5 and averaged together, giving a floating point number.

[DEFT-2019](https://aclanthology.org/2019.jeptalnrecital-deft.1/) is a corpus annotated for named-entity recognition proposed in the 2019 edition of the French Text Mining Challenge. This corpus is made of 717 clinical cases taken from the CAS corpus. The corpus is annotated with 4 entities: age, genre, issue and origine.

[DEFT-2020](https://aclanthology.org/2020.jeptalnrecital-deft.1.pdf) The 2020 edition of the French Text Mining Challenge proposed two tasks about textual similarity and one information extraction task. The first task aims at identifying the degree of similarity between pairs of sentences, from 0 (the less similar) to 5 (the most similar). The second task consists in identifying the closest sentence from a source sentence among three given sentences. Both tasks rely on a corpus from the general and health domains.

[DEFT-2021](https://aclanthology.org/2021.jeptalnrecital-deft.1/) is a subset of 275 clinical cases taken from DEFT-2019, annotated on two tasks: (i) named-entity recognition and (ii) multi-label classification. The first task is a fine-grained information extraction task over 13 types of entities. The second task aims at identifying patient's clinical profile on the basis of the diseases, signs or symptoms mentioned in the clinical cases: the corpus is annotated with 23 axes derived from Chapter C of Medical Subject Headings (MeSH).

[DiaMED](https://huggingface.co/datasets/DrBenchmark/DiaMED) is a corpus of 739 clinical cases collected from an open-access journal (The Pan African Medical Journal) and manually annotated into the 22 chapters of the International Classification of Diseases, 10th Revision (ICD-10). These chapters give a general description of the type of disease or injury (infectious diseases, neoplasms, diseases of the nervous system, ...).

[PxCorpus](https://zenodo.org/record/6524162) is the first open-sourced corpus of spoken language understanding on medical drug prescriptions. It contains 4 hours of transcribed and annotated dialogues of drug prescriptions in French acquired through an experiment with 55 experts and non-experts participants. In total, the dataset includes 1,981 recordings of 55 participants (38% non-experts, 25% doctors, 36% medical practitioners), manually transcribed and semantically annotated. The first task is a named entity recognition task where each word of a sequence is classified into one of the 38 classes and formatted at the IOB2 format. The second one consists of classifying the textual utterances into one of 4 intent classes (medical prescription, replace, negate or none).

[MediQAl](https://huggingface.co/datasets/ANR-MALADES/MediQAl) is a French medical question answering dataset of 32,603 questions taken from French medical examinations, in 41 medical subjects. Each question is labelled as a question of understanding or of reasoning, and about four questions in ten are asked about a clinical case. The benchmark has its two multiple-choice tasks, whose questions give five answers: 17,017 questions with one right answer (MCQU) and 10,617 questions with several right answers (MCQM). Its open questions are not a task of the benchmark.

[MedExpQA](https://huggingface.co/datasets/HiTZ/MedExpQA) is a multilingual benchmark for medical question answering, made of the commented examinations of the Spanish medical residency (MIR), in English, French, Italian and Spanish: each question comes with the explanation that medical doctors wrote of its right answer. The benchmark has the 622 questions of its French part, which have four or five answers and one right answer.

[PARHAF](https://huggingface.co/datasets/HealthDataHub/PARHAF) is an open corpus of clinical reports of fictional patients, written and reviewed by senior medical residents of twenty specialties in the PARTAGES project. What is published has 6,185 reports of 4,254 patients, and no test set: the benchmark splits it, by patient. The task is to find the specialty that a report was written in, among the twenty, from its text without its title.

[FRACCO](https://zenodo.org/records/17284817) (French Annotated Corpus for Clinical Oncology) is a corpus of 1,301 synthetic clinical cases of oncology, translated from the Spanish corpus CANTEMIST and annotated by hand with the entities of the International Classification of Diseases for Oncology (ICD-O-3). The task of the benchmark is the recognition of three of them, the morphology of a tumour, its site and its histological differentiation, in the 56,251 sentences of the cases, which the benchmark splits by document.

[FRASIMED](https://zenodo.org/records/8355629) is a corpus of 2,051 synthetic clinical cases in French, translated from two Spanish corpora whose annotations were projected on the French texts. The benchmark has its subset DISTEMIST-FR: the recognition of the mentions of diseases in the 12,363 sentences of 750 clinical cases, which the benchmark splits by document. The documents of its other subset, CANTEMIST-FR, are the ones of FRACCO.

[FrBMedQA](https://huggingface.co/datasets/abdellahennajari/FrBMedQA) is a French biomedical question answering dataset in the cloze style, made automatically from the biomedical articles of the French Wikipedia: an example is a passage and a sentence in which a biomedical entity is missing, and the answer is one of the entities of the example. The benchmark has the 19,841 distinct examples of the files that it reads, and a model gives the number of the right entity among the candidates.

## Corpora in other languages

The benchmark is in French. The catalogue of the corpora also has medical corpora in other languages, as PharmaCoNER in Spanish, with a recipe for each of them in the directory of its language, `recipes/es/pharmaconer/`. Their tasks are run as the ones of the benchmark, and are not part of it: `--tasks all` does not start them.

```bash
python -m drbenchmark.corpus.cli catalogue --languages es
python -m drbenchmark.train.cli --tasks pharmaconer-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

The page [docs/languages.md](./docs/languages.md) lists these corpora and their tasks, language by language.

## Documentation

[docs/](./docs/README.md) has a page for each part of the toolkit:

| Page                                     | What it is                                                                         |
|:-----------------------------------------|:-----------------------------------------------------------------------------------|
| [tutorial](./docs/tutorial.md)           | One task and one model, step by step, with what each command prints                |
| [corpus](./docs/corpus.md)               | The corpora: their format, their catalogue, the command that manages them, a corpus of your own |
| [languages](./docs/languages.md)         | The corpora that the catalogue has in other languages than French, and their tasks |
| [model](./docs/model.md)                 | The models: `models.yaml`, the copies, the models that the runs kept               |
| [decoders](./docs/decoders.md)           | The models that generate a text: their methods, the prompts, how an answer is read |
| [task](./docs/task.md)                   | What a task is: its script, its YAML file and its kind                             |
| [train](./docs/train.md)                 | The command that trains: the runs, their names and their results, the GPUs, SLURM  |
| [predict](./docs/predict.md)             | Predicting with a model that a run kept                                            |
| [metrics](./docs/metrics.md)             | The scores of each kind of task, and the command that scores predictions           |
| [tools](./docs/tools.md)                 | From the runs to the tables, the errors of a run, the analyses                     |
| [adding a task](./docs/adding_a_task.md) | A guide to add a task, from a template recipe                                      |
| [api](./docs/api.md)                     | The benchmark from Python                                                          |
| [migration](./docs/migration.md)         | Coming from the layout of the repository before the package `drbenchmark`          |

The benchmark is also used from Python:

```python
from drbenchmark import train, predict, load_corpus

run = train("cas-pos", "DrBERT-FS", epochs=2)
predict("cas-pos", "DrBERT-FS", ["Le patient présente une toux sèche."])
corpus = load_corpus("CAS", "pos")
```

## Tests

```bash
pip install pytest
# Everything: about thirty-five minutes on a laptop
pytest
# Only the fast checks, without any training: about four minutes
pytest -m "not e2e"
# Only the tests of a sub-package
pytest tests/corpus
```

- **The tests are laid out as the package**: `tests/corpus/`, `tests/model/`, `tests/task/`, `tests/train/`, `tests/predict/`, `tests/metrics/` and `tests/tools/` have the tests of the sub-package that has their name, `tests/recipes/` and `tests/docs/` the ones of the recipes and of the documentation.
- **They need neither the data nor a network access**: each task of the benchmark is run end to end with a tiny randomly initialised model on synthetic datasets that have the schema of the real ones (see [tests/](./tests/)). The scores that they produce are meaningless: the tests check that every recipe runs and writes the results that the tools expect.
- **The known bugs are kept as expected failures** (`xfail`): they are listed at the end of the output of `pytest`, and the test of a bug has to be unmarked once it is fixed.
- **GitHub Actions runs them** on every push to `master` and on every pull request (see [.github/workflows/tests.yml](./.github/workflows/tests.yml)): with the latest versions of the dependencies that `requirements.txt` allows, with the versions of `constraints.txt`, and with the lowest versions that it allows (the ones that `python tests/minimum_versions.py` prints). Each of them runs the suite in three jobs, which together run every test once: the fast checks, the end-to-end tests, and the end-to-end tests of the decoders, which are the longest file.
- **The code is checked by [flake8](https://flake8.pycqa.org)**, with the rules of [.flake8](./.flake8): `pip install flake8==7.5.0`, which is the version of the workflow, then `flake8` at the root of the repository.
- **To support a new major release of a dependency**, raise its bound in `requirements.txt`, check that the tests pass, then update `constraints.txt` (the command is given at the top of that file).

## Citing DrBenchmark

```bibtex
@inproceedings{labrak:hal-04470938,
  title = {{DrBenchmark: A Large Language Understanding Evaluation Benchmark for French Biomedical Domain}},
  author = {Labrak, Yanis and Bazoge, Adrien and El Khettari, Oumaima and Rouvier, Micka{\"e}l and Constant Dit Beaufils, Pac{\^o}me and Grabar, Natalia and Daille, B{\'e}atrice and Quiniou, Solen and Morin, Emmanuel and Gourraud, Pierre-antoine and Dufour, Richard},
  url = {https://hal.science/hal-04470938},
  booktitle = {{Fourteenth Language Resources and Evaluation Conference (LREC-COLING 2024)}},
  address = {Torino, Italy},
  organization = {{Nicoletta Calzolari and Min-Yen Kan}},
  year = {2024},
  month = May,
  keywords = {NLP evaluation ; Benchmarking ; Medical domain ; French language ; Transformers},
  pdf = {https://hal.science/hal-04470938/file/DrBenchmark.pdf},
  hal_id = {hal-04470938},
  hal_version = {v1},
}
```

## Citing DrBert

```bibtex
@misc{labrak2023drbert,
  title={DrBERT: A Robust Pre-trained Model in French for Biomedical and Clinical domains}, 
  author={Yanis Labrak and Adrien Bazoge and Richard Dufour and Mickael Rouvier and Emmanuel Morin and Béatrice Daille and Pierre-Antoine Gourraud},
  year={2023},
  eprint={2304.00958},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

<details>
  <summary>

## Citing datasets
</summary>

CAS:

```bibtex
@inproceedings{grabar:hal-01937096,
  TITLE = "{{CAS: French Corpus with Clinical Cases}}",
  AUTHOR = {Grabar, Natalia and Claveau, Vincent and Dalloux, Cl{\'e}ment},
  URL = {https://hal.archives-ouvertes.fr/hal-01937096},
  BOOKTITLE = {{Proceedings of the 9th International Workshop on Health Text Mining and Information Analysis (LOUHI)}},
  ADDRESS = {Brussels, Belgium},
  PAGES = {1--7},
  YEAR = {2018},
  MONTH = Oct,
  PDF = {https://hal.archives-ouvertes.fr/hal-01937096/file/corpus_Louhi_2018.pdf},
  HAL_ID = {hal-01937096},
  HAL_VERSION = {v1},
}
```

ESSAI:

```bibtex
@article{dalloux_claveau_grabar_oliveira_moro_gumiel_carvalho_2021,
  title="{Supervised learning for the detection of negation and of its scope in French and Brazilian Portuguese biomedical corpora}",
  volume={27},
  DOI={10.1017/S1351324920000352},
  number={2},
  journal={Natural Language Engineering},
  publisher={Cambridge University Press},
  author={Dalloux, Clément and Claveau, Vincent and Grabar, Natalia and Oliveira, Lucas Emanuel Silva and Moro, Claudia Maria Cabral and Gumiel, Yohan Bonescki and Carvalho, Deborah Ribeiro}, 
  year={2021},
  pages={181–201}
}
```

QUAERO:

```bibtex
@inproceedings{Nvol2014TheQF,
  title={The Quaero French Medical Corpus : A Ressource for Medical Entity Recognition and Normalization},
  author={Aur{\'e}lie N{\'e}v{\'e}ol and Cyril Grouin and J{\'e}r{\'e}my Leixa and Sophie Rosset and Pierre Zweigenbaum},
  year={2014}
}
```

E3C:

```bibtex
@article{Magnini2020TheEP,
  title={The E3C Project: Collection and Annotation of a Multilingual Corpus of Clinical Cases},
  author={Bernardo Magnini and Bego{\~n}a Altuna and Alberto Lavelli and Manuela Speranza and Roberto Zanoli},
  journal={Proceedings of the Seventh Italian Conference on Computational Linguistics CLiC-it 2020},
  year={2020}
}
```

MorFITT:

```bibtex
@inproceedings{labrak2023morfitt,
  title={MORFITT: A multi-label corpus of French scientific articles in the biomedical domain},
  author={Labrak, Yanis and Rouvier, Micka{\"e}l and Dufour, Richard},
  booktitle={30e Conf{\'e}rence sur le Traitement Automatique des Langues Naturelles (TALN) Atelier sur l'Analyse et la Recherche de Textes Scientifiques},
  year={2023}
}
```

FrenchMedMCQA:

```bibtex
@inproceedings{labrak:hal-03824241,
  title = {{FrenchMedMCQA: A French Multiple-Choice Question Answering Dataset for Medical domain}},
  author = {Labrak, Yanis and Bazoge, Adrien and Dufour, Richard and Daille, B{\'e}atrice and Gourraud, Pierre-Antoine and Morin, Emmanuel and Rouvier, Mickael},
  url = {https://hal.archives-ouvertes.fr/hal-03824241},
  booktitle = {{Proceedings of the 13th International Workshop on Health Text Mining and Information Analysis (LOUHI)}},
  address = {Abou Dhabi, United Arab Emirates},
  year = {2022},
  month = Dec,
  pdf = {https://hal.archives-ouvertes.fr/hal-03824241/file/LOUHI_2022___QA-3.pdf},
  hal_id = {hal-03824241},
  hal_version = {v1},
}
```

Mantra-GSC:

```bibtex
@article{10.1093/jamia/ocv037,
  author = {Kors, Jan A and Clematide, Simon and Akhondi, Saber A and van Mulligen, Erik M and Rebholz-Schuhmann, Dietrich},
  title = "{A multilingual gold-standard corpus for biomedical concept recognition: the Mantra GSC}",
  journal = {Journal of the American Medical Informatics Association},
  volume = {22},
  number = {5},
  pages = {948-956},
  year = {2015},
  month = {05},
  abstract = "{Objective To create a multilingual gold-standard corpus for biomedical concept recognition.Materials and methods We selected text units from different parallel corpora (Medline abstract titles, drug labels, biomedical patent claims) in English, French, German, Spanish, and Dutch. Three annotators per language independently annotated the biomedical concepts, based on a subset of the Unified Medical Language System and covering a wide range of semantic groups. To reduce the annotation workload, automatically generated preannotations were provided. Individual annotations were automatically harmonized and then adjudicated, and cross-language consistency checks were carried out to arrive at the final annotations.Results The number of final annotations was 5530. Inter-annotator agreement scores indicate good agreement (median F-score 0.79), and are similar to those between individual annotators and the gold standard. The automatically generated harmonized annotation set for each language performed equally well as the best annotator for that language.Discussion The use of automatic preannotations, harmonized annotations, and parallel corpora helped to keep the manual annotation efforts manageable. The inter-annotator agreement scores provide a reference standard for gauging the performance of automatic annotation techniques.Conclusion To our knowledge, this is the first gold-standard corpus for biomedical concept recognition in languages other than English. Other distinguishing features are the wide variety of semantic groups that are being covered, and the diversity of text genres that were annotated.}",
  issn = {1067-5027},
  doi = {10.1093/jamia/ocv037},
  url = {https://doi.org/10.1093/jamia/ocv037},
  eprint = {https://academic.oup.com/jamia/article-pdf/22/5/948/34146393/ocv037.pdf},
}
```

CLISTER:

```bibtex
@inproceedings{hiebel-etal-2022-clister-corpus,
  title = "{CLISTER} : A Corpus for Semantic Textual Similarity in {F}rench Clinical Narratives",
  author = {Hiebel, Nicolas  and Ferret, Olivier and Fort, Kar{\"e}n and N{\'e}v{\'e}ol, Aur{\'e}lie},
  booktitle = "Proceedings of the Thirteenth Language Resources and Evaluation Conference",
  month = jun,
  year = "2022",
  address = "Marseille, France",
  publisher = "European Language Resources Association",
  url = "https://aclanthology.org/2022.lrec-1.459",
  pages = "4306--4315",
  abstract = "Modern Natural Language Processing relies on the availability of annotated corpora for training and evaluating models. Such resources are scarce, especially for specialized domains in languages other than English. In particular, there are very few resources for semantic similarity in the clinical domain in French. This can be useful for many biomedical natural language processing applications, including text generation. We introduce a definition of similarity that is guided by clinical facts and apply it to the development of a new French corpus of 1,000 sentence pairs manually annotated according to similarity scores. This new sentence similarity corpus is made freely available to the community. We further evaluate the corpus through experiments of automatic similarity measurement. We show that a model of sentence embeddings can capture similarity with state-of-the-art performance on the DEFT STS shared task evaluation data set (Spearman=0.8343). We also show that the corpus is complementary to DEFT STS.",
}
```

DEFT-2019:

```bibtex
@inproceedings{Grabar-Grouin-Hamon-Claveau:DEFT:2019,
  author = "Grabar, Natalia and Grouin, Cyril and Hamon, Thierry and Claveau, Vincent",
  title = "Recherche et extraction d'information dans des cas cliniques. Pr\'esentation de la campagne d'\'evaluation DEFT 2019",
  booktitle = "Actes de la Conf\'erence sur le Traitement Automatique des Langues Naturelles (TALN)  PFIA 2019. D\'efi Fouille de Textes (atelier TALN-RECITAL)",
  month = "7",
  year = "2019",
  address = "Toulouse, France",
  publisher = "Association pour le Traitement Automatique des Langues",
  pages = "7-16",
  note = "Information Retrieval and Information Extraction from Clinical Cases",
  abstract = "Cet article pr\'esente la campagne d'\'evaluation DEFT 2019 sur l'analyse de textes cliniques r\'edig\'es en fran\c{c}ais. Le corpus se compose de cas cliniques publi\'es et discut\'es dans des articles scientifiques, et index\'es par des mots-cl\'es. Nous proposons trois t\^aches ind\'ependantes : l'indexation des cas cliniques et discussions, \'evalu\'ee prioritairement par la MAP (mean average precision), l'appariement entre cas cliniques et discussions, \'evalu\'e au moyen d'une pr\'ecision, et l'extraction d'information parmi quatre cat\'egories (\^age, genre, origine de la consultation, issue), \'evalu\'ee en termes de rappel, pr\'ecision et F-mesure. Nous pr\'esentons les r\'esultats obtenus par les participants sur chaque t\^ache.",
  keywords = "Cas clinique, fouille de texte, extraction d'information, recherche d'information,  \'evaluation.",
  url = "http://talnarchives.atala.org/ateliers/2019/DEFT/1.pdf"
}
```

DEFT-2020:

```bibtex
@inproceedings{cardon-etal-2020-presentation,
  title = "Pr{\'e}sentation de la campagne d{'}{\'e}valuation {DEFT} 2020 : similarit{\'e} textuelle en domaine ouvert et extraction d{'}information pr{\'e}cise dans des cas cliniques (Presentation of the {DEFT} 2020 Challenge : open domain textual similarity and precise information extraction from clinical cases )",
  author = "Cardon, R{\'e}mi  and Grabar, Natalia and Grouin, Cyril and Hamon, Thierry",
  booktitle = "Actes de la 6e conf{\'e}rence conjointe Journ{\'e}es d'{\'E}tudes sur la Parole (JEP, 33e {\'e}dition), Traitement Automatique des Langues Naturelles (TALN, 27e {\'e}dition), Rencontre des {\'E}tudiants Chercheurs en Informatique pour le Traitement Automatique des Langues (R{\'E}CITAL, 22e {\'e}dition). Atelier D{\'E}fi Fouille de Textes",
  month = "6",
  year = "2020",
  address = "Nancy, France",
  publisher = "ATALA et AFCP",
  url = "https://aclanthology.org/2020.jeptalnrecital-deft.1",
  pages = "1--13",
  abstract = "L{'}{\'e}dition 2020 du d{\'e}fi fouille de texte (DEFT) a propos{\'e} deux t{\^a}ches autour de la similarit{\'e} textuelle et une t{\^a}che d{'}extraction d{'}information. La premi{\`e}re t{\^a}che vise {\`a} identifier le degr{\'e} de similarit{\'e} entre paires de phrases sur une {\'e}chelle de 0 (le moins similaire) {\`a} 5 (le plus similaire). Les r{\'e}sultats varient de 0,65 {\`a} 0,82 d{'}EDRM. La deuxi{\`e}me t{\^a}che consiste {\`a} d{\'e}terminer la phrase la plus proche d{'}une phrase source parmi trois phrases cibles fournies, avec des r{\'e}sultats tr{\`e}s {\'e}lev{\'e}s, variant de 0,94 {\`a} 0,99 de pr{\'e}cision. Ces deux t{\^a}ches reposent sur un corpus du domaine g{\'e}n{\'e}ral et de sant{\'e}. La troisi{\`e}me t{\^a}che propose d{'}extraire dix cat{\'e}gories d{'}informations du domaine m{\'e}dical depuis le corpus de cas cliniques de DEFT 2019. Les r{\'e}sultats varient de 0,07 {\`a} 0,66 de F-mesure globale pour la sous-t{\^a}che des pathologies et signes ou sympt{\^o}mes, et de 0,14 {\`a} 0,76 pour la sous-t{\^a}che sur huit cat{\'e}gories m{\'e}dicales. Les m{\'e}thodes utilis{\'e}es reposent sur des CRF et des r{\'e}seaux de neurones.",
  language = "French",
}
```

DEFT-2021:

```bibtex
@inproceedings{grouin-etal-2021-classification,
  title = "Classification de cas cliniques et {\'e}valuation automatique de r{\'e}ponses d{'}{\'e}tudiants : pr{\'e}sentation de la campagne {DEFT} 2021 (Clinical cases classification and automatic evaluation of student answers : Presentation of the {DEFT} 2021 Challenge)",
  author = "Grouin, Cyril and Grabar, Natalia  and Illouz, Gabriel",
  booktitle = "Actes de la 28e Conf{\'e}rence sur le Traitement Automatique des Langues Naturelles. Atelier D{\'E}fi Fouille de Textes (DEFT)",
  month = "6",
  year = "2021",
  address = "Lille, France",
  publisher = "ATALA",
  url = "https://aclanthology.org/2021.jeptalnrecital-deft.1",
  pages = "1--13",
  abstract = "Le d{\'e}fi fouille de textes (DEFT) est une campagne d{'}{\'e}valuation annuelle francophone. Nous pr{\'e}sentons les corpus et baselines {\'e}labor{\'e}es pour trois t{\^a}ches : (i) identifier le profil clinique de patients d{\'e}crits dans des cas cliniques, (ii) {\'e}valuer automatiquement les r{\'e}ponses d{'}{\'e}tudiants sur des questionnaires en ligne (Moodle) {\`a} partir de la correction de l{'}enseignant, et (iii) poursuivre une {\'e}valuation de r{\'e}ponses d{'}{\'e}tudiants {\`a} partir de r{\'e}ponses d{\'e}j{\`a} {\'e}valu{\'e}es par l{'}enseignant. Les r{\'e}sultats varient de 0,394 {\`a} 0,814 de F-mesure sur la premi{\`e}re t{\^a}che (7 {\'e}quipes), de 0,448 {\`a} 0,682 de pr{\'e}cision sur la deuxi{\`e}me (3 {\'e}quipes), et de 0,133 {\`a} 0,510 de pr{\'e}cision sur la derni{\`e}re (3 {\'e}quipes).",
  language = "French",
}
```

DiaMED:

```bibtex
@inproceedings{labrak:hal-04470938,
  title = {{DrBenchmark: A Large Language Understanding Evaluation Benchmark for French Biomedical Domain}},
  author = {Labrak, Yanis and Bazoge, Adrien and El Khettari, Oumaima and Rouvier, Micka{\"e}l and Constant Dit Beaufils, Pac{\^o}me and Grabar, Natalia and Daille, B{\'e}atrice and Quiniou, Solen and Morin, Emmanuel and Gourraud, Pierre-antoine and Dufour, Richard},
  url = {https://hal.science/hal-04470938},
  booktitle = {{Fourteenth Language Resources and Evaluation Conference (LREC-COLING 2024)}},
  address = {Torino, Italy},
  organization = {{Nicoletta Calzolari and Min-Yen Kan}},
  year = {2024},
  month = May,
  keywords = {NLP evaluation ; Benchmarking ; Medical domain ; French language ; Transformers},
  pdf = {https://hal.science/hal-04470938/file/DrBenchmark.pdf},
  hal_id = {hal-04470938},
  hal_version = {v1},
}
```

PxCorpus:

```bibtex
@InProceedings{Kocabiyikoglu2022,
  author = "Alican Kocabiyikoglu and Fran{\c c}ois Portet and Prudence Gibert and Hervé Blanchon and Jean-Marc Babouchkine and Gaëtan Gavazzi",
  title = "A Spoken Drug Prescription Dataset in French for Spoken Language Understanding",
  booktitle = "13th Language Resources and Evaluation Conference (LREC 2022)",
  year = "2022",
  location = "Marseille, France"
}
```

MediQAl:

```bibtex
@article{bazoge2026mediqal,
  title={MediQAl: A French Medical Question Answering Dataset for Knowledge and Reasoning Evaluation},
  author={Bazoge, Adrien},
  journal={Scientific Data},
  year={2026},
  publisher={Nature Publishing Group UK London}
}
```

MedExpQA:

```bibtex
@article{ALONSO2024102938,
  title = {MedExpQA: Multilingual benchmarking of Large Language Models for Medical Question Answering},
  journal = {Artificial Intelligence in Medicine},
  pages = {102938},
  year = {2024},
  issn = {0933-3657},
  doi = {https://doi.org/10.1016/j.artmed.2024.102938},
  url = {https://www.sciencedirect.com/science/article/pii/S0933365724001805},
  author = {Iñigo Alonso and Maite Oronoz and Rodrigo Agerri},
}
```

PARHAF:

```bibtex
@misc{tannier2026parhaf,
  title={PARHAF, a human-authored corpus of clinical reports for fictitious patients in French},
  author={Xavier Tannier and Salam Abbara and R{\'e}mi Flicoteaux and Youness Khalil and Aur{\'e}lie N{\'e}v{\'e}ol and Pierre Zweigenbaum and Emmanuel Bacry},
  year={2026},
  eprint={2603.20494},
  archivePrefix={arXiv}
}
```

FRACCO:

```bibtex
@dataset{pignat2025fracco,
  title={FRACCO dataset - ICD-O standardised annotation for French oncology NLP},
  author={Pignat, Johann and Vucetic, Milena and Gaudet-Blavignac, Christophe and Zaghir, Jamil and Stettler, Amandine and Amrein, Fanny and Bonjour, Jonatan and Goldman, Jean-Philippe and Lovis, Christian and Michielin, Olivier and Bjelogrlic, Mina},
  year={2025},
  publisher={Zenodo},
  doi={10.5281/zenodo.17284817}
}
```

FRASIMED:

```bibtex
@misc{zaghir2023frasimed,
  title={FRASIMED: a Clinical French Annotated Resource Produced through Crosslingual BERT-Based Annotation Projection},
  author={Jamil Zaghir and Mina Bjelogrlic and Jean-Philippe Goldman and Souka{\"i}na Aananou and Christophe Gaudet-Blavignac and Christian Lovis},
  year={2023},
  eprint={2309.10770},
  archivePrefix={arXiv}
}
```

FrBMedQA:

```bibtex
@article{kaddari2022frbmedqa,
  title={FrBMedQA: the first French biomedical question answering dataset},
  author={Kaddari, Zakaria and Bouchentouf, Toumi},
  journal={IAES International Journal of Artificial Intelligence},
  volume={11},
  number={4},
  pages={1588--1595},
  year={2022},
  doi={10.11591/ijai.v11.i4.pp1588-1595}
}
```

</details>

## Acknowledgments

This work was performed using HPC resources from GENCI-IDRIS (Grant 2022-AD011013061R1 and 2022-AD011013715) and from CCIPL (Centre de Calcul Intensif des Pays de la Loire). This work was financially supported by ANR AIBy4 (ANR-20-THIA-0011) and Zenidoc.
