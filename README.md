<p align="center">
  <img src="./assets/logo.svg" alt="drawing" width="250"/>
</p>

# DrBenchmark: A Large Language Understanding Evaluation Benchmark for French Biomedical Domain

## Abstract

The biomedical domain has sparked a significant interest in the field of Natural Language Processing (NLP), which has seen substantial advancements with pre-trained language models (PLMs). However, comparing these models has proven challenging due to variations in evaluation protocols across different models. A fair solution is to aggregate diverse downstream tasks into a benchmark, allowing for the assessment of intrinsic PLMs qualities from various perspectives. Although still limited to few languages, this initiative has been undertaken in the biomedical field, notably English and Chinese. This limitation hampers the evaluation of the latest French biomedical models, as they are either assessed on a minimal number of tasks with non-standardized protocols or evaluated using general downstream tasks. To bridge this research gap and account for the unique sensitivities of French, we present the first-ever publicly available French biomedical language understanding benchmark called DrBenchmark. It encompasses 20 diversified tasks, including named-entity recognition, part-of-speech tagging, question-answering, semantic textual similarity, and classification. We evaluate 8 state-of-the-art pre-trained masked language models (MLMs) on general and biomedical-specific data, as well as English specific MLMs to assess their cross-lingual capabilities. Our experiments reveal that no single model excels across all tasks, while generalist models are sometimes still competitive.

## Running the benchmark

```bash
git clone https://github.com/DrBenchmark/DrBenchmark
cd DrBenchmark
conda create -n DrBenchmark python pip
conda activate DrBenchmark
pip install -r requirements.txt
# if a GLIBC/CMake error occurs try `pip install -r requirements.txt "pyarrow<20" "safetensors<0.7"`

# Run the benchmark for a specific task and model
python -m drbenchmark.train.cli --tasks frenchmedmcqa-mcqa --models Dr-BERT/DrBERT-7GB --nb-run 1
# or to run all tasks for all models in ./models.yaml
python -m drbenchmark.train.cli --tasks all --nb-run 4
```

**New to the benchmark?** [docs/tutorial.md](./docs/tutorial.md) goes through one task step by step, with what each command prints: it trains a model, collects the scores of its runs and tests the model on a sentence.

**Note**: With conda, `conda env create -f environment.yml` creates the `DrBenchmark` environment and installs the dependencies of `requirements.txt` in it: it does what the two commands above do.

**Note**: The access to **DEFT-2019** data is restricted. Once data is acquired, `python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory of its files>` saves the corpus where the runs read it (see [its README](./recipes/deft2019/README.md) for the expected layout).

**Note**: `offline` is set to `True` by default in `./config.yaml`: nothing is downloaded, and the corpora and the models have to be saved first, with `python -m drbenchmark.corpus.cli download` and `python -m drbenchmark.model.cli download`, in `corpora/` and `models/pretrained/`. The second one saves the models of `models.yaml`, or the ones that are given, e.g. `python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB`. This is the mode to use on an **offline machine / cluster**. With `offline` set to `False` in `./config.yaml`, or `--offline false` given to the command that trains, a corpus that is not saved yet is downloaded from the HuggingFace Hub and saved, and a model that has no copy is read from the Hub. A run is the same one in both modes: it has the same name, and is not computed twice.

**Note**: `requirements.txt` bounds each dependency below the next major release after the one the tests were run with, and the tests are also run with the lowest versions it allows. To install exactly the versions of a tested environment, which are listed in `constraints.txt`, use `pip install -r requirements.txt -c constraints.txt` (Python >= 3.12 is needed).

**Note**: The commands of the package `drbenchmark` are run with `python -m`, from the root of the repository. Once the package is installed (`pip install -e .`, from the root of the repository), they can be run from any directory: they find the files of the repository from the location of the package. A relative path given on their command line, such as the one of a local model, is relative to the current directory. The launchers of the recipes find their files from their own location.

**Note**: The commands are run by the Python of the environment that has the libraries of `requirements.txt`. In a terminal where this environment is not activated, `python` is another one: a command then says which library is not installed, and for which Python. Activate the environment (`conda activate DrBenchmark`) and run the command again.

**Note**: `python -m drbenchmark.train.cli` starts the Python script of each task itself, with the Python that runs it: it needs neither bash nor the launchers of the recipes (`run*.sh`), which are shortcuts for a shell. Bash is only needed by these launchers and by the jobs for SLURM. The benchmark has not been tested on Windows.

**Note**: The command gives each run its seed: 0 for the first run of a task for a model, 1 for the second one, and so on (`--seed` gives another seed to the first run). A run whose results already are in `runs/<task>/` is not computed again: the same command resumes a benchmark that was interrupted, and `--nb-run 4` after `--nb-run 2` only computes the two runs that are missing. Such a run is skipped at once: its script stops before it loads the libraries that train. Its last message says how many runs were computed, were already computed and failed. A launcher that is not given a seed draws one: the command does not take such a run for one of its own.

**Note**: The command accepts the options of the recipes and gives them to every run, e.g. `python -m drbenchmark.train.cli --tasks cas-pos --offline false --epochs 1 --train_ratio 0.25`. They are listed by `python -m drbenchmark.train.cli --help`. A run with other hyper-parameters is another run, with its own results. `--offline` and `--keep_model` do not make another run: they say whether the network is used and what is kept, not what is computed.

The tasks, their names and the way to run each of them separately are described in [recipes/README.md](./recipes/README.md).

More information on managing environments with Anaconda can be found in [the conda cheat sheet](https://docs.conda.io/projects/conda/en/4.6.0/_downloads/52a95608c49671267e40c689e0bc00ca/conda-cheatsheet.pdf).

### What the runs are computed on

| Option                          | What it does                                                                                                         |
|:--------------------------------|:---------------------------------------------------------------------------------------------------------------------|
| nothing                         | One run after the other, each on one GPU: the first one that is visible, even on a machine that has several. Without a GPU, the one of a Mac, or the CPU |
| `--devices cpu`                 | One run after the other, on the CPU, whatever the machine has                                                         |
| `--devices N`                   | N runs at the same time, each on one of N GPUs. What each run prints is written in a file of `logs/`                  |
| `--devices N --strategy ddp`    | One run after the other, each trained on N GPUs that share each batch (DistributedDataParallel)                       |
| `--slurm <profile>`             | Nothing is computed: a job array for SLURM is written, with one job for each run that is not computed yet             |

- **One GPU for a run, unless it is asked otherwise.** Without this, a machine with several GPUs gives all of them to a run, and each of them reads a batch: the run does not train with the batch size of its task any more.
- **A shared training keeps the batch size of the task.** With `--strategy ddp`, N processes train a run together, and each of them reads `batch_size / N` examples: the weights are updated as often as on one GPU. The processes only train: the run then evaluates the model that they kept on the test set and writes its results, alone. The training of a decoder is shared in the same way (`full_finetuning`, `lora`, `dora`). `DRBENCHMARK_DISTRIBUTED_ON_CPU=1`, in the environment, makes the processes share the CPU, to try it on a machine without GPUs.
- **A run is the same one on every machine**: what it is computed on is not part of its name. Its results say what it was trained on (`hardware`: the device, its GPUs and the number of processes), and `collect-and-average-scores` says when the runs that it averages were not trained on the same hardware.

### Running with SLURM

`--slurm <profile>` writes a job array instead of doing the runs: one job for each run that is asked for and whose results do not exist yet. It is printed, or given to `sbatch` with `--submit`:

```bash
python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm default > jobs.sh    # look at it, then: sbatch jobs.sh
python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm default --submit
```

- A job is the command for one run, `python -m drbenchmark.train.cli --tasks <task> --models <model> --nb-run 1 --seed <seed>`, with the options of the recipes that were given. It goes to the repository first: the job array can be submitted from any directory, and SLURM writes the logs of the jobs in `logs/`.
- As a run whose results exist has no job, the same command, once the jobs are done, only writes the jobs of the runs that failed or were not done.
- A profile is a YAML file of [slurm/](./slurm/), named after its cluster: what each job asks SLURM for (`options`, the `#SBATCH` lines), how many jobs run at the same time (`max_running_jobs`), and what a job runs before the command (`setup`: the modules to load, the environment to activate). Copy [slurm/default.yaml](./slurm/default.yaml) to make the one of your cluster.
- With `--devices N --strategy ddp`, each job trains its run on N GPUs: the profile has to ask for them (`gpus-per-node: N`).

### Running with SLURM on Jean-Zay

1. Find your account identifier with `idr_compuse` command
2. Edit [slurm/jean-zay.yaml](./slurm/jean-zay.yaml) to replace `<ACCOUNT>` by your account identifier
3. Run `python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm jean-zay --submit`

### Documentation

[docs/](./docs/README.md) has a page for each part of the toolkit: the [corpora](./docs/corpus.md), the [models](./docs/model.md), the [tasks](./docs/task.md), the [training](./docs/train.md), the [predictions](./docs/predict.md), the [metrics](./docs/metrics.md) and the [tools](./docs/tools.md). [docs/decoders.md](./docs/decoders.md) is for the models that generate a text, as the large language models: a run asks one the prompt of its task for each example, as it is, after a few examples, or once it is trained to write the answers of the training set (LoRA). Every task of the benchmark has a prompt. [docs/migration.md](./docs/migration.md) is for a repository that was used before the package `drbenchmark`: it says where everything went, and how to keep the runs that were computed.

The benchmark is also used from Python ([docs/api.md](./docs/api.md)):

```python
from drbenchmark import train, predict, load_corpus

run = train("cas-pos", "DrBERT-FS", epochs=2)
predict("cas-pos", "DrBERT-FS", ["Le patient présente une toux sèche."])
corpus = load_corpus("CAS", "pos")
```

## Evaluate other models

1. Open the `./models.yaml` file.
2. Add a line for each model you wish to evaluate, in the part of its architecture: a short name, then the name of its repository on the HuggingFace Hub, or the path of its directory (_prefer absolute file path_). The file has a part for the encoders, `encoders:`, which are BERT and the models that were built after it, and a part for the decoders, `decoders:`, which are the models that generate a text: a run fine-tunes an encoder, and asks a decoder the prompt of its task, with or without a training ([docs/decoders.md](./docs/decoders.md)). The lines that start with `#` are ignored.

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

`models.yaml` also has sixteen models that were added since the paper, as ModernBERT, EuroBERT and French or biomedical models that were built from them: [docs/model.md](./docs/model.md#the-models-of-the-file) lists them, with what they need.

The short name of a model is its name in the tables and the figures. It also names the model on a command line, whatever its case: `--models drbert-fs` is `--models Dr-BERT/DrBERT-7GB`. The results of a run have the name of its model, not its short name: renaming a model in the file renames no run.

`python -m drbenchmark.model.cli` manages the models: `list` shows the ones of the file and the copies that are saved, `download` saves copies for a machine without network access, which are the files that the HuggingFace Hub has for a model at one commit, `info`, `verify` and `remove` print, check and remove a copy. It also manages the models that the runs kept (`list --fine-tuned`, `remove --fine-tuned`), and sends one to the HuggingFace Hub (`publish`).

## Add a task

A task is a Python script and a YAML file in a recipe, with a line in the table of the tasks, `drbenchmark/task/registry.py`. [docs/adding_a_task.md](./docs/adding_a_task.md) is a guide to add one, from the template recipe [recipes/template/](./recipes/template/): its data, its script, its tests and its place in the tables.

## Using a trained model

Each run keeps its best model in `models/fine_tuned/<task>/`. `python -m drbenchmark.predict.cli` predicts with it on your own data: a sentence, a file or an annotated corpus.

```bash
# The runs, their scores and the models that they kept
python -m drbenchmark.predict.cli --list
# The labels of the words of a sentence
python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB "Le patient présente une toux sèche."
# Without a sentence, they are asked for until an empty line
python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB
# The sentences of a file, one per line
python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB --input sentences.txt --output labels.conll
# An annotated corpus: the scores of the task, as a run computes them on its test set
python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB --evaluate corpus.conll
```

**Which model**: `--task` is a name of `python -m drbenchmark.train.cli --help` and `--model` the model that was fine-tuned, as it was given to train it. When several runs kept their model, the one with the best score on the validation set is taken (`--seed` takes another one); the runs on a part of the training set (`--train_ratio`) are not taken, nor the ones that were given a number of examples (`--max_train_samples`, `--max_val_samples`, `--max_test_samples`). `python -m drbenchmark.predict.cli --list` shows, for each run, its score on the validation set, its scores on the test set, whether its model is there and which one is taken. `--model-dir` gives the directory of a kept model instead, wherever it is.

**What the model reads** is built by the script of the task, by the code that built it when the model was trained: the stop words of DiaMED are removed, the question and the five answers of FrenchMedMCQA are joined, and so on. A task that reads several texts is given them in their order, which the command says when their number is wrong: two sentences for CLISTER, a question and its five answers for FrenchMedMCQA.

**What is shown**: a sentence with the labels of its words, `word/LABEL`, or `[several words]/LABEL` for an entity of several words; the name of a class; the names of the labels of a multi-label task; a similarity score; the letters of the answers of FrenchMedMCQA. For instance, the same sentence for `cas-pos` and for `quaero-ner_medline`, by two models fine-tuned from `Dr-BERT/DrBERT-7GB`:

```plain
Une/DET:ART femme/NOM de/PRP 44/NUM ans/NOM était/VER:impf hospitalisée/VER:pper pour/PRP une/DET:ART toux/NOM sèche/ADJ ./SENT
Une [femme de 44 ans]/LIVB était hospitalisée pour une [toux sèche]/DISO .
```

**Words**: for the tasks that read the words of a sentence, the sentence is split as most datasets of the benchmark are: the punctuation is apart, and `l'examen` gives `l'` and `examen`. With `--words`, the sentence is only split at its spaces: its words are given as they are.

**Files**: `--input` reads the examples to predict and `--evaluate` annotated examples, in one of these forms (`--format` says which one when the name of the file does not):

| Form                              | Tasks                                 | Content                                                                                                                                       |
|:----------------------------------|:--------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------|
| Text file                         | all, without annotation               | One example per line. A tabulation between the texts of a task that reads several                                                             |
| CoNLL file (`.conll`)             | the ones that label words (POS, NER)  | One word per line, an empty line after each sentence. With `--evaluate`, the label of a word at the end of its line                           |
| CSV or TSV file (`.csv`, `.tsv`)  | the other ones                        | A first line that names the columns: the ones of the dataset of the task. With `--evaluate`, the column of the answer: the name of the class, the names of the labels separated by `\|`, the score, or the letters of the right answers |
| Directory                         | all                                   | A corpus that is saved, `corpora/<corpus>/<subset>/`, or a dataset saved by `datasets` (`save_to_disk`), with the columns of the dataset of the task. `--split` chooses its split (`test` by default) |

The predictions of `--input` are written on the standard output, or in the file of `--output`: in the CoNLL format for the tasks that label words (the word, then its label), in CSV for the other ones (the columns that were read, then `prediction`). `--evaluate` prints the scores of the task: the ones a run computes on its test set, for the whole corpus then for each class. With `--output`, it also writes its predictions, next to what was expected.

**Predictions of another system**: `python -m drbenchmark.metrics.cli --task cas-pos --predictions predicted.conll --references annotated.conll` scores predictions that are in a file with the scores of a task, without any model: the two files are the ones that `--evaluate` reads and that `--output` writes. The scores of each kind of task, the ones of the table of the benchmark and the one that chooses the checkpoint of a run are in [drbenchmark/metrics/registry.py](./drbenchmark/metrics/registry.py).

**Which models are kept**: a model of the size of BERT base takes about 440 MB, and every run keeps one.

- `--keep_model false`, given to the command that trains or to a launcher, does not keep the model of a run: only its results stay. It is the same run, with the same name: to get its model later, remove its results file and run it again.
- `python -m drbenchmark.model.cli remove --fine-tuned` lists the kept models that are not taken to predict (for each task and each fine-tuned model, all but the one of the best run), and removes them with `--yes`. `python -m drbenchmark.model.cli list --fine-tuned` shows every kept model, with its size.

**What is kept with a model**: the names of its classes, in its `config.json`, a description for programs, `drbenchmark.json` (task, model that was fine-tuned, seed, hyper-parameters, scores, script that builds what the model reads), and the same as a model card, `README.md`. The directory is enough to predict (`--model-dir`), and can be published on the HuggingFace Hub as it is: `python -m drbenchmark.model.cli publish --task <task> --model <model> --repository <your name>/<name of the model>` shows what it would send, and sends it with `--yes`. Outside this repository a model is given the text as it is typed, without what the script of its task does to it (the stop words that DiaMED removes, the texts that other tasks join): `drbenchmark.predict` is what gives a model what it was trained on.

**Models kept before the command that predicts existed**: the ones of the tasks that label words, of the similarity tasks and of `frenchmedmcqa-mcqa` predict as the recent ones. The classification models were saved without the names of their classes: a class is shown as `LABEL_<number>`. A directory given with `--model-dir` needs its task (`--task`).

**In a notebook**: [notebooks/predict_demo.ipynb](./notebooks/predict_demo.ipynb) does the same with the functions of `drbenchmark.predict`: choose a task and a model, type a sentence, and see its entities highlighted (`pip install notebook`).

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
| FrenchMedMCQA - Task 1 |  2171 |        312 |  622 | Multiple-Choice Question Answering (MCQA)  | Hamming Score / EMR | [LINK](https://huggingface.co/datasets/DrBenchmark/FrenchMedMCQA) |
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
| MediQAl - MCQU         | 10113 |       2561 | 4343 | Multiple-Choice Question Answering (MCQA)  | Hamming Score / EMR | [LINK](https://huggingface.co/datasets/ANR-MALADES/MediQAl)       |
| MediQAl - MCQM         |  5767 |       1466 | 3384 | Multiple-Choice Question Answering (MCQA)  | Hamming Score / EMR | [LINK](https://huggingface.co/datasets/ANR-MALADES/MediQAl)       |
| MedExpQA               |   434 |         63 |  125 | Multiple-Choice Question Answering (MCQA)  | Hamming Score / EMR | [LINK](https://huggingface.co/datasets/HiTZ/MedExpQA)             |
| PARHAF                 |  4309 |        621 | 1255 | Multi-class Classification (CLS)           | F1                  | [LINK](https://huggingface.co/datasets/HealthDataHub/PARHAF)      |
| FRACCO                 | 39521 |       5556 | 11174 | Named Entity Recognition (NER)            | F1                  | [LINK](https://zenodo.org/records/17284817)                       |
| FRASIMED - DISTEMIST-FR |  8534 |       1227 | 2602 | Named Entity Recognition (NER)            | F1                  | [LINK](https://zenodo.org/records/8355629)                        |
| FrBMedQA               | 16310 |       1776 | 1755 | Multiple-Choice Question Answering (MCQA)  | Hamming Score / EMR | [LINK](https://huggingface.co/datasets/abdellahennajari/FrBMedQA) |

The tasks 2, 3 and 4 of CAS and ESSAI, and DEFT-2019, are additional tasks: they are not part of the 20 tasks evaluated in the DrBenchmark paper. Neither are the tasks of the corpora that were added since, which are read where their authors distribute them: MediQAl, MedExpQA, PARHAF, FRACCO, FRASIMED and FrBMedQA.

## Datasets

[CAS](http://natalia.grabar.free.fr/resources.php) is a corpus of 717 clinical cases, split into 3,790 sentences, annotated for four tasks: (i) part-of-speech tagging (31 tags), (ii) multi-class classification of the sentences according to whether they contain a negation, a speculation, both or none, and the detection of the scope of (iii) negations and (iv) speculations, both handled as named-entity recognition tasks.

[ESSAI](https://web.archive.org/web/20240506123112/http://clementdalloux.fr/?page_id=28) is a corpus of clinical trial protocols, split into 7,247 sentences, annotated for the same four tasks as CAS, with 35 part-of-speech tags.

[QUAERO](https://web.archive.org/web/20240624042319/https://quaerofrenchmed.limsi.fr/) The QUAERO French Medical Corpus introduces an extensive corpus of biomedical documents annotated at the entity and concept levels to provide NER and classification tasks. Three text genres are covered in the original corpus, comprising a total of 103,056 words; DrBenchmark uses two of them: drug leaflets from EMEA and titles from MEDLINE. Ten entity categories corresponding to UMLS Semantic Groups were annotated, using automatic pre-annotations validated by trained human annotators. Overall, a total of 26,409 entity annotations were mapped to 5,797 unique UMLS concepts. To simplify the evaluation process, nested entities are not kept: when several annotations overlap, only the longest one is used. The EMEA documents are also split into sentences, as some of them exceed the maximum input length of the models.

[E3C](https://github.com/hltfbk/E3C-Corpus) is a multilingual corpus of clinical narratives annotated for the named-entity recognition task.  It consists of two types of annotations: (i) clinical entities (e.g., pathologies), (ii) temporal information and factuality (e.g., events). It handles 5 languages (French, English, Italian, Spanish and Basque) but in our case, we are only interested by French.

[MorFITT](https://hal.science/hal-04125879) is the first multi-label corpus in French annotated in specialties in the medical field. It is composed of 3,624 abstracts of scientific articles from PubMed, annotated in 12 specialties for a total of 5,116 annotations.

[FrenchMedMCQA](https://aclanthology.org/2022.louhi-1.5.pdf) is a publicly available Multiple-Choice Question Answering (MCQA) dataset in French for medical domain. It contains 3,105 questions coming from real exams of the French medical specialization diploma in pharmacy, integrating single and multiple answers.

[Mantra-GSC](https://doi.org/10.1093/jamia/ocv037) is a multilingual corpus annotated for biomedical named-entity recognition. It handles 5 languages (Spanish, French, German, Dutch and English) but in our case we are focusing only on the French subset. The corpus is obtained from three sources which have been partitioned to be evaluated separately since two annotation schemas are used: Medline (11 classes), EMEA and Patents (10 classes).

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

## Tests

```bash
pip install pytest
# Everything: a few minutes on a laptop
pytest
# Only the fast checks, without any training: about one minute
pytest -m "not e2e"
# Only the tests of a sub-package
pytest tests/corpus
```

The tests are laid out as the package: `tests/corpus/`, `tests/model/`, `tests/task/`, `tests/train/`, `tests/predict/`, `tests/metrics/` and `tests/tools/` have the tests of the sub-package that has their name, `tests/recipes/` and `tests/docs/` the ones of the recipes and of the documentation.

The tests need neither the data nor a network access: each task of the benchmark is run end to end with a tiny randomly initialised model on synthetic datasets that have the schema of the real ones (see [tests/](./tests/)). The scores they produce are meaningless: the tests check that every recipe runs and writes the results expected by the tools.

The known bugs are kept as expected failures (`xfail`): they are listed at the end of the output of `pytest`, and the corresponding test has to be unmarked once a bug is fixed.

The tests are run by GitHub Actions on every push to `master` and on every pull request (see [.github/workflows/tests.yml](./.github/workflows/tests.yml)), with the latest versions of the dependencies allowed by `requirements.txt`, with the versions of `constraints.txt`, and with the lowest versions that `requirements.txt` allows (the ones that `python tests/minimum_versions.py` prints).

The code is also checked there by [flake8](https://flake8.pycqa.org), with the rules of [.flake8](./.flake8): `pip install flake8==7.5.0`, which is the version of the workflow, then `flake8` at the root of the repository.

To support a new major release of a dependency, raise its bound in `requirements.txt`, check that the tests pass, then update `constraints.txt` (the command is given at the top of that file).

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
