# Overview

The recipes of DrBenchmark are in [fr/](./fr/), the directory of the language of the benchmark, which is in French. The recipes of the corpora that the catalogue has in other languages are in the directory of their language, as [es/](./es/): see [Datasets in other languages](#datasets-in-other-languages). Each sub-directory of a language contains the recipe of one dataset:

- `README.md`: description of the dataset and of its tasks
- `scripts/`: fine-tuning and evaluation scripts. A script only states what is specific to its task: the code shared by the recipes is in the package [drbenchmark](../drbenchmark/), which each script finds from its own location
- `yaml/`: default hyper-parameters of each task
- `run*.sh`: one launcher per task, a shortcut for a shell that starts the script of the task with its YAML file
- `prompts/`: for the tasks that a decoder answers, what the model is asked for an example, in a file that has the name of the YAML file of the task: see [docs/decoders.md](../docs/decoders.md)

A recipe has nothing else. What the runs read and write is at the root of the repository, in the same directories for every task:

- `corpora/<corpus>/<subset>/`: the corpora, in one format whatever they come from, with a manifest
- `runs/<task>/`: results of the runs (one JSON file per run)
- `models/fine_tuned/<task>/`: best model of each run, in a directory that has the name of the run
- `models/pretrained/<organisation>/<model>/`: copies of the models that are fine-tuned, for a machine without network access

[fr/template/](./fr/template/) is not a recipe of the benchmark: it is the recipe that a new task is made from, next to the other ones, with the guide [docs/adding_a_task.md](../docs/adding_a_task.md).

## Datasets

| Dataset                              | Task                                                          | Task name               | Launcher (from its recipe)         |
|:-------------------------------------|:--------------------------------------------------------------|:------------------------|:-----------------------------------|
| [CAS](./fr/cas/)                     | Task 1 - Part-Of-Speech Tagging (POS)                         | `cas-pos`               | `./run_pos.sh <model>`             |
|                                      | Task 2 - Multi-class Classification (CLS)                     | `cas-cls`               | `./run_cls.sh <model>`             |
|                                      | Task 3 - Named Entity Recognition (NER), negation             | `cas-ner_neg`           | `./run_ner_neg.sh <model>`         |
|                                      | Task 4 - Named Entity Recognition (NER), speculation          | `cas-ner_spec`          | `./run_ner_spec.sh <model>`        |
| [ESSAI](./fr/essai/)                 | Task 1 - Part-Of-Speech Tagging (POS)                         | `essai-pos`             | `./run_pos.sh <model>`             |
|                                      | Task 2 - Multi-class Classification (CLS)                     | `essai-cls`             | `./run_cls.sh <model>`             |
|                                      | Task 3 - Named Entity Recognition (NER), negation             | `essai-ner_neg`         | `./run_ner_neg.sh <model>`         |
|                                      | Task 4 - Named Entity Recognition (NER), speculation          | `essai-ner_spec`        | `./run_ner_spec.sh <model>`        |
| [QUAERO](./fr/quaero/)               | Named Entity Recognition (NER), EMEA                          | `quaero-ner_emea`       | `./run_ner.sh <model> emea`        |
|                                      | Named Entity Recognition (NER), MEDLINE                       | `quaero-ner_medline`    | `./run_ner.sh <model> medline`     |
| [E3C](./fr/e3c/)                     | Task 1 - Named Entity Recognition (NER), clinical entities    | `e3c-ner_clinical`      | `./run_ner.sh <model> French_clinical` |
|                                      | Task 2 - Named Entity Recognition (NER), temporal information | `e3c-ner_temporal`      | `./run_ner.sh <model> French_temporal` |
| [MorFITT](./fr/morfitt/)             | Multi-label Classification (CLS)                              | `morfitt-cls`           | `./run_cls.sh <model>`             |
| [FrenchMedMCQA](./fr/frenchmedmcqa/) | Task 1 - Multiple-Choice Question Answering (MCQA), several answers | `frenchmedmcqa-mcqa`    | `./run_mcqa.sh <model>`            |
|                                      | Task 2 - Multi-class Classification (CLS)                     | `frenchmedmcqa-cls`     | `./run_cls.sh <model>`             |
| [MantraGSC](./fr/mantragsc/)         | Named Entity Recognition (NER), EMEA                          | `mantragsc-ner_emea`    | `./run_ner.sh <model> fr_emea`     |
|                                      | Named Entity Recognition (NER), MEDLINE                       | `mantragsc-ner_medline` | `./run_ner.sh <model> fr_medline`  |
|                                      | Named Entity Recognition (NER), Patents                       | `mantragsc-ner_patents` | `./run_ner.sh <model> fr_patents`  |
| [CLISTER](./fr/clister/)             | Semantic Textual Similarity (STS)                             | `clister-regr`          | `./run_regr.sh <model>`            |
| [DEFT 2019](./fr/deft2019/)          | Named Entity Recognition (NER)                                | `deft2019-ner`          | `./run_ner.sh <model>`             |
| [DEFT 2020](./fr/deft2020/)          | Task 1 - Semantic Textual Similarity (STS)                    | `deft2020-regr`         | `./run_regr.sh <model>`            |
|                                      | Task 2 - Multi-class Classification (CLS)                     | `deft2020-cls`          | `./run_cls.sh <model>`             |
| [DEFT 2021](./fr/deft2021/)          | Task 1 - Named Entity Recognition (NER)                       | `deft2021-ner`          | `./run_ner.sh <model>`             |
|                                      | Task 2 - Multi-label Classification (CLS)                     | `deft2021-cls`          | `./run_cls.sh <model>`             |
| [DiaMED](./fr/diamed/)               | Multi-class Classification (CLS)                              | `diamed-cls`            | `./run_cls.sh <model>`             |
| [PxCorpus](./fr/pxcorpus/)           | Task 1 - Named Entity Recognition (NER)                       | `pxcorpus-ner`          | `./run_ner.sh <model>`             |
|                                      | Task 2 - Multi-class Classification (CLS)                     | `pxcorpus-cls`          | `./run_cls.sh <model>`             |
| [MediQAl](./fr/mediqal/)             | Task 1 - Multiple-Choice Question Answering (MCQA), one answer | `mediqal-mcqa_mcqu` | `./run_mcqu.sh <model>`            |
|                                      | Task 2 - Multiple-Choice Question Answering (MCQA), several answers | `mediqal-mcqa_mcqm` | `./run_mcqm.sh <model>`       |
| [MedExpQA](./fr/medexpqa/)           | Multiple-Choice Question Answering (MCQA), one answer         | `medexpqa-mcqa`         | `./run_mcqa.sh <model>`            |
| [PARHAF](./fr/parhaf/)               | Multi-class Classification (CLS)                              | `parhaf-cls`            | `./run_cls.sh <model>`             |
| [FRACCO](./fr/fracco/)               | Named Entity Recognition (NER), oncology                      | `fracco-ner`            | `./run_ner.sh <model>`             |
| [FRASIMED](./fr/frasimed/)           | Named Entity Recognition (NER), diseases                      | `frasimed-ner`          | `./run_ner.sh <model>`             |
| [FrBMedQA](./fr/frbmedqa/)           | Multiple-Choice Question Answering (MCQA), one answer, missing entity | `frbmedqa-mcqa`         | `./run_mcqa.sh <model>`            |

The tasks 2, 3 and 4 of CAS and ESSAI, and DEFT 2019, are not part of the 20 tasks evaluated in the [DrBenchmark paper](https://hal.science/hal-04470938). Neither are the tasks of the corpora that were added since: MediQAl, MedExpQA, PARHAF, FRACCO, FRASIMED and FrBMedQA.

## Datasets in other languages

The catalogue of the corpora also has corpora in other languages than French: `python -m drbenchmark.corpus.cli catalogue --languages es` shows the Spanish ones. The recipe of such a corpus is in the directory of its language, `recipes/es/pharmaconer/`, and is laid out as a recipe of the benchmark.

- **Its tasks are named as the ones of the benchmark**, `<recipe>-<task>`, and are started in the same way: `python -m drbenchmark.train.cli --tasks pharmaconer-ner --models <model>`. They are not tasks of the benchmark: `--tasks all` does not start them, and their corpora are saved when they are named, or with their language (`python -m drbenchmark.corpus.cli download --languages es`).
- **A corpus that has several languages may have a recipe in the directory of another of them.** Its task in another language than its own is named with this language, `<task>@<language>`, and has the script and the YAML file that the directory of this language has for it, with the prompts that are next to this YAML file, in the language of the texts. Without such a recipe, the task has the files of the recipe of the language of the corpus, and a decoder is asked in that language.

### `es`

| Dataset                                | Task                                                                                | Task name                    | Launcher (from its recipe)        |
|:---------------------------------------|:------------------------------------------------------------------------------------|:-----------------------------|:----------------------------------|
| [PharmaCoNER](./es/pharmaconer/)       | Named Entity Recognition (NER), chemical compounds, drugs and proteins              | `pharmaconer-ner`            | `./run_ner.sh <model>`            |
| [CANTEMIST](./es/cantemist/)           | Named Entity Recognition (NER), morphology of tumours                               | `cantemist-ner`              | `./run_ner.sh <model>`            |
| [DisTEMIST](./es/distemist/)           | Named Entity Recognition (NER), diseases                                            | `distemist-ner`              | `./run_ner.sh <model>`            |
| [MedProcNER](./es/medprocner/)         | Named Entity Recognition (NER), clinical procedures                                 | `medprocner-ner`             | `./run_ner.sh <model>`            |
| [MEDDOCAN](./es/meddocan/)             | Named Entity Recognition (NER), personal data to anonymise                          | `meddocan-ner`               | `./run_ner.sh <model>`            |
| [MEDDOPROF](./es/meddoprof/)           | Task 1 - Named Entity Recognition (NER), occupations                                | `meddoprof-ner`              | `./run_ner.sh <model>`            |
|                                        | Task 2 - Named Entity Recognition (NER), whose occupation it is                     | `meddoprof-ner_class`        | `./run_ner_class.sh <model>`      |
| [MEDDOPLACE](./es/meddoplace/)         | Named Entity Recognition (NER), places                                              | `meddoplace-ner`             | `./run_ner.sh <model>`            |
| [CT-EBM-SP](./es/ctebmsp/)             | Task 1 - Named Entity Recognition (NER), semantic groups of the UMLS                | `ctebmsp-ner_umls`           | `./run_ner_umls.sh <model>`       |
|                                        | Task 2 - Named Entity Recognition (NER), cues of negation and of speculation        | `ctebmsp-ner_cues`           | `./run_ner_cues.sh <model>`       |
| [SympTEMIST](./es/symptemist/)         | Named Entity Recognition (NER), symptoms, signs and findings                        | `symptemist-ner`             | `./run_ner.sh <model>`            |
| [LivingNER](./es/livingner/)           | Named Entity Recognition (NER), species and humans                                  | `livingner-ner`              | `./run_ner.sh <model>`            |
| [MultiCardioNER](./es/multicardioner/) | Track 1 - Named Entity Recognition (NER), diseases                                  | `multicardioner-ner_disease` | `./run_ner_disease.sh <model>`    |
|                                        | Track 2 - Named Entity Recognition (NER), drugs                                     | `multicardioner-ner_drug`    | `./run_ner_drug.sh <model>`       |
| [WL](./es/wl/)                         | Named Entity Recognition (NER), referrals                                           | `wl-ner`                     | `./run_ner.sh <model>`            |
| [CodiEsp](./es/codiesp/)               | Task 1 - Multi-label Classification (CLS), codes of diagnoses                       | `codiesp-cls_diagnoses`      | `./run_cls_diagnoses.sh <model>`  |
|                                        | Task 2 - Multi-label Classification (CLS), codes of procedures                      | `codiesp-cls_procedures`     | `./run_cls_procedures.sh <model>` |
| [MultiClinAI](./es/multiclinai/)       | Task 1 - Named Entity Recognition (NER), diseases                                   | `multiclinai-ner_disease`    | `./run_ner_disease.sh <model>`    |
|                                        | Task 2 - Named Entity Recognition (NER), symptoms, signs and findings               | `multiclinai-ner_symptom`    | `./run_ner_symptom.sh <model>`    |
|                                        | Task 3 - Named Entity Recognition (NER), clinical procedures                        | `multiclinai-ner_procedure`  | `./run_ner_procedure.sh <model>`  |
| [HEAD-QA](./es/headqa/)                | Multiple-Choice Question Answering (MCQA), one answer, examinations of 2013 to 2017 | `headqa-mcqa`                | `./run_mcqa.sh <model>`           |
| [HEAD-QA-v2](./es/headqav2/)           | Multiple-Choice Question Answering (MCQA), one answer, examinations of 2013 to 2022 | `headqav2-mcqa`              | `./run_mcqa.sh <model>`           |
| [MedExpQA](./es/medexpqa/)             | Multiple-Choice Question Answering (MCQA), one answer, in Spanish                   | `medexpqa-mcqa@es`           | `./run_mcqa.sh <model>`           |

### `it`

| Dataset                                | Task                                                                                           | Task name                      | Launcher (from its recipe)       |
|:---------------------------------------|:-----------------------------------------------------------------------------------------------|:-------------------------------|:---------------------------------|
| [PsyNIT](./it/psynit/)                 | Named Entity Recognition (NER), neuropsychiatry                                                | `psynit-ner`                   | `./run_ner.sh <model>`           |
| [MultiCardioNER](./it/multicardioner/) | Named Entity Recognition (NER), drugs, in Italian                                              | `multicardioner-ner_drug@it`   | `./run_ner_drug.sh <model>`      |
| [HEAD-QA-v2](./it/headqav2/)           | Multiple-Choice Question Answering (MCQA), one answer, in Italian                              | `headqav2-mcqa@it`             | `./run_mcqa.sh <model>`          |
| [MedExpQA](./it/medexpqa/)             | Multiple-Choice Question Answering (MCQA), one answer, in Italian                              | `medexpqa-mcqa@it`             | `./run_mcqa.sh <model>`          |
| [MedQA-it](./it/medqait/)              | Multiple-Choice Question Answering (MCQA), one answer, USMLE questions in Italian              | `medqait-mcqa`                 | `./run_mcqa.sh <model>`          |
| [MedMCQA-it](./it/medmcqait/)          | Multiple-Choice Question Answering (MCQA), one answer, Indian entrance examinations in Italian | `medmcqait-mcqa`               | `./run_mcqa.sh <model>`          |
| [MultiClinAI](./it/multiclinai/)       | Task 1 - Named Entity Recognition (NER), diseases, in Italian                                  | `multiclinai-ner_disease@it`   | `./run_ner_disease.sh <model>`   |
|                                        | Task 2 - Named Entity Recognition (NER), symptoms, signs and findings, in Italian              | `multiclinai-ner_symptom@it`   | `./run_ner_symptom.sh <model>`   |
|                                        | Task 3 - Named Entity Recognition (NER), clinical procedures, in Italian                       | `multiclinai-ner_procedure@it` | `./run_ner_procedure.sh <model>` |

### `de`

| Dataset                                    | Task                                                                              | Task name             | Launcher (from its recipe) |
|:-------------------------------------------|:----------------------------------------------------------------------------------|:----------------------|:---------------------------|
| [GraSCCo](./de/grascco/)                   | Named Entity Recognition (NER), personal data to de-identify                      | `grascco-ner`         | `./run_ner.sh <model>`     |
| [GPTNERMED](./de/gptnermed/)               | Named Entity Recognition (NER), drugs, doses and diagnoses in generated sentences | `gptnermed-ner`       | `./run_ner.sh <model>`     |
| [CLEF-eHealth-2019](./de/clefehealth2019/) | Multi-label Classification (CLS), codes of the ICD-10                             | `clefehealth2019-cls` | `./run_cls.sh <model>`     |

### `nl`

| Dataset                          | Task                                                                            | Task name                      | Launcher (from its recipe)       |
|:---------------------------------|:--------------------------------------------------------------------------------|:-------------------------------|:---------------------------------|
| [MedQA-Dutch](./nl/medqadutch/)  | Multiple-Choice Question Answering (MCQA), one answer, USMLE questions in Dutch | `medqadutch-mcqa`              | `./run_mcqa.sh <model>`          |
| [MultiClinAI](./nl/multiclinai/) | Task 1 - Named Entity Recognition (NER), diseases, in Dutch                     | `multiclinai-ner_disease@nl`   | `./run_ner_disease.sh <model>`   |
|                                  | Task 2 - Named Entity Recognition (NER), symptoms, signs and findings, in Dutch | `multiclinai-ner_symptom@nl`   | `./run_ner_symptom.sh <model>`   |
|                                  | Task 3 - Named Entity Recognition (NER), clinical procedures, in Dutch          | `multiclinai-ner_procedure@nl` | `./run_ner_procedure.sh <model>` |

## Running a recipe

From the root of the repository, with the command that trains:

```bash
python -m drbenchmark.train.cli --tasks cas-pos --models "Dr-BERT/DrBERT-7GB"
```

The command gives each run its seed (0, then 1...) and the options of the recipes it is given, e.g. `--epochs 5` (see the [main README](../README.md)).

Or directly, with the Python script of the task and its YAML file: this is what the command starts for the task, without bash.

```bash
python recipes/fr/cas/scripts/pos.py --config recipes/fr/cas/yaml/pos.yaml --model_name "Dr-BERT/DrBERT-7GB"
```

The launcher of the task, in the directory of its recipe, is a shortcut for a shell: it starts the same script with the same YAML file. The scripts and the launchers find their files from their own location: they can be run from any directory.

```bash
bash recipes/fr/cas/run_pos.sh "Dr-BERT/DrBERT-7GB"
```

The other arguments override the values of the YAML file: they follow the model for a launcher (and the subset, for the launchers that take one), e.g. `bash recipes/fr/cas/run_pos.sh "Dr-BERT/DrBERT-7GB" --seed 42 --epochs 5`. `--run_dir`, `--output_dir` and `--data_dir` give other directories than the ones of the repository for the results, the kept model and the corpora. A relative path given on the command line, such as the one of a local model, is relative to the current directory: a script stays in the directory it is started from.

Each run writes its metrics, its hyper-parameters, its predictions on the test set and the versions that computed it (Python, the libraries and the commit of the repository) in `runs/<task>/DrBenchmark-<task>-<hash>.json`, and saves its best model in `models/fine_tuned/<task>/DrBenchmark-<task>-<hash>/`. The hash is the one of what the run computes: its task, its model, its seed and its hyper-parameters. Neither where its files are nor the offline mode are part of it: a run has the same name on every machine, with or without the network. With `--seed`, a run whose results exist is not computed again; without it, a seed that was not used yet is drawn.

The best model is saved with the names of its classes, with a description (`drbenchmark.json`) and with a model card (`README.md`): `python -m drbenchmark.predict.cli` predicts with it on other data (see [docs/predict.md](../docs/predict.md)). `--keep_model false` does not keep it: the run is the same one, with the same name and the same results.

## The script of a task

The Python script of a task only states what is specific to the task, in a line `TASK = ...`, and trains a model when it is started (`TASK.train()`). The rest is in the package, which has one module for each kind of task, `token_classification`, `sequence_classification`, `multi_label_classification` and `regression`: [drbenchmark/task/](../drbenchmark/task/) for what a task is, and [drbenchmark/model/encoders/](../drbenchmark/model/encoders/) for what fine-tunes an encoder for it.

```python
def build_text(e, tokenizer):
    return f"{' '.join(e['tokens'])}"


TASK = sequence_classification.Task(dataset="DrBenchmark/CAS", build_text=build_text, inputs={"tokens": "words"})

if __name__ == '__main__':
    TASK.train()
```

A script reads the arguments of its run first, with `arguments.stop_if_already_computed()`, before it imports the module of its kind of task: this import loads the libraries that train, which takes seconds, and a run whose results exist stops before.

`drbenchmark.predict` loads the same script to predict with a model that a run kept: what the model reads is built by the same code, `TASK.encode`, when the model is trained and when it predicts. A script that builds its text itself, as the one above, also says which columns of an example it reads (`inputs`: a `"text"`, or the `"words"` of a sentence): they are what the command that predicts asks for.

## Adding a task

[docs/adding_a_task.md](../docs/adding_a_task.md) is a guide in seven steps, from the choice of the kind of the task to the tables of the benchmark. It starts from the recipe [fr/template/](./fr/template/), which has the script, the YAML file, the launcher and the README of a classification task, to copy and to fill in.

## Data

Except for DEFT 2019, whose access is restricted and which is prepared from its files (see [its README](./fr/deft2019/)), the datasets are hosted on the [HuggingFace Hub](https://huggingface.co/DrBenchmark). Whether they are downloaded depends on the value of `offline` in `config.yaml` (see the [main README](../README.md)):

- `offline: False`: a corpus that is not saved yet is downloaded from the HuggingFace Hub and saved in `corpora/`, and a model that has no copy is read from the Hub.
- `offline: True`, which is the default value of the repository: nothing is downloaded. The corpora and the models have to be saved beforehand, in `corpora/` and `models/pretrained/`, with `python -m drbenchmark.corpus.cli download` and `python -m drbenchmark.model.cli download`.

In both cases a run reads its corpus where it is saved, in the same format: `python -m drbenchmark.corpus.cli list` shows the corpora and whether they are saved, and `info <corpus>` what the manifest of one of them says. A corpus of your own is imported from files with `python -m drbenchmark.corpus.cli import`: see [docs/adding_a_task.md](../docs/adding_a_task.md).

The value of `config.yaml` can be overridden for one run by giving `--offline true` or `--offline false` to a launcher or to the command that trains.
