# PARHAF

PARHAF is an open French corpus of clinical reports of fictional patients, written by senior medical residents of twenty specialties and reviewed by another resident of the same specialty. A patient has from one to three reports: a hospitalisation report, a consultation report, an operative report, a pathology report... It was made in the PARTAGES project so that clinical language processing can be worked on without the data of real patients.

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the licences CC BY 4.0 and Etalab 2.0: [HealthDataHub/PARHAF](https://huggingface.co/datasets/HealthDataHub/PARHAF). What is published has 4,254 patients and 6,185 reports.

**The splits are the ones of the benchmark.** PARHAF is distributed as one set: its authors keep its test set unpublished. The corpus that the benchmark reads is split by its converter, always in the same way: the patients of each specialty are put in the order of the SHA-256 of their identifier, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. The reports of a patient are all in the split of the patient.

| Train | Validation |  Test |
|------:|-----------:|------:|
| 4,309 |        621 | 1,255 |

An example is a report. Its columns are its identifier (`id`), the one of its patient (`patient_id`), its kind (`document_type`: `CRH`, `CRC`, `CRO`, `ANAPATH`...), its title (`header`), its text without this title (`text`) and the specialty of its patient (`specialty`).

The corpus is saved in `corpora/parhaf/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download PARHAF`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The file is downloaded from the repository of the authors, at one commit, and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks parhaf-cls --models "Dr-BERT/DrBERT-7GB"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/fr/parhaf/scripts/run_cls.sh "Dr-BERT/DrBERT-7GB"
```

## Find the medical specialty that a report was written in. (Multi-class classification - CLS)

A model reads the text of a report, and gives one of the twenty specialties of the corpus, as the corpus names them: from `ANATOMOPATHOLOGIE` to `UROLOGIE`. The specialties do not have the same number of reports: from 44 for `REANIMATION` to 849 for `CHIRURGIE VISCERALE`.

- **The title of a report is not read.** It is the first line of the report, and names the specialty for most of them (`Compte rendu d'hospitalisation du service de Pneumologie`): the task would be to read it. The text may still name a department.
- **A report is longer than what most models read**: 435 words on average, and more than 800 for one report out of ten. A model reads the beginning of a report, as much as it can.

- **Launcher**: `run_cls.sh` (configuration: `yaml/cls.yaml`)
- **Metric**: weighted F1

## Citing the dataset

```bibtex
@misc{tannier2026parhaf,
  title={PARHAF, a human-authored corpus of clinical reports for fictitious patients in French},
  author={Xavier Tannier and Salam Abbara and R{\'e}mi Flicoteaux and Youness Khalil and Aur{\'e}lie N{\'e}v{\'e}ol and Pierre Zweigenbaum and Emmanuel Bacry},
  year={2026},
  eprint={2603.20494},
  archivePrefix={arXiv}
}
```
