# CodiEsp

CodiEsp (Clinical Case Coding in Spanish) is a corpus of 1,000 clinical cases in Spanish of several medical specialities, to which clinical coders gave the codes of the Spanish version of the ICD-10 (CIE-10): the ones of the diagnoses of a case (ICD-10-CM) and the ones of its procedures (ICD-10-PCS). It is the corpus of the track of this name of CLEF eHealth 2020.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 3837305](https://zenodo.org/records/3837305), with the text of each case and the tables of the codes of the cases. Each of its two subsets has the codes of a subtrack:

| Subset       | Subtrack  | What it has                          | Codes | Codes of a case |
|:-------------|:----------|:-------------------------------------|------:|----------------:|
| `diagnoses`  | CodiEsp-D | The codes of the diagnoses of a case | 2,557 |            11.2 |
| `procedures` | CodiEsp-P | The codes of its procedures          |   870 |             3.2 |

- **A case has several codes, and most codes are rare**: 439 of the 1,143 codes of the diagnoses of the test set are in no case of the training set. 119 cases have no code of a procedure: they are examples that have no label.
- **The scores are not the ones of the track.** The track ranked the codes that a system gave to a case, and scored the ranking (mean average precision). The tasks here give a case its set of codes, as the tasks whose examples have several labels do: their score is the weighted F1 of the codes.
- The classes of the model are the codes that a case of any split has, in alphabetical order. They are in the column `specialities`, the one that the tasks whose examples have several labels read, and in `specialities_one_hot`.
- **A decoder is not given the list of the codes**, which is too long for a prompt: it writes the codes that it knows, and a code that no case of the corpus has is not read. The files have the codes of the procedures with their four first characters, for 524 of the 870, or with their seven characters: a code of seven characters is not read as the one of its four first characters.
- The positions of what justifies a code in the text, the third subtrack, are not read, nor are the English translations of the cases.

**The splits are the ones of the corpus.**

|                | Train | Validation | Test |
|:---------------|------:|-----------:|-----:|
| Clinical cases |   500 |        250 |  250 |

The subsets are saved in `corpora/codiesp/diagnoses/` and `corpora/codiesp/procedures/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download CodiEsp`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks codiesp-cls_diagnoses codiesp-cls_procedures --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of a task, which can be run from any directory:

```bash
bash recipes/es/codiesp/scripts/run_cls_diagnoses.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
bash recipes/es/codiesp/scripts/run_cls_procedures.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Task 1 - Multi-label Classification (CLS), codes of diagnoses

- **Launcher**: `run_cls_diagnoses.sh` (configuration: `yaml/cls_diagnoses.yaml`, subset `diagnoses`)
- **Metric**: weighted F1

## Task 2 - Multi-label Classification (CLS), codes of procedures

- **Launcher**: `run_cls_procedures.sh` (configuration: `yaml/cls_procedures.yaml`, subset `procedures`)
- **Metric**: weighted F1

The same Python script as Task 1, with the other subset.

The corpus is in Spanish: its tasks are not tasks of the benchmark, which is in French, and `--tasks all` does not start them. A decoder is asked in Spanish: `prompts/cls_diagnoses.yaml`, `prompts/cls_procedures.yaml`.

## Citing the dataset

```bibtex
@inproceedings{miranda2020overview,
  title={Overview of automatic clinical coding: annotations, guidelines, and solutions for non-english clinical cases at codiesp track of CLEF eHealth 2020},
  author={Miranda-Escalada, Antonio and Gonzalez-Agirre, Aitor and Armengol-Estap{\'e}, Jordi and Krallinger, Martin},
  booktitle={Working Notes of Conference and Labs of the Evaluation (CLEF) Forum. CEUR Workshop Proceedings},
  year={2020}
}
```
