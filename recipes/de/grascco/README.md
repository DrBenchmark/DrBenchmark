# GraSCCo

GraSCCo (Graz Synthetic Clinical text Corpus) is a corpus of 63 clinical summaries in German, written as the letters of a hospital to the physician of a patient: they were made up, and changed several times, so that they describe no one. Its version GraSCCo_PHI has the personal data that de-identification removes, for the German Medical Text Project (GeMTeX): a pipeline annotated them, and annotators then corrected its annotations by hand.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 11502329](https://zenodo.org/records/11502329), with one JSON file for each letter, as the annotation platform INCEpTION exports it. A later record, [15747389](https://zenodo.org/records/15747389), has a second version of these annotations, with other types: it is not the one that is read. The task is the recognition of the nineteen types of protected health information that the letters have:

| Entity                  | What it is                                          | Entities |
|:------------------------|:----------------------------------------------------|---------:|
| `AGE`                   | An age                                              |       23 |
| `CONTACT_EMAIL`         | An e-mail address                                   |        1 |
| `CONTACT_FAX`           | A fax number                                        |        7 |
| `CONTACT_PHONE`         | A telephone number                                  |       18 |
| `DATE`                  | A date                                              |      694 |
| `ID`                    | An identifier                                       |       58 |
| `LOCATION_CITY`         | A city                                              |       59 |
| `LOCATION_COUNTRY`      | A country                                           |        2 |
| `LOCATION_HOSPITAL`     | A hospital, or one of its departments               |       36 |
| `LOCATION_ORGANIZATION` | An organisation                                     |        2 |
| `LOCATION_STREET`       | A street address                                    |       36 |
| `LOCATION_ZIP`          | A postal code                                       |       38 |
| `NAME_DOCTOR`           | The name of a physician                             |      154 |
| `NAME_EXT`              | The name of someone of an office or of an insurance |        1 |
| `NAME_PATIENT`          | The name of the patient                             |      166 |
| `NAME_RELATIVE`         | The name of a relative of the patient               |        1 |
| `NAME_TITLE`            | A title, as `Dr.`                                   |      139 |
| `NAME_USERNAME`         | A user name                                         |        1 |
| `PROFESSION`            | A profession                                        |        2 |

- **The corpus is small, and seven types are in the letters once or twice**: a type may be in no letter of a split. One annotation of the files has no type, and is not read.
- No two entities of the files have a word in common: every entity is read. The letters are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- The classes of the words are in the alphabetical order of the types.

**The splits are the ones of the toolkit.** The corpus is distributed without splits. Its converter splits the letters, always in the same way: they are put in the order of the SHA-256 of their name, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. The sentences of a letter are all in the split of the letter.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Letters   |    44 |          6 |    13 |
| Sentences | 3,929 |        559 | 1,049 |

The corpus is saved in `corpora/grascco/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download GraSCCo`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks grascco-ner --models "SCAI-BIO/bio-gottbert-base"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/de/grascco/scripts/run_ner.sh "SCAI-BIO/bio-gottbert-base"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in German: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in German: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@dataset{lohr2024grasccophi,
  title={GraSCCo_PHI - Graz Synthetic Clinical text Corpus with Protected Health Information Annotations},
  author={Lohr, Christina and Matthies, Franz and Faller, Jakob and Modersohn, Luise and Riedel, Andrea and Hahn, Udo and Kiser, Rebekka and Boeker, Martin and Meineke, Frank},
  year={2024},
  publisher={Zenodo},
  doi={10.5281/zenodo.11502329}
}
```
