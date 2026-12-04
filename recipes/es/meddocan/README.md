# MEDDOCAN

MEDDOCAN (Medical Document Anonymization) is a corpus of 1,000 clinical cases in Spanish, annotated by hand with the personal data that anonymisation removes. The data are not the ones of real patients: they were added to the cases, as they are written in medical records. It is the corpus of the track of this name of IberLEF 2019.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 4279323](https://zenodo.org/records/4279323), in the BRAT standoff format. The task is the recognition of its 22 types of protected health information:

| Entity                             | What it is                                       | Entities |
|:-----------------------------------|:-------------------------------------------------|---------:|
| `CALLE`                            | A street address                                 |    1,709 |
| `CENTRO_SALUD`                     | A health centre                                  |       14 |
| `CORREO_ELECTRONICO`               | An e-mail address                                |      959 |
| `EDAD_SUJETO_ASISTENCIA`           | The age of the patient                           |    2,074 |
| `FAMILIARES_SUJETO_ASISTENCIA`     | A relative of the patient                        |      416 |
| `FECHAS`                           | A date                                           |    2,566 |
| `HOSPITAL`                         | A hospital                                       |      525 |
| `ID_ASEGURAMIENTO`                 | An insurance number                              |      783 |
| `ID_CONTACTO_ASISTENCIAL`          | The identifier of a care episode                 |      148 |
| `ID_EMPLEO_PERSONAL_SANITARIO`     | The employee identifier of a health professional |        1 |
| `ID_SUJETO_ASISTENCIA`             | An identifier of the patient                     |    1,142 |
| `ID_TITULACION_PERSONAL_SANITARIO` | The registration number of a health professional |      931 |
| `INSTITUCION`                      | An institution                                   |      237 |
| `NOMBRE_PERSONAL_SANITARIO`        | The name of a health professional                |    1,998 |
| `NOMBRE_SUJETO_ASISTENCIA`         | The name of the patient                          |    2,014 |
| `NUMERO_FAX`                       | A fax number                                     |       28 |
| `NUMERO_TELEFONO`                  | A telephone number                               |      109 |
| `OTROS_SUJETO_ASISTENCIA`          | Other data about the patient                     |       22 |
| `PAIS`                             | A country                                        |    1,423 |
| `PROFESION`                        | A profession                                     |       37 |
| `SEXO_SUJETO_ASISTENCIA`           | The sex of the patient                           |    1,841 |
| `TERRITORIO`                       | A city, a province, a region or a postal code    |    3,818 |

- No two entities of the files have a word in common: every entity is read. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- The classes of the words are in the alphabetical order of the entities.

**The splits are the ones of the corpus.** The sentences of a document are all in the split of the document.

|           |  Train | Validation |  Test |
|:----------|-------:|-----------:|------:|
| Documents |    500 |        250 |   250 |
| Sentences | 16,796 |      8,843 | 8,470 |

The corpus is saved in `corpora/meddocan/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MEDDOCAN`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks meddocan-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/meddocan/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@dataset{marimon2020meddocan,
  title={MEDDOCAN corpus: gold standard annotations for Medical Document Anonymization on Spanish clinical case reports},
  author={Marimon, Montserrat and Gonzalez-Agirre, Aitor and Intxaurrondo, Ander and Rodríguez, Heidy and Lopez Martin, Jose Antonio and Villegas, Marta and Krallinger, Martin},
  year={2020},
  publisher={Zenodo},
  doi={10.5281/zenodo.4279323}
}
```
