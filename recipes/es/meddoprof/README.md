# MEDDOPROF

MEDDOPROF (MEDical DOcuments PROFessions recognition) is a corpus of clinical cases in Spanish of several medical specialities, annotated by hand with the mentions of occupations and of employment statuses. It is the corpus of the track of this name of IberLEF 2021.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 6355644](https://zenodo.org/records/6355644), in the BRAT standoff format. A later version of this record, [7116201](https://zenodo.org/records/7116201), adds codes to the file of the third subtask of the track, which is not read. Each of its two subsets has the annotations of a subtask of the track, on the same mentions:

`ner`, what a mention is:

| Entity              | What it is                   | Entities |
|:--------------------|:-----------------------------|---------:|
| `PROFESION`         | A profession                 |    2,911 |
| `SITUACION_LABORAL` | An employment status         |    1,194 |
| `ACTIVIDAD`         | An activity that is not paid |      132 |

`class`, whose occupation it is:

| Entity      | What it is                | Entities |
|:------------|:--------------------------|---------:|
| `PACIENTE`  | The patient               |    1,988 |
| `FAMILIAR`  | A relative of the patient |      249 |
| `SANITARIO` | A health professional     |    1,417 |
| `OTROS`     | Someone else              |      583 |

- The codes of the mentions, the third subtask of the track, are not read.
- Of two entities that have a word in common, the longest one is kept: 33 of the 4,270 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.

**The splits are the two lists of documents of the corpus**, which has no validation set: 1,500 cases to train and 204 to test. The archive has 140 other documents, which are in neither list and are not read. A run that fine-tunes a model keeps the model of its last epoch: [docs/train.md](../../../docs/train.md). The sentences of a document are all in the split of the document.

|           |  Train |  Test |
|:----------|-------:|------:|
| Documents |  1,500 |   204 |
| Sentences | 59,119 | 7,941 |

The subsets are saved in `corpora/meddoprof/ner/` and `corpora/meddoprof/class/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download MEDDOPROF`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks meddoprof-ner meddoprof-ner_class --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of a task, which can be run from any directory:

```bash
bash recipes/es/meddoprof/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
bash recipes/es/meddoprof/scripts/run_ner_class.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Task 1 - Named Entity Recognition (NER), occupations

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`, subset `ner`)
- **Metric**: F1

## Task 2 - Named Entity Recognition (NER), whose occupation it is

- **Launcher**: `run_ner_class.sh` (configuration: `yaml/ner_class.yaml`, subset `class`)
- **Metric**: F1

The same Python script as Task 1, with the other subset: the entities are the same mentions, labelled with whom they are the occupation of.

The corpus is in Spanish: its tasks are not tasks of the benchmark, which is in French, and `--tasks all` does not start them. A decoder is asked in Spanish: `prompts/ner.yaml`, `prompts/ner_class.yaml`.

## Citing the dataset

```bibtex
@article{meddoprof,
  title={NLP applied to occupational health: MEDDOPROF shared task at IberLEF 2021 on automatic recognition, classification and normalization of professions and occupations from medical texts},
  author={Lima-López, Salvador and Farré-Maduell, Eulàlia and Miranda-Escalada, Antonio and Brivá-Iglesias, Vicent and Krallinger, Martin},
  journal={Procesamiento del Lenguaje Natural},
  volume={67},
  year={2021},
  issn={1989-7553},
  doi={10.26342/2021-67-21},
  url={http://journal.sepln.org/sepln/ojs/ojs/index.php/pln/article/view/6393},
  pages={243--256}
}
```
