# MEDDOPLACE

MEDDOPLACE (MEDical DOcument PLAce-related Content Extraction) is a corpus of 1,000 clinical cases in Spanish, annotated by hand with the mentions of places and of what relates to them: clinical departments, journeys and means of transport, nationalities and languages. It is the corpus of the track of this name of IberLEF 2023.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 8403498](https://zenodo.org/records/8403498), in the BRAT standoff format. The task is the recognition of its ten entities:

| Entity         | What it is                                      | Entities |
|:---------------|:------------------------------------------------|---------:|
| `GPE_NOM`      | A country, a region or a city, by its name      |    1,891 |
| `GPE_GEN`      | A country, a region or a city, without its name |      372 |
| `GEO_NOM`      | A place of nature, by its name                  |       45 |
| `GEO_GEN`      | A place of nature, without its name             |      359 |
| `FAC_NOM`      | A building or a facility, by its name           |      438 |
| `FAC_GEN`      | A building or a facility, without its name      |    2,668 |
| `DEPARTAMENTO` | A clinical department                           |    2,694 |
| `TRANSPORTE`   | A journey, a transfer or a means of transport   |      671 |
| `COMUNIDAD`    | A nationality, or where a person is from        |      226 |
| `IDIOMA`       | A language                                      |       60 |

- The codes of the entities and their classes, the other subtasks of the track, are not read.
- Of two entities that have a word in common, the longest one is kept: 248 of the 9,672 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- The archive also has translations of the cases in eight languages, whose entities were projected and not revised. Their authors say to use them experimentally, and count the entities that were not projected: 29% for Dutch. These translations are not read.

**The splits are the ones of the corpus, which has no validation set.** A run that fine-tunes a model keeps the model of its last epoch: [docs/train.md](../../../docs/train.md). The sentences of a document are all in the split of the document.

|           |  Train |   Test |
|:----------|-------:|-------:|
| Documents |    750 |    250 |
| Sentences | 26,232 | 10,457 |

The corpus is saved in `corpora/meddoplace/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MEDDOPLACE`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks meddoplace-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/meddoplace/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@article{meddoplace,
  title={MEDDOPLACE Shared Task overview: recognition, normalization and classification of locations and patient movement in clinical texts},
  author={Lima-López, Salvador and Farré-Maduell, Eulàlia and Briva-Iglesias, Vicent and Gasco-Sanchez, Luis and Krallinger, Martin},
  journal={Procesamiento del Lenguaje Natural},
  volume={71},
  year={2023},
  issn={1135-5948},
  doi={10.26342/2023-71-23},
  url={http://journal.sepln.org/sepln/ojs/ojs/index.php/pln/article/view/6561/3961},
  pages={301--311}
}
```
