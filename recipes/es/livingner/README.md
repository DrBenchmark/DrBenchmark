# LivingNER

LivingNER is a corpus of 1,985 clinical cases in Spanish of several medical specialities, annotated by hand with the mentions of living beings, as pathogens, animals, plants and food, and with their codes of the NCBI Taxonomy. It is the corpus of the track of this name of IberLEF 2022.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 7684093](https://zenodo.org/records/7684093), with the entities of each split in a table, next to its text files. The task is the first subtask of the track, the recognition of two entities:

| Entity    | What it is                                                        | Entities |
|:----------|:------------------------------------------------------------------|---------:|
| `SPECIES` | A living being that is not a human: a species, or a group of them |   16,757 |
| `HUMAN`   | A human, by any name                                              |   13,436 |

- The codes of the entities and the classes of the documents, the other subtasks of the track, are not read.
- Of two entities that have a word in common, the longest one is kept: 411 of the 30,604 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- The archive also has translations of the cases in several languages, whose entities were projected and not revised: they are not read.

**The splits are the ones of the corpus.** The sentences of a document are all in the split of the document.

|           |  Train | Validation |   Test |
|:----------|-------:|-----------:|-------:|
| Documents |  1,000 |        500 |    485 |
| Sentences | 32,211 |     14,344 | 15,067 |

The corpus is saved in `corpora/livingner/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download LivingNER`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks livingner-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/livingner/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@article{amiranda2022nlp,
  title={Mention detection, normalization \& classification of species, pathogens, humans and food in clinical documents: Overview of the LivingNER shared task and resources},
  author={Miranda-Escalada, Antonio and Farr{\'e}-Maduell, Eul{\`a}lia and Lima-L{\'o}pez, Salvador and Estrada, Darryl and Gasc{\'o}, Luis and Krallinger, Martin},
  journal={Procesamiento del Lenguaje Natural},
  year={2022},
  doi={10.26342/2022-69-21},
  pages={241--253}
}
```
