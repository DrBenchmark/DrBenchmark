# PharmaCoNER

PharmaCoNER (Pharmacological Substances, Compounds and proteins Named Entity Recognition) is a corpus of 1,000 clinical cases in Spanish, annotated by hand with the mentions of chemical compounds, drugs and proteins. Its cases are the ones of the Spanish Clinical Case Corpus (SPACCC), and it is the corpus of the track of this name of the BioNLP Open Shared Tasks 2019.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 4270158](https://zenodo.org/records/4270158), in the BRAT standoff format. The task reads the three entities that the track evaluated:

| Entity             | What it is                                                 | Entities |
|:-------------------|:-----------------------------------------------------------|---------:|
| `NORMALIZABLES`    | A chemical compound or a drug that has a code in SNOMED CT |    4,397 |
| `NO_NORMALIZABLES` | A chemical compound or a drug that has none                |       50 |
| `PROTEINAS`        | A protein or a gene                                        |    3,009 |

- The fourth label of the files, `UNCLEAR`, is the mention of a general class of substances: the track did not evaluate it, and it is not read (167 entities). The codes of the second subtask of the track are not read either.
- Of two entities that have a word in common, the longest one is kept: one entity of the files is left out. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.

**The splits are the ones of the corpus.** The sentences of a document are all in the split of the document.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Documents |   500 |        250 |   250 |
| Sentences | 8,459 |      3,940 | 4,138 |

The corpus is saved in `corpora/pharmaconer/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download PharmaCoNER`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks pharmaconer-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/pharmaconer/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@inproceedings{gonzalez-agirre-etal-2019-pharmaconer,
  title={{P}harma{C}o{NER}: Pharmacological Substances, Compounds and proteins Named Entity Recognition track},
  author={Gonzalez-Agirre, Aitor and Marimon, Montserrat and Intxaurrondo, Ander and Rabal, Obdulia and Villegas, Marta and Krallinger, Martin},
  booktitle={Proceedings of the 5th Workshop on {B}io{NLP} Open Shared Tasks},
  year={2019},
  address={Hong Kong, China},
  publisher={Association for Computational Linguistics},
  url={https://aclanthology.org/D19-5701/},
  doi={10.18653/v1/D19-5701},
  pages={1--10}
}
```
