# CANTEMIST

CANTEMIST (CANcer TExt Mining Shared Task) is a corpus of 1,301 oncological clinical cases in Spanish, annotated by hand with the mentions of the morphology of tumours and with their codes of the International Classification of Diseases for Oncology (ICD-O-3, CIE-O in Spanish). It is the corpus of the track of this name of IberLEF 2020.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 3978041](https://zenodo.org/records/3978041), in the BRAT standoff format. The task is the first subtask of the track, the recognition of one entity:

| Entity                 | What it is                 | Entities |
|:-----------------------|:---------------------------|---------:|
| `MORFOLOGIA_NEOPLASIA` | The morphology of a tumour |   15,780 |

- The codes of the entities and of the documents, the two other subtasks of the track, are not read.
- Of two entities that have a word in common, the longest one is kept: 250 of the 16,030 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- Three cases of the validation set have the text of a case of the test set, in the files of the corpus.

**The splits are the ones of the corpus**: its two development sets, of 250 cases each, are the validation set. The sentences of a document are all in the split of the document.

|           |  Train | Validation |   Test |
|:----------|-------:|-----------:|-------:|
| Documents |    501 |        500 |    300 |
| Sentences | 22,416 |     21,160 | 12,978 |

The cases of [FRACCO](../../fr/fracco/), a corpus of the benchmark, are the French translations of these ones, annotated again by hand.

The corpus is saved in `corpora/cantemist/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download CANTEMIST`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks cantemist-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/cantemist/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@inproceedings{miranda2020named,
  title={Named entity recognition, concept normalization and clinical coding: Overview of the cantemist track for cancer text mining in spanish, corpus, guidelines, methods and results},
  author={Miranda-Escalada, A and Farr{\'e}, E and Krallinger, M},
  booktitle={Proceedings of the Iberian Languages Evaluation Forum (IberLEF 2020), CEUR Workshop Proceedings},
  year={2020}
}
```
