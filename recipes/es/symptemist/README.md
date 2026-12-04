# SympTEMIST

SympTEMIST (SYMPtoms TExt Mining Shared Task) is a corpus of 1,000 clinical cases in Spanish of several medical specialities, annotated by hand with the mentions of symptoms, signs and findings and with their codes of SNOMED CT. It is the corpus of the track of this name of BioCreative VIII (2023), and its cases are the ones of [DisTEMIST](../distemist/) and of [MedProcNER](../medprocner/).

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 10635215](https://zenodo.org/records/10635215), in the BRAT standoff format. The task is the first subtask of the track, the recognition of one entity:

| Entity    | What it is                     | Entities |
|:----------|:-------------------------------|---------:|
| `SINTOMA` | A symptom, a sign or a finding |   12,142 |

- The codes of the entities, the other subtasks of the track, are not read.
- Of two entities that have a word in common, the longest one is kept: 54 of the 12,196 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- **The archive is 450 MB, and the cases that are read are 5 MB of it.** Most of it is another archive, which it has as a file: cases that were annotated by a model, and not by hand. It is not read, and neither are the translations of the cases in nine languages, whose entities were projected and not revised.

**The splits are the ones of the corpus, which has no validation set.** A run that fine-tunes a model keeps the model of its last epoch: [docs/train.md](../../../docs/train.md). The sentences of a document are all in the split of the document.

|           |  Train |  Test |
|:----------|-------:|------:|
| Documents |    750 |   250 |
| Sentences | 12,353 | 4,144 |

The corpus is saved in `corpora/symptemist/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download SympTEMIST`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks symptemist-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/symptemist/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@inproceedings{lima2023symptemist,
  title={Overview of SympTEMIST at BioCreative VIII: corpus, guidelines and evaluation of systems for the detection and normalization of symptoms, signs and findings from text},
  author={Lima-L{\'o}pez, Salvador and Farr{\'e}-Maduell, Eul{\`a}lia and Gasco-S{\'a}nchez, Luis and Rodr{\'i}guez-Miret, Jan and Krallinger, Martin},
  booktitle={Proceedings of the BioCreative VIII Challenge and Workshop: Curation and Evaluation in the era of Generative Models},
  year={2023}
}
```
