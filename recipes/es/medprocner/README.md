# MedProcNER

MedProcNER (MEDical PROCedure Named Entity Recognition) is a corpus of 1,000 clinical cases in Spanish of several medical specialities, annotated by hand with the mentions of diagnostic and therapeutic procedures and with their codes of SNOMED CT. It is the corpus of the track of this name of BioASQ 2023, and its cases are the ones of [DisTEMIST](../distemist/).

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 8224056](https://zenodo.org/records/8224056), in the BRAT standoff format. The task is the first subtask of the track, the recognition of one entity:

| Entity          | What it is                            | Entities |
|:----------------|:--------------------------------------|---------:|
| `PROCEDIMIENTO` | A diagnostic or therapeutic procedure |   14,388 |

- The codes of the entities and of the documents, the two other subtasks of the track, are not read.
- Of two entities that have a word in common, the longest one is kept: 296 of the 14,684 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- The archive also has translations of the cases in nine languages, whose entities were projected and not revised. Their authors count the entities that were not projected: half of them (49.5% for Dutch). These translations are not read.

**The splits are the ones of the corpus, which has no validation set.** A run that fine-tunes a model keeps the model of its last epoch: [docs/train.md](../../../docs/train.md). The sentences of a document are all in the split of the document.

|           |  Train |  Test |
|:----------|-------:|------:|
| Documents |    750 |   250 |
| Sentences | 12,343 | 4,136 |

The corpus is saved in `corpora/medprocner/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MedProcNER`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks medprocner-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/medprocner/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@article{lima2023overview,
  title={Overview of MedProcNER task on medical procedure detection and entity linking at BioASQ 2023},
  author={Lima-L{\'o}pez, Salvador and Farr{\'e}-Maduell, Eul{\`a}lia and Gasc{\'o}, Luis and Nentidis, Anastasios and Krithara, Anastasia and Katsimpras, Georgios and Paliouras, Georgios and Krallinger, Martin},
  journal={Working Notes of CLEF},
  year={2023}
}
```
