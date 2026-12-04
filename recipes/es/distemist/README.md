# DisTEMIST

DisTEMIST (DISease TExt Mining Shared Task) is a corpus of 1,000 clinical cases in Spanish of several medical specialities, annotated by hand with the mentions of diseases and with their codes of SNOMED CT. It is the corpus of the track of this name of BioASQ 2022.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 7614764](https://zenodo.org/records/7614764), with the entities of its training set in a table and the ones of its test set in the BRAT standoff format. The task is the first subtask of the track, the recognition of one entity:

| Entity       | What it is | Entities |
|:-------------|:-----------|---------:|
| `ENFERMEDAD` | A disease  |   10,441 |

- The codes of the entities, the second subtask of the track, are not read.
- Of two entities that have a word in common, the longest one is kept: 223 of the 10,664 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- The archive also has translations of the training cases in six languages, whose entities were projected and not revised: they are not read.

**The splits are the ones of the corpus, which has no validation set.** A run that fine-tunes a model keeps the model of its last epoch: [docs/train.md](../../../docs/train.md). The sentences of a document are all in the split of the document.

|           |  Train |  Test |
|:----------|-------:|------:|
| Documents |    750 |   250 |
| Sentences | 12,395 | 4,146 |

The cases of the subset `distemist` of [FRASIMED](../../fr/frasimed/), a corpus of the benchmark, are the French translations of the 750 training cases, with the projections of their entities.

The corpus is saved in `corpora/distemist/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download DisTEMIST`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks distemist-ner --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/distemist/scripts/run_ner.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@inproceedings{miranda2022overview,
  title={Overview of DisTEMIST at BioASQ: Automatic detection and normalization of diseases from clinical texts: results, methods, evaluation and multilingual resources},
  author={Miranda-Escalada, Antonio and Gascó, Luis and Lima-López, Salvador and Farré-Maduell, Eulàlia and Estrada, Darryl and Nentidis, Anastasios and Krithara, Anastasia and Katsimpras, Georgios and Paliouras, Georgios and Krallinger, Martin},
  booktitle={Working Notes of Conference and Labs of the Evaluation (CLEF) Forum. CEUR Workshop Proceedings},
  year={2022}
}
```
