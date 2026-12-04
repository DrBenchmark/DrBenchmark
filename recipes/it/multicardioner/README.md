# MultiCardioNER (Italian)

MultiCardioNER (Multilingual Adaptation of Clinical NER Systems to the Cardiology Domain) is the corpus of the track of this name of BioASQ 2024, on the recognition of the mentions of diseases and of drugs in clinical cases of cardiology. Its cases are Spanish ones: [recipes/es/multicardioner/](../../es/multicardioner/) describes the corpus. Its track of the drugs has the same cases in Italian: its authors translated the cases by machine, projected the annotations on the translations, and had clinicians who are native speakers revise them. This recipe is the one of this Italian part.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 11368861](https://zenodo.org/records/11368861), in the BRAT standoff format. Its Italian part is the subset `drug_it` of the corpus MultiCardioNER of the catalogue, which has one entity:

| Entity    | What it is | Entities |
|:----------|:-----------|---------:|
| `FARMACO` | A drug     |    7,165 |

- **The training set is not made of cases of cardiology**: it has the Italian versions of 1,000 clinical cases of several medical specialities, and the validation and test sets the ones of the 508 cases of cardiology of CardioCCC.
- The 508 cases of cardiology are cases of `multiclinai-ner_disease@it` and of the other Italian tasks of [MultiClinAI](../multiclinai/) too, in other splits: a model that is trained on one of these corpora has read cases of the test set of the other.
- Of two entities that have a word in common, the longest one is kept: 28 of the 7,193 entities of the files are left out, most of them in another entity. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.

**The splits are the ones of the corpus.** The sentences of a document are all in the split of the document.

|           |  Train | Validation |   Test |
|:----------|-------:|-----------:|-------:|
| Documents |  1,000 |        258 |    250 |
| Sentences | 16,405 |     19,748 | 16,234 |

The subset is saved in `corpora/multicardioner/drug_it/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MultiCardioNER --languages it`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks multicardioner-ner_drug@it --models "IVN-RIN/bioBIT"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/it/multicardioner/scripts/run_ner_drug.sh "IVN-RIN/bioBIT"
```

## Named Entity Recognition (NER), drugs

- **Launcher**: `run_ner_drug.sh` (configuration: `yaml/ner_drug.yaml`, subset `drug_it`)
- **Metric**: F1

The task is the task `multicardioner-ner_drug` of the Spanish corpus in another language of this corpus: its name has this language. Its script is a copy of the one of the Spanish task, and its prompts are in the language of its texts. A decoder is asked in Italian: `prompts/ner_drug.yaml`.

## Citing the dataset

```bibtex
@dataset{lima2024multicardioner,
  title={MultiCardioNER Corpus: Multilingual Adaptation of Clinical NER Systems to the Cardiology Domain},
  author={Lima-L{\'o}pez, Salvador and Farr{\'e}-Maduell, Eul{\`a}lia and Rodr{\'i}guez-Miret, Jan and Krallinger, Martin},
  year={2024},
  publisher={Zenodo},
  doi={10.5281/zenodo.11368861}
}
```
