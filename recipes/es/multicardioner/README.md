# MultiCardioNER

MultiCardioNER (Multilingual Adaptation of Clinical NER Systems to the Cardiology Domain) is the corpus of the track of this name of BioASQ 2024: models that are trained on clinical cases of several medical specialities are evaluated on CardioCCC, 508 clinical cases of cardiology, which were annotated by hand with the mentions of diseases and of drugs. The cases are Spanish ones, and the track of the drugs has them in English and in Italian too.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 11368861](https://zenodo.org/records/11368861), in the BRAT standoff format. Each of its two subsets has the annotations of a track, which has one entity:

| Subset    | Track | Entity       | What it is | Entities |
|:----------|:------|:-------------|:-----------|---------:|
| `disease` | 1     | `ENFERMEDAD` | A disease  |   28,411 |
| `drug`    | 2     | `FARMACO`    | A drug     |    7,004 |

- **The training set is not made of cases of cardiology**: it has 1,000 clinical cases of several specialities, the ones of [DisTEMIST](../distemist/), with their annotations of diseases for the first track and with the ones of the corpus DrugTEMIST for the second. The validation and test sets are the cases of CardioCCC.
- **The training set has the test sets of other corpora of the catalogue.** Its 1,000 cases are the training and the test cases of DisTEMIST together, with their annotations: a model that is trained on these tasks has read the test set of `distemist-ner` with its labels. [SympTEMIST](../symptemist/), [MedProcNER](../medprocner/), [PharmaCoNER](../pharmaconer/), [MEDDOCAN](../meddocan/) and [CodiEsp](../codiesp/) annotate the same 1,000 cases: it has read the texts of their test sets too.
- The codes of the entities are not read.
- Of two entities that have a word in common, the longest one is kept: 485 of the 28,896 entities of the files are left out, most of them in another entity. In `drug`: of two entities that have a word in common, the longest one is kept: one entity of the files is left out. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.

**The splits are the ones of the corpus.** The sentences of a document are all in the split of the document. The cases of cardiology are longer than the ones of the training set.

|                      |  Train | Validation |   Test |
|:---------------------|-------:|-----------:|-------:|
| Documents            |  1,000 |        258 |    250 |
| Sentences, `disease` | 16,541 |     19,730 | 16,217 |
| Sentences, `drug`    | 16,555 |     19,751 | 16,231 |

**Other languages.** The second track has the same cases in English and in Italian: its authors translated the cases by machine, projected the annotations on the translations, and had clinicians who are native speakers revise them. They are the subsets `drug_en` and `drug_it`, which `python -m drbenchmark.corpus.cli download MultiCardioNER --languages en it` saves. A task reads them under its name followed by the language, `multicardioner-ner_drug@en` and `multicardioner-ner_drug@it`: the Italian one has its recipe in [recipes/it/multicardioner/](../../it/multicardioner/), with a prompt in Italian, and the English one has the files of this recipe: a decoder is then asked in Spanish, unless a prompt is given.

The subsets are saved in `corpora/multicardioner/disease/` and `corpora/multicardioner/drug/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download MultiCardioNER`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks multicardioner-ner_disease multicardioner-ner_drug --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of a task, which can be run from any directory:

```bash
bash recipes/es/multicardioner/scripts/run_ner_disease.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
bash recipes/es/multicardioner/scripts/run_ner_drug.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Track 1 - Named Entity Recognition (NER), diseases

- **Launcher**: `run_ner_disease.sh` (configuration: `yaml/ner_disease.yaml`, subset `disease`)
- **Metric**: F1

## Track 2 - Named Entity Recognition (NER), drugs

- **Launcher**: `run_ner_drug.sh` (configuration: `yaml/ner_drug.yaml`, subset `drug`)
- **Metric**: F1

The same Python script as Track 1, with the other subset.

The corpus is in Spanish: its tasks are not tasks of the benchmark, which is in French, and `--tasks all` does not start them. A decoder is asked in Spanish: `prompts/ner_disease.yaml`, `prompts/ner_drug.yaml`.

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
