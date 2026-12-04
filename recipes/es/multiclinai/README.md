# MultiClinAI

MultiClinAI (Multilingual Clinical Entity Annotation Projection and Extraction) is the corpus of the shared task of this name of the workshop SMM4H-HeaRD 2026: 1,258 clinical cases in Spanish with the mentions of diseases, of symptoms and of procedures that were annotated by hand in them, and the same cases in Czech, Dutch, English, Italian, Romanian and Swedish. For these languages, the authors of the corpus translated the cases and, on their own, the mentions that are annotated in them, by machine (DeepL), found the translated mentions in the translated cases, and had bilingual clinical experts validate the result.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 19334278](https://zenodo.org/records/19334278), with the text files of the cases and a table of their entities for each entity. A subset is the cases with the mentions of one entity:

| Subset      | Entity      | What it is                            | Entities |
|:------------|:------------|:--------------------------------------|---------:|
| `disease`   | `DISEASE`   | A disease                             |   25,861 |
| `symptom`   | `SYMPTOM`   | A symptom, a sign or a finding        |   28,991 |
| `procedure` | `PROCEDURE` | A diagnostic or therapeutic procedure |   27,762 |

- **The cases are the ones of other corpora of the catalogue**: the 750 training cases of [DisTEMIST](../distemist/), [SympTEMIST](../symptemist/) and [MedProcNER](../medprocner/), whose cases are the same, and the 508 cases of cardiology of [MultiCardioNER](../multicardioner/), its validation and test sets. The splits are not the ones of these corpora: the training set here has 176 of the 250 test cases of MultiCardioNER, and the test set here has 149 training cases of the three other corpora and 103 cases of the validation and test sets of MultiCardioNER.
- Of two entities that have a word in common, the longest one is kept: 893 of the 83,507 entities of the files are left out, most of them in another entity (435 of the 26,296 mentions of diseases, 83 of the 29,074 mentions of symptoms, signs and findings, 375 of the 28,137 mentions of clinical procedures). The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- **The archive is 3.1 GB, and has 1.4 million files**, most of them the texts of the test and background sets of the task. The files that are unpacked are the ones of the annotated training sets, about 50,000 of them, and the archive is downloaded once for the subsets that a command saves.

**The splits are the ones of the toolkit.** Only the training set of the task has its annotations: its test set is distributed as texts alone. The converter splits the 1,258 cases of the training set, always in the same way: their numbers are put in the order of their SHA-256, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. A case is in the same split for every entity and in every language. The sentences of a document are all in the split of the document.

|                        |  Train | Validation |  Test |
|:-----------------------|-------:|-----------:|------:|
| Clinical cases         |    880 |        126 |   252 |
| Sentences, `disease`   | 33,713 |      5,033 | 9,596 |
| Sentences, `symptom`   | 33,651 |      5,030 | 9,586 |
| Sentences, `procedure` | 33,691 |      5,024 | 9,584 |

**Other languages.** The corpus has the same cases in Czech, Dutch, English, Italian, Romanian and Swedish: the subsets `disease_it`, `symptom_nl` and the like, which `python -m drbenchmark.corpus.cli download MultiClinAI --languages it nl` saves. A task reads them under its name followed by the language, `multiclinai-ner_disease@it`: the Italian and Dutch ones have their recipes in [recipes/it/multiclinai/](../../it/multiclinai/) and [recipes/nl/multiclinai/](../../nl/multiclinai/), with prompts in their language, and the other ones have the files of this recipe: a decoder is then asked in Spanish, unless a prompt is given.

The subsets are saved in `corpora/multiclinai/disease/`, `corpora/multiclinai/symptom/` and `corpora/multiclinai/procedure/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download MultiClinAI`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks multiclinai-ner_disease multiclinai-ner_symptom multiclinai-ner_procedure --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of a task, which can be run from any directory:

```bash
bash recipes/es/multiclinai/scripts/run_ner_disease.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
bash recipes/es/multiclinai/scripts/run_ner_symptom.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
bash recipes/es/multiclinai/scripts/run_ner_procedure.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Task 1 - Named Entity Recognition (NER), diseases

- **Launcher**: `run_ner_disease.sh` (configuration: `yaml/ner_disease.yaml`, subset `disease`)
- **Metric**: F1

## Task 2 - Named Entity Recognition (NER), symptoms, signs and findings

- **Launcher**: `run_ner_symptom.sh` (configuration: `yaml/ner_symptom.yaml`, subset `symptom`)
- **Metric**: F1

The same Python script as Task 1, with another subset.

## Task 3 - Named Entity Recognition (NER), clinical procedures

- **Launcher**: `run_ner_procedure.sh` (configuration: `yaml/ner_procedure.yaml`, subset `procedure`)
- **Metric**: F1

The same Python script as Task 1, with another subset.

The corpus is in Spanish: its tasks are not tasks of the benchmark, which is in French, and `--tasks all` does not start them. A decoder is asked in Spanish: `prompts/ner_disease.yaml`, `prompts/ner_symptom.yaml`, `prompts/ner_procedure.yaml`.

## Citing the dataset

```bibtex
@inproceedings{donoso-etal-2026-multiclinai,
  title={The {M}ulti{C}lin{AI} Shared Task on Multilingual Clinical Corpus Construction and Concept Extraction: Systems, Evaluation, and Datasets},
  author={Donoso, Fernando Gallego and Lima-Lopez, Salvador and Rosell, Judith and Farr{\'e}-Maduel, Eul{\`a}lia and Krallinger, Martin},
  booktitle={Proceedings of the 11th Social Media Mining for Health Research and Applications ({SMM}4{H}-{H}ea{RD} 2026) Workshop and Shared Tasks},
  year={2026},
  address={San Diego, United States},
  publisher={Association for Computational Linguistics},
  url={https://aclanthology.org/2026.smm4h-1.49/},
  doi={10.18653/v1/2026.smm4h-1.49},
  pages={309--331}
}

@dataset{lima2026multiclinai,
  title={MultiClinAI corpus: Multilingual Clinical Entity Annotation Projection and Extraction},
  author={Lima L{\'o}pez, Salvador and Rosell, Judith and Rodr{\'i}guez Miret, Jan and Gallego-Donoso, Fernando and Krallinger, Martin},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.19334278}
}
```
