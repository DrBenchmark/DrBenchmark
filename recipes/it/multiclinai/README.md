# MultiClinAI (Italian)

MultiClinAI (Multilingual Clinical Entity Annotation Projection and Extraction) is the corpus of the shared task of this name of the workshop SMM4H-HeaRD 2026: 1,258 clinical cases in Spanish with the mentions of diseases, of symptoms and of procedures, and the same cases in six other languages. [recipes/es/multiclinai/](../../es/multiclinai/) describes the corpus. This recipe is the one of its Italian cases: translations of the Spanish ones, on which the annotations were projected.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 19334278](https://zenodo.org/records/19334278), with the text files of the cases and a table of their entities for each entity. Its Italian cases are subsets of the corpus MultiClinAI of the catalogue, one for each entity:

| Subset         | Entity      | What it is                            | Entities |
|:---------------|:------------|:--------------------------------------|---------:|
| `disease_it`   | `DISEASE`   | A disease                             |   25,325 |
| `symptom_it`   | `SYMPTOM`   | A symptom, a sign or a finding        |   27,761 |
| `procedure_it` | `PROCEDURE` | A diagnostic or therapeutic procedure |   26,814 |

- **The Italian cases are translations of the Spanish ones**: the authors of the corpus translated the cases and, on their own, the mentions that are annotated in them, by machine (DeepL), found the translated mentions in the translated cases, and had bilingual clinical experts validate the result. The text of a case differs a little from one entity to the other.
- The cases are the ones of other corpora of the catalogue, in other splits: [recipes/es/multiclinai/](../../es/multiclinai/) says which ones. The 508 cases of cardiology are the ones of the validation and test sets of `multicardioner-ner_drug@it`.
- Of two entities that have a word in common, the longest one is kept: 1,582 of the 81,482 entities of the files are left out, most of them in another entity (834 of the 26,159 mentions of diseases, 168 of the 27,929 mentions of symptoms, signs and findings, 580 of the 27,394 mentions of clinical procedures). The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- **The archive is 3.1 GB, and has 1.4 million files**, most of them the texts of the test and background sets of the task. The files that are unpacked are the ones of the annotated training sets, about 50,000 of them, and the archive is downloaded once for the subsets that a command saves.

**The splits are the ones of the toolkit.** Only the training set of the task has its annotations: its test set is distributed as texts alone. The converter splits the 1,258 cases of the training set, always in the same way: their numbers are put in the order of their SHA-256, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. A case is in the same split for every entity and in every language. The sentences of a document are all in the split of the document.

|                           |  Train | Validation |  Test |
|:--------------------------|-------:|-----------:|------:|
| Clinical cases            |    880 |        126 |   252 |
| Sentences, `disease_it`   | 33,608 |      5,006 | 9,611 |
| Sentences, `symptom_it`   | 33,562 |      5,003 | 9,598 |
| Sentences, `procedure_it` | 33,581 |      5,002 | 9,596 |

The subsets are saved in `corpora/multiclinai/disease_it/`, `corpora/multiclinai/symptom_it/` and `corpora/multiclinai/procedure_it/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download MultiClinAI --languages it`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks multiclinai-ner_disease@it multiclinai-ner_symptom@it multiclinai-ner_procedure@it --models "IVN-RIN/bioBIT"
```

Or with the launcher of a task, which can be run from any directory:

```bash
bash recipes/it/multiclinai/scripts/run_ner_disease.sh "IVN-RIN/bioBIT"
bash recipes/it/multiclinai/scripts/run_ner_symptom.sh "IVN-RIN/bioBIT"
bash recipes/it/multiclinai/scripts/run_ner_procedure.sh "IVN-RIN/bioBIT"
```

## Task 1 - Named Entity Recognition (NER), diseases

- **Launcher**: `run_ner_disease.sh` (configuration: `yaml/ner_disease.yaml`, subset `disease_it`)
- **Metric**: F1

## Task 2 - Named Entity Recognition (NER), symptoms, signs and findings

- **Launcher**: `run_ner_symptom.sh` (configuration: `yaml/ner_symptom.yaml`, subset `symptom_it`)
- **Metric**: F1

The same Python script as Task 1, with another subset.

## Task 3 - Named Entity Recognition (NER), clinical procedures

- **Launcher**: `run_ner_procedure.sh` (configuration: `yaml/ner_procedure.yaml`, subset `procedure_it`)
- **Metric**: F1

The same Python script as Task 1, with another subset.

The tasks are the tasks of the Spanish corpus in another language of this corpus: their names have this language. Their script is a copy of the one of the Spanish tasks, and their prompts are in the language of their texts. A decoder is asked in Italian: `prompts/ner_disease.yaml`, `prompts/ner_symptom.yaml`, `prompts/ner_procedure.yaml`.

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
