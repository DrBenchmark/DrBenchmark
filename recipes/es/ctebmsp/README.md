# CT-EBM-SP

CT-EBM-SP (Clinical Trials for Evidence-Based Medicine in Spanish) is a corpus of 1,200 texts about clinical trials in Spanish: 500 abstracts of medical journals, and 700 announcements of the Spanish and European registers of clinical trials. Its version 3 is annotated by hand with entities, with their attributes, with their concepts of the UMLS and with relations.

## Data

The corpus is distributed by its authors on Zenodo: [record 18048413](https://zenodo.org/records/18048413), in the BRAT standoff format. **Its licence is CC BY-NC-SA 4.0**, as the licence file of its archive says: the record of Zenodo says CC BY 4.0, and the stricter one is given here. Its annotation scheme has five groups of entities, and two of them are read, each as a subset:

`umls`, the semantic groups of the UMLS:

| Entity | What it is          | Entities |
|:-------|:--------------------|---------:|
| `ANAT` | Anatomy             |    1,236 |
| `CHEM` | Chemicals and drugs |    8,167 |
| `CONC` | Concepts and ideas  |    3,270 |
| `DEVI` | Devices             |      415 |
| `DISO` | Disorders           |   12,756 |
| `GENE` | Genes               |       64 |
| `LIVB` | Living beings       |    7,688 |
| `PHYS` | Physiology          |    1,314 |
| `PROC` | Procedures          |   18,986 |

`cues`, what expresses a negation or a possibility:

| Entity     | What it is                          | Entities |
|:-----------|:------------------------------------|---------:|
| `Neg_cue`  | A cue of negation, as `no` or `sin` |    2,760 |
| `Spec_cue` | A cue of speculation                |      815 |

- The three other groups of entities, the drug regimens, the temporal expressions and the other entities, are not read. Neither are the attributes of the entities, their concepts and their relations.
- **The entities of the corpus are nested, and a model gives one label to a word.** Of two entities that have a word in common, the longest one is kept: 10,184 of the 64,080 entities of the files are left out, most of them in another entity. The entities of anatomy are the most often in another one: 1,236 of their 6,987 mentions are read. An entity whose words are not next to each other is as many entities as it has fragments. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.
- In `cues`: no two entities of the files have a word in common: every entity is read.

**The splits are the ones of the corpus.** The sentences of a document are all in the split of the document. A subset has a few sentences more than the other one: a sentence does not end in an entity.

|                   |  Train | Validation |  Test |
|:------------------|-------:|-----------:|------:|
| Documents         |    720 |        240 |   240 |
| Sentences, `umls` | 12,644 |      4,200 | 4,183 |
| Sentences, `cues` | 12,711 |      4,214 | 4,201 |

The subsets are saved in `corpora/ctebmsp/umls/` and `corpora/ctebmsp/cues/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download CTEBMSP`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks ctebmsp-ner_umls ctebmsp-ner_cues --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of a task, which can be run from any directory:

```bash
bash recipes/es/ctebmsp/scripts/run_ner_umls.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
bash recipes/es/ctebmsp/scripts/run_ner_cues.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Task 1 - Named Entity Recognition (NER), semantic groups of the UMLS

- **Launcher**: `run_ner_umls.sh` (configuration: `yaml/ner_umls.yaml`, subset `umls`)
- **Metric**: F1

## Task 2 - Named Entity Recognition (NER), cues of negation and of speculation

- **Launcher**: `run_ner_cues.sh` (configuration: `yaml/ner_cues.yaml`, subset `cues`)
- **Metric**: F1

The same Python script as Task 1, with the other subset.

The corpus is in Spanish: its tasks are not tasks of the benchmark, which is in French, and `--tasks all` does not start them. A decoder is asked in Spanish: `prompts/ner_umls.yaml`, `prompts/ner_cues.yaml`.

## Citing the dataset

```bibtex
@dataset{campillos2025ctebmsp,
  title={CT-EBM-SP - Corpus of Clinical Trials for Evidence-Based-Medicine in Spanish (version 3)},
  author={Campillos-Llanos, Leonardo and Valverde-Mateos, Ana and Capllonch-Carrión, Adrián and Zakhir Puig, Sofía and González Quevedo, David and López-Urbán, María Rosa and Hernando-Tundidor, Soledad and Heras, Jónathan},
  year={2025},
  publisher={Zenodo},
  doi={10.5281/zenodo.18048413}
}
```
