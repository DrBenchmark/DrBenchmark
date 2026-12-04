# FRACCO

FRACCO (French Annotated Corpus for Clinical Oncology) is a corpus of 1,301 synthetic clinical cases of oncology in French: the cases of the Spanish corpus CANTEMIST, which were translated for the corpus FRASIMED, annotated again by hand. The annotations are the entities that the International Classification of Diseases for Oncology (ICD-O-3) codes: the morphology of a tumour, its site and its histological differentiation, each with its code.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 17284817](https://zenodo.org/records/17284817), in the BRAT standoff format. The benchmark reads the three entities that its authors trained their models on:

| Entity            | What it is                              | Entities |
|:------------------|:----------------------------------------|---------:|
| `morphologie`     | The morphology of a tumour              |   26,446 |
| `topographie`     | The site of a tumour                    |   18,896 |
| `differenciation` | The histological differentiation        |    1,055 |

- The fourth label of the files, `expression_CIM`, is the whole expression that a code is given to: it covers the other entities, and is not read. The codes are not read either.
- An entity whose words are not next to each other is as many entities as it has fragments, and of two entities that have a word in common, the longest one is kept: one entity of the files is left out. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.

**The splits are the ones of the benchmark.** The corpus is distributed without splits. Its converter splits the documents, always in the same way: they are put in the order of the SHA-256 of their name, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. The sentences of a document are all in the split of the document.

|           |  Train | Validation |   Test |
|:----------|-------:|-----------:|-------:|
| Documents |    910 |        130 |    261 |
| Sentences | 39,521 |      5,556 | 11,174 |

The corpus is saved in `corpora/fracco/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download FRACCO`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

The documents of FRACCO are also the ones of the subset CANTEMIST-FR of the corpus [FRASIMED](../frasimed/), where their annotations were projected from the Spanish ones: the benchmark reads them here.

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks fracco-ner --models "Dr-BERT/DrBERT-7GB"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/fr/fracco/scripts/run_ner.sh "Dr-BERT/DrBERT-7GB"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The training set is much larger than the ones of the other tasks that label words: the task is trained for 5 epochs, as the models of its authors were.

## Citing the dataset

```bibtex
@dataset{pignat2025fracco,
  title={FRACCO dataset - ICD-O standardised annotation for French oncology NLP},
  author={Pignat, Johann and Vucetic, Milena and Gaudet-Blavignac, Christophe and Zaghir, Jamil and Stettler, Amandine and Amrein, Fanny and Bonjour, Jonatan and Goldman, Jean-Philippe and Lovis, Christian and Michielin, Olivier and Bjelogrlic, Mina},
  year={2025},
  publisher={Zenodo},
  doi={10.5281/zenodo.17284817}
}
```
