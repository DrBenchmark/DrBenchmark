# FRASIMED

FRASIMED (French Annotated Resource with Semantic Information for Medical Entities Detection) is a corpus of 2,051 synthetic clinical cases in French, which are the translations of the cases of two Spanish corpora: the annotations of the Spanish cases were projected on the French texts. It has two subsets: CANTEMIST-FR, 1,301 oncological notes annotated with the morphology of tumours, and DISTEMIST-FR, 750 clinical cases annotated with the mentions of diseases.

## Data

The corpus is distributed by its authors on Zenodo, under the licence CC BY 4.0: [record 8355629](https://zenodo.org/records/8355629), in the BRAT standoff format. The benchmark reads one of its two subsets:

| Subset      | What it is                                     | Entity    | Entities |
|:------------|:-----------------------------------------------|:----------|---------:|
| `distemist` | DISTEMIST-FR: 750 clinical cases               | `disease` |    7,886 |

- **CANTEMIST-FR is not read.** Its 1,301 documents are the ones of the corpus [FRACCO](../fracco/), which annotated them again by hand: the benchmark reads them there, in the task `fracco-ner`.
- Of two entities that have a word in common, the longest one is kept: 173 of the 8,059 entities of the files are left out, most of them in another entity. The codes of the entities (SNOMED CT) are not read. The documents are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.

**The splits are the ones of the benchmark.** The corpus is distributed without splits. Its converter splits the documents, always in the same way: they are put in the order of the SHA-256 of their name, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. The sentences of a document are all in the split of the document.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Documents |   525 |         75 |   150 |
| Sentences | 8,534 |      1,227 | 2,602 |

The corpus is saved in `corpora/frasimed/distemist/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download FRASIMED`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from Zenodo and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks frasimed-ner --models "Dr-BERT/DrBERT-7GB"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/fr/frasimed/scripts/run_ner.sh "Dr-BERT/DrBERT-7GB"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

## Citing the dataset

```bibtex
@misc{zaghir2023frasimed,
  title={FRASIMED: a Clinical French Annotated Resource Produced through Crosslingual BERT-Based Annotation Projection},
  author={Jamil Zaghir and Mina Bjelogrlic and Jean-Philippe Goldman and Souka{\"i}na Aananou and Christophe Gaudet-Blavignac and Christian Lovis},
  year={2023},
  eprint={2309.10770},
  archivePrefix={arXiv}
}
```
