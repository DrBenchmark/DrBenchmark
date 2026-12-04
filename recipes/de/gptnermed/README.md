# GPTNERMED

GPTNERMED is a corpus of 9,845 sentences in German, as the ones of clinical notes about medications, that a language model wrote with their annotations (GPT NeoX, as its repository says): the drugs, the doses and the diagnoses that they name. **The sentences and their annotations were not checked by medical professionals**: as its authors say, the corpus is not a gold standard.

## Data

The corpus is distributed by its authors on GitHub: [frankkramer-lab/GPTNERMED](https://github.com/frankkramer-lab/GPTNERMED), in one file of JSON lines. **Neither this repository nor the one of the HuggingFace Hub, `jfrei/GPTNERMED`, says its licence.** The task is the recognition of its three entities:

| Entity       | What it is                        | Entities |
|:-------------|:----------------------------------|---------:|
| `Medikation` | A drug                            |    9,863 |
| `Dosis`      | A dose, a strength or a frequency |    7,544 |
| `Diagnose`   | A diagnosis                       |    5,988 |

- A line of the file is an example: a sentence with the positions of its entities, which is not cut again. Its words are the ones of [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py), with one label for each of them.
- Of two entities that have a word in common, the longest one is kept: 16 of the 23,411 entities of the file are left out.
- The repository also has thirty sentences that were annotated by hand, with other entities: they are not read.

**The splits are the ones of the toolkit.** The corpus is distributed without splits. Its converter splits the sentences, always in the same way: they are put in the order of the SHA-256 of their words, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. A sentence that the file has several times, with the same words, is in one split. The loading script of the HuggingFace Hub draws other splits, with a random generator.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Sentences | 6,890 |        985 | 1,970 |

The corpus is saved in `corpora/gptnermed/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download GPTNERMED`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The file is downloaded from GitHub, at one commit of the repository, and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks gptnermed-ner --models "SCAI-BIO/bio-gottbert-base"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/de/gptnermed/scripts/run_ner.sh "SCAI-BIO/bio-gottbert-base"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in German: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in German: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@article{FREI2023104478,
  title = {Annotated dataset creation through large language models for non-english medical NLP},
  journal = {Journal of Biomedical Informatics},
  volume = {145},
  pages = {104478},
  year = {2023},
  issn = {1532-0464},
  doi = {https://doi.org/10.1016/j.jbi.2023.104478},
  url = {https://www.sciencedirect.com/science/article/pii/S1532046423001995},
  author = {Johann Frei and Frank Kramer}
}
```
