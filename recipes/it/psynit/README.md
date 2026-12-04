# PsyNIT

PsyNIT (Psychiatric NER for ITalian) is a corpus of 100 electronic medical reports in Italian of a research hospital, the IRCCS Centro San Giovanni di Dio Fatebenefratelli of Brescia, which were anonymised by hand and annotated by a psychologist with five types of clinical entities. Four sections of each report are kept: the pharmacological history, the remote pathological history and the active diseases, the cognitive history, and the psychological evaluation.

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the licence CC BY-SA 4.0: [IVN-RIN/PsyNIT](https://huggingface.co/datasets/IVN-RIN/PsyNIT), in one JSON file. The task is the recognition of its five entities:

| Entity                      | What it is                                                 | Entities |
|:----------------------------|:-----------------------------------------------------------|---------:|
| `TRATTAMENTO_FARMACOLOGICO` | A drug, without its dosage                                 |      161 |
| `TEST`                      | A test or a medical examination                            |    1,840 |
| `DIAGNOSI_E_COMORBIDITÀ`    | A disease, the one that the report is about or another one |      777 |
| `SINTOMI_COGNITIVI`         | A cognitive symptom                                        |    2,378 |
| `SINTOMI_NEUROPSICHIATRICI` | A neuropsychiatric symptom                                 |      707 |

- The labels of the file have spaces, which are underscores here: a decoder writes a word and its label on one line.
- **The entities are the ones of the file, with the signs that it puts in them**: 1,037 of the 5,863 entities that are read end with a full stop, which then has the label of the entity. A model that leaves this full stop out of the entity is counted wrong for it.
- Of two entities that have a word in common, the longest one is kept: 25 of the 5,888 entities of the files are left out, most of them in another entity. The sections are made sentences: [drbenchmark/corpus/brat.py](../../../drbenchmark/corpus/brat.py) says how.

**The splits are the ones of the toolkit.** The corpus is distributed without splits. Its converter splits the reports, always in the same way: they are put in the order of the SHA-256 of their name, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set. A report has no name in the file: it is named by its rank there, `report-001`. The sentences of a report are all in the split of the report.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Reports   |    70 |         10 |    20 |
| Sentences | 3,911 |        495 | 1,084 |

The corpus is saved in `corpora/psynit/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download PsyNIT`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The file is downloaded from the HuggingFace Hub, at one commit of the repository, and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks psynit-ner --models "IVN-RIN/bioBIT"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/it/psynit/scripts/run_ner.sh "IVN-RIN/bioBIT"
```

## Named Entity Recognition (NER)

- **Launcher**: `run_ner.sh` (configuration: `yaml/ner.yaml`)
- **Metric**: F1

The corpus is in Italian: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Italian: `prompts/ner.yaml`.

## Citing the dataset

```bibtex
@article{crema2023advancing,
  title={Advancing Italian biomedical information extraction with transformers-based models: Methodological insights and multicenter practical application},
  author={Crema, Claudio and Buonocore, Tommaso Mario and Fostinelli, Silvia and Parimbelli, Enea and Verde, Federico and Fundar{\`o}, Cira and Manera, Marina and Ramusino, Matteo Cotta and Capelli, Marco and Costa, Alfredo and Binetti, Giuliano and Bellazzi, Riccardo and Redolfi, Alberto},
  journal={Journal of Biomedical Informatics},
  volume={148},
  pages={104557},
  year={2023},
  doi={10.1016/j.jbi.2023.104557}
}
```
