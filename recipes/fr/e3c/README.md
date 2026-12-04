# E3C

E3C is a freely available multilingual corpus (English, French, Italian, Spanish, and Basque) of semantically annotated clinical narratives to allow for the linguistic analysis, benchmarking, and training of information extraction systems. It consists of two types of annotations: (i) clinical entities (e.g., pathologies), (ii) temporal information and factuality (e.g., events). Researchers can use the benchmark training and test splits of our corpus to develop and test their own models.

The benchmark uses the French part of the corpus. The other languages are tasks of their own, named with their language: [see below](#other-languages).

## Data

The corpus is hosted on the HuggingFace Hub: [DrBenchmark/E3C](https://huggingface.co/datasets/DrBenchmark/E3C). The recipe uses the two French subsets, one per type of annotation. Each example is a sentence:

| Subset            | Task                                         | Train | Validation |  Test |
|:------------------|:---------------------------------------------|------:|-----------:|------:|
| `French_clinical` | Task 1 - Clinical entities                   | 2,087 |        302 | 1,109 |
| `French_temporal` | Task 2 - Temporal information and factuality |   776 |        111 |   222 |

The original corpus does not come with predefined subsets. For `French_clinical`, the training and validation sets are taken from the layer 2 of the corpus and the test set is the whole layer 1. For `French_temporal`, the layer 1 is randomly split into 70% for training, 10% for validation and 20% for test.

The subsets are saved in `corpora/e3c/<subset>/`, at the root of the repository, where the runs read them: by `python -m drbenchmark.corpus.cli download E3C`, or by the first run that reads them when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: they have to be saved first.

## Run Training

The launcher can be run from any directory: it finds its files from its own location. Its second argument is the subset.

```bash
cd recipes/fr/e3c/
bash run_ner.sh "Dr-BERT/DrBERT-7GB" "French_clinical"
bash run_ner.sh "Dr-BERT/DrBERT-7GB" "French_temporal"
```

Or, from the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks e3c-ner_clinical e3c-ner_temporal --models "Dr-BERT/DrBERT-7GB"
```

## Other languages

The dataset of the Hub has the same two subsets in Basque, English, Italian and Spanish. Each of them is a task, named with the code of its language after the name of the French task: it has the script and the YAML file of this recipe, and its runs, its models and its scores are its own.

| Language | Tasks                                            | Subsets                                 | Train (clinical / temporal) | Validation | Test          |
|:---------|:-------------------------------------------------|:----------------------------------------|----------------------------:|-----------:|--------------:|
| Basque   | `e3c-ner_clinical@eu`, `e3c-ner_temporal@eu`     | `Basque_clinical`, `Basque_temporal`    |               1,392 / 2,188 |  202 / 312 |   3,126 / 626 |
| English  | `e3c-ner_clinical@en`, `e3c-ner_temporal@en`     | `English_clinical`, `English_temporal`  |               2,510 / 1,064 |  363 / 152 |   1,520 / 304 |
| Italian  | `e3c-ner_clinical@it`, `e3c-ner_temporal@it`     | `Italian_clinical`, `Italian_temporal`  |                 2,128 / 802 |  308 / 114 |   1,146 / 230 |
| Spanish  | `e3c-ner_clinical@es`, `e3c-ner_temporal@es`     | `Spanish_clinical`, `Spanish_temporal`  |                 2,050 / 793 |  297 / 114 |   1,134 / 227 |

The sizes are the ones that the card of the dataset gives. The entities are the ones of the French subsets. These subsets are not saved with the French ones: `python -m drbenchmark.corpus.cli download E3C --languages en it` saves the English and the Italian ones.

```bash
# A model that is trained and tested in English
python -m drbenchmark.train.cli --tasks e3c-ner_clinical@en --models "Dr-BERT/DrBERT-7GB"
# A model that is trained in French, and tested in French, in English and in Italian
python -m drbenchmark.train.cli --tasks e3c-ner_clinical --models "Dr-BERT/DrBERT-7GB" --test e3c-ner_clinical@en e3c-ner_clinical@it
# The launcher, with the subset of the language
bash recipes/fr/e3c/run_ner.sh "Dr-BERT/DrBERT-7GB" "English_clinical"
```

A decoder is asked the prompts of this recipe, `prompts/ner.yaml`, which are written in French and say that the texts are French: a prompt for another language is added to this file under another name, and chosen with `--prompt`.

## Task 1 - Clinical entities

**Entities** : `O`, `B-CLINENTITY` and `I-CLINENTITY`

- **Launcher**: `run_ner.sh` with the subset `French_clinical` (configuration: `yaml/ner.yaml`)
- **Metric**: SeqEval F1
- **Reference result**: 54.45 for `Dr-BERT/DrBERT-7GB` (average of 4 runs, reported in Table 6 of the [DrBenchmark paper](https://hal.science/hal-04470938))

## Task 2 - Temporal information and factuality

**Entities** : `O`, `B-EVENT`, `B-ACTOR`, `B-BODYPART`, `B-TIMEX3`, `B-RML`, `I-EVENT`, `I-ACTOR`, `I-BODYPART`, `I-TIMEX3` and `I-RML`

- **Launcher**: `run_ner.sh` with the subset `French_temporal` (configuration: `yaml/ner.yaml`)
- **Metric**: SeqEval F1
- **Reference result**: 81.48 for `Dr-BERT/DrBERT-7GB` (average of 4 runs, reported in Table 6 of the [DrBenchmark paper](https://hal.science/hal-04470938))

## Citing the dataset

```bibtex
@article{Magnini2020TheEP,
  title={The E3C Project: Collection and Annotation of a Multilingual Corpus of Clinical Cases},
  author={Bernardo Magnini and Bego{\~n}a Altuna and Alberto Lavelli and Manuela Speranza and Roberto Zanoli},
  journal={Proceedings of the Seventh Italian Conference on Computational Linguistics CLiC-it 2020},
  year={2020}
}
```
