# MediQAl

MediQAl is a French medical question answering dataset, made of questions of the French medical examinations in 41 medical subjects. A question gives five answers to choose among, and about four questions in ten are asked about a clinical case, which comes with them. Each question is labelled as a question of understanding or of reasoning.

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the licence CC BY 4.0: [ANR-MALADES/MediQAl](https://huggingface.co/datasets/ANR-MALADES/MediQAl). The benchmark reads two of its three subsets, with their own splits:

| Subset | What a question has       | Train | Validation |  Test |
|:-------|:--------------------------|------:|-----------:|------:|
| `mcqu` | One right answer          | 10,113 |      2,561 | 4,343 |
| `mcqm` | From two to five right answers | 5,767 |      1,466 | 3,384 |

The third subset, `oeq`, has open questions whose short answer is to write, and only a test set: it is not a task for the models of the benchmark.

The corpus is saved in `corpora/mediqal/mcqu/` and `corpora/mediqal/mcqm/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MediQAl`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the repository of the authors, at one commit, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

The launchers can be run from any directory: they find their files from their own location.

```bash
cd recipes/fr/mediqal/
bash run_mcqu.sh "Dr-BERT/DrBERT-7GB"
bash run_mcqm.sh "Dr-BERT/DrBERT-7GB"
```

Or, from the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks mediqal-mcqa_mcqu mediqal-mcqa_mcqm --models "Dr-BERT/DrBERT-7GB"
```

A model reads the clinical case of a question, when it has one, the question and its five answers, in one text.

## Task 1 - Find the right answer of a question among the five proposed. (Multiple-choice question answering - MCQA, one answer)

- **Launcher**: `run_mcqu.sh` (configuration: `yaml/mcqu.yaml`)
- **Classes**: the five answers, `a` to `e`
- **Metric**: accuracy, the proportion of the questions whose answer is the right one. It is their Exact Match Ratio (EMR), and their Hamming score too for a model that gives one answer to a question, as an encoder does: a decoder that names several answers is wrong for the accuracy.

## Task 2 - Find the set of right answers of a question among the five proposed. (Multiple-choice question answering - MCQA, several answers)

- **Launcher**: `run_mcqm.sh` (configuration: `yaml/mcqm.yaml`)
- **Classes**: the 26 sets of two to five answers, `ab` to `abcde`
- **Metrics**: Hamming score and Exact Match Ratio (EMR)

## Citing the dataset

```bibtex
@article{bazoge2026mediqal,
  title={MediQAl: A French Medical Question Answering Dataset for Knowledge and Reasoning Evaluation},
  author={Bazoge, Adrien},
  journal={Scientific Data},
  year={2026},
  publisher={Nature Publishing Group UK London}
}
```
