# FrBMedQA

FrBMedQA is a French biomedical question answering dataset in the cloze style, made automatically from the biomedical articles of the French Wikipedia. An example is a passage and the sentence that follows it, in which a biomedical entity is missing: the answer is one of the entities of the example, which an annotator found in the texts.

## Data

The corpus is read in a repository of the HuggingFace Hub, under the licence CC BY 4.0: [abdellahennajari/FrBMedQA](https://huggingface.co/datasets/abdellahennajari/FrBMedQA), in its files `FrBMedQA/Setting_a/`. The repository is not the one of the authors of the paper, and its files do not have the number of examples that the paper gives.

| Train  | Validation |  Test |
|-------:|-----------:|------:|
| 16,310 |      1,776 | 1,755 |

- **The entities have their names.** In the files, an entity is a number in the texts (`@entity3`), and its name is in a list. The benchmark writes the names in the texts. The names are the ones of a terminology: `l'Épiderme, le @placeholder et l'hypoDerme`. In 13 examples, the number of an entity is followed by digits of the text, which are kept: in an example that has six entities, `@entity33` is the entity 3 and the digit 3, `Vitamine D3`.
- **An example is kept once.** The files have 18,430, 2,304 and 2,303 examples, but the same example is there several times, and a fifth of the examples of the validation and test sets are also in the training set. An example is left out when it is already in its set, in the training set or, for the test set, in the validation set.
- The other directory of the repository, `Setting_b`, has the same 19,841 examples in other splits: it is not read.

The columns of an example are its identifier (`id`), its passage (`passage`), its question, where `@placeholder` stands for the missing entity (`question`), the names of its candidates, separated by ` | ` (`candidates`), and the number of the right candidate, from 0 (`answer`).

The corpus is saved in `corpora/frbmedqa/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download FrBMedQA`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the repository, at one commit, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks frbmedqa-mcqa --models "Dr-BERT/DrBERT-7GB"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/fr/frbmedqa/run_mcqa.sh "Dr-BERT/DrBERT-7GB"
```

## Find the entity that is missing in a sentence, among the entities of the example. (Multiple-choice question answering - MCQA, one answer)

A model reads the question, the candidates, each after its number, and the passage, in one text, and gives the number of the right candidate: one of 39 classes, since an example has from 2 to 39 candidates, and 6 on average. The missing entity is written as the token of a masked word of the model.

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`)
- **Metric**: accuracy, the proportion of the questions whose answer is the right one. A model gives one candidate to a question: it is also the Hamming score and the Exact Match Ratio (EMR) of these questions.

The first candidates are the right ones more often than the other ones: a model that always gives the candidate 0 is right for 38.5% of the test set.

## Citing the dataset

```bibtex
@article{kaddari2022frbmedqa,
  title={FrBMedQA: the first French biomedical question answering dataset},
  author={Kaddari, Zakaria and Bouchentouf, Toumi},
  journal={IAES International Journal of Artificial Intelligence},
  volume={11},
  number={4},
  pages={1588--1595},
  year={2022},
  doi={10.11591/ijai.v11.i4.pp1588-1595}
}
```
