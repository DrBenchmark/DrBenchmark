# MedExpQA

MedExpQA is a multilingual benchmark for medical question answering, made of the commented examinations of the Spanish medical residency (MIR) of the Antidote CasiMedicos dataset: each question comes with the explanation that medical doctors wrote of its right answer. The questions are parallel in English, French, Italian and Spanish.

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the licence CC BY 4.0: [HiTZ/MedExpQA](https://huggingface.co/datasets/HiTZ/MedExpQA). The benchmark reads its French part, with its own splits:

| Train | Validation | Test |
|------:|-----------:|-----:|
|   434 |         63 |  125 |

A question is a clinical case with what is asked about it, and has four or five answers, of which one is right: a bit more than half of the questions have four answers, and their fifth one is empty. The explanation of the right answer is kept in the column `explanation` of the corpus. A model does not read it: it gives the answer.

The corpus is saved in `corpora/medexpqa/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MedExpQA`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the repository of the authors, at one commit, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks medexpqa-mcqa --models "Dr-BERT/DrBERT-7GB"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/fr/medexpqa/run_mcqa.sh "Dr-BERT/DrBERT-7GB"
```

## Find the right answer of a question among the ones proposed. (Multiple-choice question answering - MCQA, one answer)

A model reads the question and its answers, in one text.

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`)
- **Classes**: the five answers, `a` to `e`
- **Metric**: accuracy, the proportion of the questions whose answer is the right one. It is their Exact Match Ratio (EMR), and their Hamming score too for a model that gives one answer to a question, as an encoder does: a decoder that names several answers is wrong for the accuracy.

## Citing the dataset

```bibtex
@article{ALONSO2024102938,
  title = {MedExpQA: Multilingual benchmarking of Large Language Models for Medical Question Answering},
  journal = {Artificial Intelligence in Medicine},
  volume = {155},
  pages = {102938},
  year = {2024},
  issn = {0933-3657},
  doi = {10.1016/j.artmed.2024.102938},
  url = {https://www.sciencedirect.com/science/article/pii/S0933365724001805},
  author = {Iñigo Alonso and Maite Oronoz and Rodrigo Agerri},
}
```
