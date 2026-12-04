# MedExpQA (Spanish)

MedExpQA is a multilingual benchmark of questions of medical examinations with their answers to choose among, made of the examinations of the Spanish medical residency (MIR) that doctors commented for the CasiMedicos project. It has the same questions in English, French, Italian and Spanish. This recipe is the one of its Spanish questions, the ones of the examinations themselves. The French ones are a task of the benchmark: [recipes/fr/medexpqa/](../../fr/medexpqa/).

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the licence CC BY 4.0: [HiTZ/MedExpQA](https://huggingface.co/datasets/HiTZ/MedExpQA). Its Spanish questions are the subset `es` of the corpus MedExpQA of the catalogue, with the splits of the corpus:

|           | Train | Validation | Test |
|:----------|------:|-----------:|-----:|
| Questions |   434 |         63 |  125 |

- A question has four or five answers, and one right answer: the fifth answer is empty for a question that has four. The explanation that a doctor wrote of the right answer is kept in the column `explanation`: a model does not read it, since it gives the answer.
- **The files have questions twice**: 13 of the 125 questions of the test set, and 7 of the 63 of the validation set, are in the training set too, under another identifier and with the same answers.

The subset is saved in `corpora/medexpqa/es/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MedExpQA --languages es`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the HuggingFace Hub, at one commit of the repository, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks medexpqa-mcqa@es --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/medexpqa/scripts/run_mcqa.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Multiple-Choice Question Answering (MCQA)

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`, subset `es`)
- **Metric**: Hamming Score / EMR

The task is the task `medexpqa-mcqa` of the benchmark in another language of its corpus: its name has this language, and `--tasks all` does not start it. Its script is a copy of the one of the task of the benchmark, and its prompts are in the language of its questions. A decoder is asked in Spanish: `prompts/mcqa.yaml`.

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
