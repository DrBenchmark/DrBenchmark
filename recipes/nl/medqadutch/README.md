# MedQA_Dutch

MedQA_Dutch is a Dutch translation of the English questions of MedQA, the questions of the United States Medical Licensing Examination (USMLE), which are clinical cases, with their answers to choose among. **A language model translated them** (GPT 4.1 mini, as its card says).

## Data

The corpus is distributed by its authors on the HuggingFace Hub: [UMCU/MedQA_Dutch](https://huggingface.co/datasets/UMCU/MedQA_Dutch), in one file of JSON lines. **The metadata of its card give `unknown` as its licence**: its authors write there that they found no licence for MedQA, and that they use a permissive CC BY licence, of which they give no version.

**The questions that are read are the ones whose answers are told apart with certainty: 9,715 of the 14,368 questions of the file.** The file does not give the answers of a question one by one: a question ends with a sentence that lists them, separated by commas, and its right answer is written in full. An answer that has a comma cannot be told from two answers. A question is read when its list has five parts, in Dutch and in the English text that the file keeps of it, and when its right answer is exactly one of them.

**The splits are the ones of the toolkit.** The corpus is distributed without splits. Its converter splits the questions that are read, always in the same way: they are put in the order of the SHA-256 of their identifier, and the first 70% are the training set, the next 10% the validation set and the last 20% the test set.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Questions | 6,800 |        972 | 1,943 |

A question has five answers, and one right answer.

The corpus is saved in `corpora/medqadutch/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MedQADutch`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The file is downloaded from the HuggingFace Hub, at one commit of the repository, and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks medqadutch-mcqa --models "CLTL/MedRoBERTa.nl"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/nl/medqadutch/scripts/run_mcqa.sh "CLTL/MedRoBERTa.nl"
```

## Multiple-Choice Question Answering (MCQA)

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`)
- **Metric**: Hamming Score / EMR

The corpus is in Dutch: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Dutch: `prompts/mcqa.yaml`.

## Citing the dataset

```bibtex
@article{jin2021disease,
  title={What disease does this patient have? a large-scale open domain question answering dataset from medical exams},
  author={Jin, Di and Pan, Eileen and Oufattole, Nassim and Weng, Wei-Hung and Fang, Hanyi and Szolovits, Peter},
  journal={Applied Sciences},
  volume={11},
  number={14},
  pages={6421},
  year={2021},
  publisher={MDPI}
}
```
