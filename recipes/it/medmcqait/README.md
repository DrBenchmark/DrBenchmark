# MedMCQA-it

MedMCQA-it is the Italian translation of MedMCQA: the questions of the entrance examinations of the Indian medical schools (AIIMS and NEET PG), in twenty-one medical subjects, with their answers to choose among.

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the licence CC BY 4.0: [NLP-FBK/medmcqa-it](https://huggingface.co/datasets/NLP-FBK/medmcqa-it), in one Parquet file for each split.

**The test set is the validation set of the corpus, and the task has no validation set.** The questions of the test set of MedMCQA have no answers, in this corpus as in the English one: they are not read, and the model is tested on the validation set, as in most evaluations on MedMCQA. A run that fine-tunes a model keeps the model of its last epoch: [docs/train.md](../../../docs/train.md).

|           |   Train |  Test |
|:----------|--------:|------:|
| Questions | 182,822 | 4,183 |

- A question has four answers, and one right answer. The column `subject` is the medical subject of the question. Eighteen answers of the files are empty texts, and four questions of the training set have one of them as their right answer.
- **The questions were translated automatically**: a language model translated each question with its answers (Qwen 2.5 72B, as the paper of the corpus says), and the translations were checked by translating them back. The English texts, which the files have too, are not read.
- **Some texts keep a leftover of what the translation was asked with**: `/no_pensiero`, `/no_think` and the like, at the end of a question or of an answer. About 3.5% of the questions of the training set have one, and 136 of the 4,183 questions of the test set. The texts are read as the files have them.
- The training set is large: a run reads a part of it with `--train_ratio`, or a number of its questions with `--max_train_samples`.

The corpus is saved in `corpora/medmcqait/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MedMCQAit`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the HuggingFace Hub, at one commit of the repository, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks medmcqait-mcqa --models "IVN-RIN/bioBIT"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/it/medmcqait/scripts/run_mcqa.sh "IVN-RIN/bioBIT"
```

## Multiple-Choice Question Answering (MCQA)

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`)
- **Metric**: Hamming Score / EMR

The corpus is in Italian: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Italian: `prompts/mcqa.yaml`.

## Citing the dataset

```bibtex
@inproceedings{ferrazzi-etal-2026-multilingual,
  title={Multilingual Medical Reasoning for Question Answering with Large Language Models},
  author={Ferrazzi, Pietro and Soroa, Aitor and Agerri, Rodrigo},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2026},
  year={2026},
  address={Budapest, Hungary},
  publisher={Association for Computational Linguistics},
  url={https://aclanthology.org/2026.findings-emnlp.1105/},
  doi={10.18653/2026.findings-emnlp.1105},
  pages={23365--23387}
}
```
