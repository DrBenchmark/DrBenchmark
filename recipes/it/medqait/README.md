# MedQA-it

MedQA-it is the Italian translation of the questions of MedQA that have four answers: the questions of the United States Medical Licensing Examination (USMLE), which are clinical cases, with their answers to choose among.

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the licence CC BY 4.0: [NLP-FBK/medqa-it](https://huggingface.co/datasets/NLP-FBK/medqa-it), in one Parquet file for each split. **The splits are the ones of the corpus**, which are the ones of MedQA:

|           |  Train | Validation |  Test |
|:----------|-------:|-----------:|------:|
| Questions | 10,178 |      1,272 | 1,273 |

- A question has four answers, and one right answer. The column `subject` is the one of the files, which is empty for these questions.
- **The questions were translated automatically**: a language model translated each question with its answers (Qwen 2.5 72B, as the paper of the corpus says), and the translations were checked by translating them back. Of the questions of the test set, 4% have a translation that is less than half as long as the English question, and 3% of the ones of the validation set. The English texts, which the files have too, are not read.

The corpus is saved in `corpora/medqait/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download MedQAit`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The files are downloaded from the HuggingFace Hub, at one commit of the repository, and checked against their SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks medqait-mcqa --models "IVN-RIN/bioBIT"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/it/medqait/scripts/run_mcqa.sh "IVN-RIN/bioBIT"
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
