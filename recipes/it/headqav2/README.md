# HEAD-QA v2 (Italian)

HEAD-QA v2 is a corpus of 12,751 questions with answers to choose among, of the examinations that give access to a specialised position in the Spanish public healthcare system, from 2013 to 2022, in six fields (medicine, nursing, pharmacology, psychology, biology and chemistry). Its questions are Spanish ones: [recipes/es/headqav2/](../../es/headqav2/) describes the corpus. This recipe is the one of its questions in Italian, which were **translated by a language model** (Llama 3.1 8B Instruct, as the card of the corpus says).

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the MIT licence: [alesi12/head_qa_v2](https://huggingface.co/datasets/alesi12/head_qa_v2). Its Italian questions are the subset `it` of the corpus HEAD-QA v2 of the catalogue. The corpus has no splits: the toolkit splits its examinations, field by field, always in the same way, and an examination is in the same split in every language.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Questions | 8,905 |      1,257 | 2,561 |

A question has four or five answers, and one right answer: the fifth answer of a question that has four is empty. The file gives no right answer to 28 of the 12,751 questions, which are not read. The questions that are asked about an image are kept: the image is not read, and the column `image` says which ones they are.

The subset is saved in `corpora/headqav2/it/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download HEADQAv2 --languages it`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The file is downloaded from the HuggingFace Hub, at one commit of the repository, and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks headqav2-mcqa@it --models "IVN-RIN/bioBIT"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/it/headqav2/scripts/run_mcqa.sh "IVN-RIN/bioBIT"
```

## Multiple-Choice Question Answering (MCQA)

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`, subset `it`)
- **Metric**: Hamming Score / EMR

The task is the task `headqav2-mcqa` of the Spanish corpus in another language of this corpus: its name has this language. Its script is a copy of the one of the Spanish task, and its prompts are in the language of its questions. A decoder is asked in Italian: `prompts/mcqa.yaml`.

## Citing the dataset

```bibtex
@inproceedings{correa-etal-2026-head,
  title={{HEAD}-{QA} v2: Expanding a Healthcare Benchmark for Reasoning},
  author={Correa, Alexis and G{\'o}mez-Rodr{\'i}guez, Carlos and Vilares, David},
  booktitle={Proceedings of the Fifteenth Language Resources and Evaluation Conference},
  year={2026},
  address={Palma de Mallorca, Spain},
  publisher={ELRA Language Resource Association},
  url={https://aclanthology.org/2026.lrec-1.407/},
  doi={10.63317/2dvxxrgarr9d},
  pages={5203--5214}
}
```
