# HEAD-QA v2

HEAD-QA v2 is the second version of [HEAD-QA](../headqa/): 12,751 questions with answers to choose among, in Spanish, of the examinations that give access to a specialised position in the Spanish public healthcare system, from 2013 to 2022, in six fields (medicine, nursing, pharmacology, psychology, biology and chemistry). Its questions of 2013 to 2017 are the ones of the first version.

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the MIT licence: [alesi12/head_qa_v2](https://huggingface.co/datasets/alesi12/head_qa_v2), in one Parquet file for each language.

**The splits are the ones of the toolkit.** The corpus is distributed without splits. Its converter splits the examinations, always in the same way: the ten examinations of each field, one for each year, are put in the order of the SHA-256 of their name, and seven are the training set, one the validation set and two the test set. The questions of an examination are all in the split of the examination.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Questions | 8,905 |      1,257 | 2,561 |

- A question has four or five answers, and one right answer: the fifth answer of a question that has four is empty. The file gives no right answer to 28 questions, which are not read.
- 334 questions are asked about an image, which is not read: they are kept, and the column `image` says which ones they are. The columns `exam`, `category` and `year` say the examination of a question, its field and its year.
- **The questions of the first version are in the three splits**: a model that is trained on [HEAD-QA](../headqa/) has read questions of the test set of this corpus, about 840 of its 2,561, with their answers.
- **Other languages.** The repository has the questions in English, Galician, Italian and Russian, translated by a language model (Llama 3.1 8B Instruct, as its card says): each language is a subset that has its code, which `python -m drbenchmark.corpus.cli download HEADQAv2 --languages it` saves, and an examination is in the same split in every language. A task reads it under its name followed by the language, `headqav2-mcqa@it`: the Italian one has its recipe in [recipes/it/headqav2/](../../it/headqav2/), with a prompt in Italian, and the other ones have the files of this recipe: a decoder is then asked in Spanish, unless a prompt is given.

The corpus is saved in `corpora/headqav2/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download HEADQAv2`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The file is downloaded from the HuggingFace Hub, at one commit of the repository, and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks headqav2-mcqa --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/headqav2/scripts/run_mcqa.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Multiple-Choice Question Answering (MCQA)

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`)
- **Metric**: Hamming Score / EMR

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/mcqa.yaml`.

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
