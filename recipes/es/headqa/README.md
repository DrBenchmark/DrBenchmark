# HEAD-QA

HEAD-QA (HEAlthcare Dataset) is a corpus of 6,765 questions with answers to choose among, in Spanish: the questions of the examinations that give access to a specialised position in the Spanish public healthcare system, from 2013 to 2017, in six fields (medicine, nursing, pharmacology, psychology, biology and chemistry).

## Data

The corpus is distributed by its authors on the HuggingFace Hub, under the MIT licence: [dvilares/head_qa](https://huggingface.co/datasets/dvilares/head_qa), in an archive that has its examinations as JSON files. **The splits are the ones of the corpus**: the examinations of 2013 and 2014 to train, the ones of 2015 to validate, and the ones of 2016 and 2017 to test.

|           | Train | Validation |  Test |
|:----------|------:|-----------:|------:|
| Questions | 2,657 |      1,366 | 2,742 |

- A question has one right answer. The questions of the training set have five answers, and the ones of the validation and test sets four: the fifth answer of a question that has four is empty.
- 165 questions are asked about an image, which is not read: they are kept, and the column `image` says which ones they are. The columns `exam`, `category` and `year` say the examination of a question, its field and its year.
- **Two thirds of the questions of the test set are training questions of [HEAD-QA v2](../headqav2/)**, which has the questions of this corpus in other splits: about 1,800 of the 2,742. A model that is trained on `headqav2-mcqa` has read them with their answers.
- **The same questions in English.** The archive has them, translated: the subset `en`, which `python -m drbenchmark.corpus.cli download HEADQA --languages en` saves. A task reads it under its name followed by the language, `headqa-mcqa@en`, with the files of this recipe: a decoder is then asked in Spanish, unless a prompt is given.

The corpus is saved in `corpora/headqa/default/`, at the root of the repository, where the runs read it: by `python -m drbenchmark.corpus.cli download HEADQA`, or by the first run that reads it when `offline` is set to `False` in `config.yaml`. When it is set to `True`, which is the default value of the repository, nothing is downloaded: it has to be saved first. The archive is downloaded from the HuggingFace Hub, at one commit of the repository, and checked against its SHA-256: [docs/corpus.md](../../../docs/corpus.md).

## Run Training

From the root of the repository:

```bash
python -m drbenchmark.train.cli --tasks headqa-mcqa --models "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

Or with the launcher of the task, which can be run from any directory:

```bash
bash recipes/es/headqa/scripts/run_mcqa.sh "PlanTL-GOB-ES/bsc-bio-ehr-es"
```

## Multiple-Choice Question Answering (MCQA)

- **Launcher**: `run_mcqa.sh` (configuration: `yaml/mcqa.yaml`)
- **Metric**: Hamming Score / EMR

The corpus is in Spanish: the task is not one of the benchmark, which is in French, and `--tasks all` does not start it. A decoder is asked in Spanish: `prompts/mcqa.yaml`.

## Citing the dataset

```bibtex
@inproceedings{vilares-gomez-rodriguez-2019-head,
  title={{HEAD}-{QA}: A Healthcare Dataset for Complex Reasoning},
  author={Vilares, David and G{\'o}mez-Rodr{\'i}guez, Carlos},
  booktitle={Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  year={2019},
  url={https://aclanthology.org/P19-1092/},
  doi={10.18653/v1/P19-1092},
  pages={960--966}
}
```
