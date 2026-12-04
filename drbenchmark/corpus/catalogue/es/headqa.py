"""HEAD-QA: questions of the examinations for specialised positions in the Spanish healthcare system, with their answers to choose among.

HEAD-QA (HEAlthcare Dataset) has 6,765 questions of the examinations that give access to a
specialised position in the Spanish public healthcare system, from 2013 to 2017, in six fields:
medicine, nursing, pharmacology, psychology, biology and chemistry. The corpus is read where its
authors distribute it, the repository `dvilares/head_qa` of the HuggingFace Hub (MIT licence),
with its own splits: the examinations of 2013 and 2014 to train, the ones of 2015 to validate,
and the ones of 2016 and 2017 to test.

A question has four or five answers, and one right answer: the questions of the training set
have five answers, and the other ones four. 165 questions are asked about an image, which is not
read: they are kept, and the column `image` says which ones they are.

The archive has the same questions in English, which were translated: the subset `en`, which is
saved when it is asked for (`python -m drbenchmark.corpus.cli download HEADQA --languages en`).
A task reads it under its name followed by the language, `headqa-mcqa@en`.

    python -m drbenchmark.corpus.cli download HEADQA

Its directory has `HEAD/train_HEAD.json`, `HEAD/dev_HEAD.json` and `HEAD/test_HEAD.json`, as
the archive `head-qa-es-en-pdfs.zip` unpacks: the examinations of a split, each with its
questions. The files of the English questions are in `HEAD_EN/`.
"""

import json
import os

from ...base import Corpus
from ...sources import HubFiles
from ._headqa import example_of, features

ARCHIVE = {"data/head-qa-es-en-pdfs.zip": "6ec29a3f55153d167f0bdf05395558919ba0b1df9c63e79ffceda2a09884ad8b"}
# The splits, by the names that the files give them: the validation set is the one that the corpus calls `dev`
SPLITS = {"train": "train", "validation": "dev", "test": "test"}
# The directory of the files of each language: the Spanish questions are the ones of the corpus, which have no subset
DIRECTORIES = {None: "HEAD", "en": "HEAD_EN"}


class HEADQA(Corpus):
    # The two languages are in the same archive
    source = HubFiles("dvilares/head_qa", "d444ead98dd50d7949703c1662c7880a5c1ea77d", {subset: ARCHIVE for subset in DIRECTORIES})
    licence = "mit"
    homepage = "https://huggingface.co/datasets/dvilares/head_qa"
    subsets = (None,)
    others = {"en": ("en",)}

    def convert(self, directory, subset=None):
        """The questions of a language, from the directory that the archive is unpacked in: its three splits. The Spanish ones without a subset, and the English ones for `en`."""
        import datasets

        if subset not in DIRECTORIES:
            raise ValueError(f"HEAD-QA has no subset {subset}: its Spanish questions have none, and its English ones are `en`")
        splits = {}
        for split, name in SPLITS.items():
            path = os.path.join(directory, DIRECTORIES[subset], f"{name}_{DIRECTORIES[subset]}.json")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} does not exist: the directory of HEAD-QA has {DIRECTORIES[subset]}/, as its archive head-qa-es-en-pdfs.zip unpacks")
            with open(path, encoding="utf-8") as f:
                exams = json.load(f)["exams"]
            examples = [example_of(question, exam["name"], exam["category"], exam["year"], question.get("image")) for exam in exams.values() for question in exam["data"]]
            splits[split] = datasets.Dataset.from_list([example for example in examples if example is not None], features=features())
        return datasets.DatasetDict(splits)
