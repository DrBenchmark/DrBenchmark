"""CLEF-eHealth-2019: summaries of animal experiments in German, indexed by hand with the diseases of the ICD-10 that they are about.

The corpus of the first task of CLEF eHealth 2019 has non-technical summaries (NTS) of animal
experiments that were carried out in Germany, as the database AnimalTestInfo publishes them: a
title, the goals of the experiment, what it does to the animals, and how the principles of
replacement, reduction and refinement are applied. Experts gave each summary the codes of the
ICD-10 that its experiment is about, chapters (`II`) or groups of diseases (`C00-C97`), in its
German modification of 2016. The corpus is read where it is distributed on the HuggingFace Hub,
the repository `heliumind/clef_ehealth_2019` (CC BY-NC-ND 4.0), in one CSV file for each split,
with the splits of the task. The summaries that have no code are not in these files.

The task gives a summary its codes: a summary has several, 2.6 on average, among 233. A model
reads its title and its goals, the column `text`: the other parts of a summary are kept in their
own columns, and are not read. The codes are in the column `specialities`, the one that the
tasks whose examples have several labels read.

    python -m drbenchmark.corpus.cli download CLEFeHealth2019

Its directory has `data/train.csv`, `data/validation.csv` and `data/test.csv`.
"""

import csv
import os

from ...base import Corpus
from ...sources import HubFiles

SPLITS = ("train", "validation", "test")
# The parts of a summary, which are columns of the files: a model reads the first two
PARTS = ("title", "goals", "harms", "replacement", "reduction", "refinement")
READ = ("title", "goals")


class CLEFeHealth2019(Corpus):
    source = HubFiles("heliumind/clef_ehealth_2019", "24f5ecb5bcf0c82ca5a7c5b2f64754edf03ebc00", {
        "data/train.csv": "b8e33c47cffc43f24b9a431262ee280d846c421d9904040a04a3f87911c4639a",
        "data/validation.csv": "f15b0bf14f1f58bc6eae2757f3fb655f59c4c671d710dc14c9adc0f8d7f31be1",
        "data/test.csv": "5fe27ea44eab0380137a0412ec82495efcbffa376068335cbcd627c4fc6c4979",
    })
    licence = "cc-by-nc-nd-4.0"
    homepage = "https://huggingface.co/datasets/heliumind/clef_ehealth_2019"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its files: its three splits. It has no subset."""
        from ... import store

        examples = {}
        for split in SPLITS:
            path = os.path.join(directory, "data", f"{split}.csv")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} does not exist: the directory of the corpus of CLEF eHealth 2019 has data/{split}.csv")
            with open(path, encoding="utf-8", newline="") as f:
                # A part of a summary is longer than what the reader of CSV files accepts in a cell without being told
                csv.field_size_limit(1 << 30)
                examples[split] = [{
                    "id": row["id"], "text": "\n".join(row[part].strip() for part in READ if (row[part] or "").strip()), **{part: row[part] or "" for part in PARTS},
                    # The codes of a summary are separated by `|` in the files
                    "specialities": row["labels"],
                } for row in csv.DictReader(f)]
        # The classes are the codes that a summary of any split has, in alphabetical order
        return store.build(examples, labels_columns=("specialities",))
