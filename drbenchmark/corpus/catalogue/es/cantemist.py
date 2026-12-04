"""CANTEMIST: clinical cases of oncology in Spanish, annotated by hand with the mentions of the morphology of tumours.

CANTEMIST (CANcer TExt Mining Shared Task) has 1,301 oncological clinical cases in Spanish,
annotated with the mentions of tumour morphology and with their codes of the ICD-O-3 (CIE-O), for
the track of this name of IberLEF 2020. The corpus is read where its authors distribute it, the
record 3978041 of Zenodo (CC BY 4.0), in the BRAT standoff format, with its own splits: its two
development sets are the validation set.

The task is the first subtask of the track: one entity, `MORFOLOGIA_NEOPLASIA`, the morphology of
a tumour (`carcinoma`, `metástasis`). The codes of its two other subtasks are not read.
`drbenchmark.corpus.brat` says how the documents are made sentences, with one label for each word.

The cases of FRACCO, a corpus of the benchmark, are the French translations of these ones.

    python -m drbenchmark.corpus.cli download CANTEMIST

Its directory has `train-set/cantemist-ner/`, `dev-set1/cantemist-ner/`, `dev-set2/cantemist-ner/`
and `test-set/cantemist-ner/`, as the archive `cantemist.zip` unpacks: a text file and an
annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

# The directories of the documents of each split, in the archive
DOCUMENTS = {"train": ("train-set",), "validation": ("dev-set1", "dev-set2"), "test": ("test-set",)}
LABELS = ("MORFOLOGIA_NEOPLASIA",)


class CANTEMIST(Corpus):
    source = Zenodo(3978041, {"cantemist.zip": "760aff79d8fd5585eff74db191fb497ed4279e88bafc78ca4b8af3df46216bcb"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/3978041"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: its three splits, in sentences. It has no subset."""
        places = {split: [os.path.join(directory, name, "cantemist-ner") for name in names] for split, names in DOCUMENTS.items()}
        return brat.corpus_of_splits(places, LABELS, "CANTEMIST", "cantemist.zip")
