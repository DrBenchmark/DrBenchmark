"""SympTEMIST: clinical cases in Spanish, annotated by hand with the mentions of symptoms, signs and findings.

SympTEMIST (SYMPtoms TExt Mining Shared Task) has 1,000 clinical cases in Spanish of several
medical specialities, annotated with the mentions of symptoms, signs and findings and with their
codes of SNOMED CT, for the track of this name of BioCreative VIII (2023). Its cases are the ones
of DisTEMIST and of MedProcNER. The corpus is read where its authors distribute it, the record
10635215 of Zenodo (CC BY 4.0), in the BRAT standoff format, with its own splits: 750 cases to
train and 250 to test. **It has no validation set.**

The task is the first subtask of the track: one entity, `SINTOMA`, a symptom, a sign or a
finding (`fiebre`, `dolor abdominal`). The codes of its other subtasks are not read.
`drbenchmark.corpus.brat` says how the documents are made sentences, with one label for each word.

Most of the 450 MB of the archive is another archive, which it has as a file: cases that were
annotated by a model, and not by hand. It is not read, and neither are the translations of the
cases in other languages, whose entities were projected and not revised.

    python -m drbenchmark.corpus.cli download SympTEMIST

Its directory has, in `symptemist-complete_240208/`, `symptemist_train/subtask1-ner/brat/` and
`symptemist_test/subtask1-ner/brat/`, as the archive of this name unpacks: a text file and an
annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ARCHIVE = "symptemist-complete_240208"
# The directory of the documents of each split, in the archive
DOCUMENTS = {split: os.path.join(ARCHIVE, f"symptemist_{split}", "subtask1-ner", "brat") for split in ("train", "test")}
LABELS = ("SINTOMA",)


class SympTEMIST(Corpus):
    source = Zenodo(10635215, {ARCHIVE + ".zip": "881d5301f6fd5389dddbcbabeef1eedc36fbe32bab3d57142d6d1f21209de745"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/10635215"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: a training set and a test set, in sentences. It has no subset."""
        return brat.corpus_of_splits({split: os.path.join(directory, documents) for split, documents in DOCUMENTS.items()}, LABELS, "SympTEMIST", ARCHIVE + ".zip")
