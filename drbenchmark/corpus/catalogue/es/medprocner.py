"""MedProcNER: clinical cases in Spanish, annotated by hand with the mentions of clinical procedures.

MedProcNER (MEDical PROCedure Named Entity Recognition) has 1,000 clinical cases in Spanish of
several medical specialities, annotated with the mentions of diagnostic and therapeutic
procedures and with their codes of SNOMED CT, for the track of this name of BioASQ 2023. Its cases
are the ones of DisTEMIST. The corpus is read where its authors distribute it, the record 8224056
of Zenodo (CC BY 4.0), in the BRAT standoff format, with its own splits: 750 cases to train and
250 to test. **It has no validation set.**

The task is the first subtask of the track: one entity, `PROCEDIMIENTO`, a procedure
(`radiografía de tórax`). The codes of its other subtasks are not read. `drbenchmark.corpus.brat`
says how the documents are made sentences, with one label for each word.

The archive also has translations of the cases in nine languages, whose entities were projected
and not revised: their authors count that half of the entities were not projected (49.5% for
Dutch). They are not read.

    python -m drbenchmark.corpus.cli download MedProcNER

Its directory has, in `medprocner_gs_train+test+gazz+multilingual+crossmap_230808/`,
`medprocner_train/brat/medprocner_brat_train_subtask1/` and `medprocner_test/brat/`, as the
archive of this name unpacks: a text file and an annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ARCHIVE = "medprocner_gs_train+test+gazz+multilingual+crossmap_230808"
# The directory of the documents of each split, in the archive
DOCUMENTS = {"train": os.path.join(ARCHIVE, "medprocner_train", "brat", "medprocner_brat_train_subtask1"), "test": os.path.join(ARCHIVE, "medprocner_test", "brat")}
LABELS = ("PROCEDIMIENTO",)


class MedProcNER(Corpus):
    source = Zenodo(8224056, {ARCHIVE + ".zip": "a626fbb8e798dc0cbe26f44f2ba8e548d7fac47fe43634fcd119d5abfd715481"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/8224056"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: a training set and a test set, in sentences. It has no subset."""
        return brat.corpus_of_splits({split: os.path.join(directory, documents) for split, documents in DOCUMENTS.items()}, LABELS, "MedProcNER", ARCHIVE + ".zip")
