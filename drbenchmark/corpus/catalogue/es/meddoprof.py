"""MEDDOPROF: clinical cases in Spanish, annotated by hand with the mentions of occupations and with whom they are the ones of.

MEDDOPROF (MEDical DOcuments PROFessions recognition) has clinical cases in Spanish of several
medical specialities, annotated with the mentions of occupations and of employment statuses, for
the track of this name of IberLEF 2021. The corpus is read where its authors distribute it, the
record 6355644 of Zenodo (CC BY 4.0), in the BRAT standoff format. Its two lists of documents are
its splits: 1,500 cases to train and 204 to test. **It has no validation set.** A later version
of the record, 7116201, adds codes to the file of the third subtask, which is not read.

Each of its two subsets has the annotations of a subtask of the track, on the same mentions:

- `ner`: what a mention is, a profession (`PROFESION`), an employment status
  (`SITUACION_LABORAL`) or an activity that is not paid (`ACTIVIDAD`);
- `class`: whose occupation it is, the patient (`PACIENTE`), a relative (`FAMILIAR`), a health
  professional (`SANITARIO`) or someone else (`OTROS`).

The codes of its third subtask are not read. The archive has 140 documents that are in neither
list: they are not read. `drbenchmark.corpus.brat` says how the documents are made sentences,
with one label for each word.

    python -m drbenchmark.corpus.cli download MEDDOPROF

Its directory has `MEDDOPROF_GS/meddoprof-ner/` and `MEDDOPROF_GS/meddoprof-class/`, a text file
and an annotation file for each document, with `MEDDOPROF_GS/meddoprof_train_filenames.txt` and
`MEDDOPROF_GS/meddoprof_test_filenames.txt`, as the archive `MEDDOPROF_GS.zip` unpacks.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ROOT = "MEDDOPROF_GS"
ARCHIVE = {"MEDDOPROF_GS.zip": "3b6b44b9cc96d1ecf86c2566aa326b55a5406ee8df91b1ed288a918ede96e04b"}
# The entities of each subset, in the order of the classes of the words
LABELS = {"ner": ("PROFESION", "SITUACION_LABORAL", "ACTIVIDAD"), "class": ("PACIENTE", "FAMILIAR", "SANITARIO", "OTROS")}


class MEDDOPROF(Corpus):
    # The two subsets are made of the same archive
    source = Zenodo(6355644, {subset: ARCHIVE for subset in LABELS})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/6355644"

    def convert(self, directory, subset=None):
        """A subset of the corpus, from the directory that its archive is unpacked in: a training set and a test set, in sentences."""
        if subset not in LABELS:
            raise ValueError(f"MEDDOPROF has no subset {subset}: its subsets are {', '.join(LABELS)}")
        documents = os.path.join(directory, ROOT, f"meddoprof-{subset}")
        places = {split: brat.Listed(documents, os.path.join(directory, ROOT, f"meddoprof_{split}_filenames.txt")) for split in ("train", "test")}
        return brat.corpus_of_splits(places, LABELS[subset], "MEDDOPROF", "MEDDOPROF_GS.zip")
