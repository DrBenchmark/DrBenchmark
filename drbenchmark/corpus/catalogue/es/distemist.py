"""DisTEMIST: clinical cases in Spanish, annotated by hand with the mentions of diseases.

DisTEMIST (DISease TExt Mining Shared Task) has 1,000 clinical cases in Spanish of several
medical specialities, annotated with the mentions of diseases and with their codes of SNOMED CT,
for the track of this name of BioASQ 2022. The corpus is read where its authors distribute it, the
record 7614764 of Zenodo (CC BY 4.0), with its own splits: 750 cases to train and 250 to test.
**It has no validation set.**

The task is the first subtask of the track: one entity, `ENFERMEDAD`, a disease (`diabetes`).
The codes of its second subtask are not read. `drbenchmark.corpus.brat` says how the documents
are made sentences, with one label for each word.

The cases of the subset `distemist` of FRASIMED, a corpus of the benchmark, are the French
translations of the 750 training cases. The archive also has translations of these cases in six
languages, whose entities were projected and not revised: they are not read.

    python -m drbenchmark.corpus.cli download DisTEMIST

Its directory has `distemist_zenodo/training/`, with the text files (`text_files/`) and the table
of the entities (`subtrack1_entities/distemist_subtrack1_training_mentions.tsv`), and
`distemist_zenodo/test_annotated/brat/`, a text file and an annotation file for each document,
as the archive `distemist_zenodo.zip` unpacks.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ROOT = "distemist_zenodo"
LABELS = ("ENFERMEDAD",)


class DisTEMIST(Corpus):
    source = Zenodo(7614764, {"distemist_zenodo.zip": "6fa096fbd60bc891d372ef5d2dbcf0b86a0c4316c43b3118f3dcc87a97ea12a3"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/7614764"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: a training set and a test set, in sentences. It has no subset."""
        training = os.path.join(directory, ROOT, "training")
        places = {
            # The entities of the training set are given in a table, and the ones of the test set in annotation files
            "train": brat.Table(os.path.join(training, "text_files"), os.path.join(training, "subtrack1_entities", "distemist_subtrack1_training_mentions.tsv")),
            "test": os.path.join(directory, ROOT, "test_annotated", "brat"),
        }
        return brat.corpus_of_splits(places, LABELS, "DisTEMIST", "distemist_zenodo.zip")
