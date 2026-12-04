"""LivingNER: clinical cases in Spanish, annotated by hand with the mentions of species and of humans.

LivingNER has 1,985 clinical cases in Spanish of
several medical specialities, annotated with the mentions of living beings, as pathogens,
animals, plants and food, and with their codes of the NCBI Taxonomy, for the track of this name
of IberLEF 2022. The corpus is read where its authors distribute it, the record 7684093 of Zenodo
(CC BY 4.0), with its own splits: its entities are given in a table for each split, next to the
text files.

The task is the first subtask of the track: two entities.

- `SPECIES`: a living being that is not a human, a species or a group of them (`Brucella`, `perro`);
- `HUMAN`: a human, by any name (`paciente`, `madre`).

The codes of the entities and the classes of the documents, the other subtasks of the track,
are not read. `drbenchmark.corpus.brat` says how the documents are made sentences, with one label
for each word.

    python -m drbenchmark.corpus.cli download LivingNER

Its directory has, in `livingner-bundle_training_valid_test_background_multilingual/`, the
directories `training/`, `valid/` and `test/`, each with the text files (`text-files/`) and the
table of the entities (`subtask1-NER/`), as the archive of this name unpacks.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ARCHIVE = "livingner-bundle_training_valid_test_background_multilingual"
# The directory of each split, in the archive, and what the name of its table begins with
SPLITS = {"train": ("training", "training"), "validation": ("valid", "validation"), "test": ("test", "test")}
LABELS = ("SPECIES", "HUMAN")


class LivingNER(Corpus):
    source = Zenodo(7684093, {ARCHIVE + ".zip": "07661ea90ea4c407c60b2dfce8f01b2e773a0cec590680d205cd5cced1d75bd4"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/7684093"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: its three splits, in sentences. It has no subset."""
        places = {split: brat.Table(os.path.join(directory, ARCHIVE, name, "text-files"), os.path.join(directory, ARCHIVE, name, "subtask1-NER", f"{table}_entities_subtask1.tsv"))
                  for split, (name, table) in SPLITS.items()}
        return brat.corpus_of_splits(places, LABELS, "LivingNER", ARCHIVE + ".zip")
