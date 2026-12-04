"""MEDDOPLACE: clinical cases in Spanish, annotated by hand with the mentions of places and of what relates to them.

MEDDOPLACE (MEDical DOcument PLAce-related Content Extraction) has 1,000 clinical cases in
Spanish, annotated with the mentions of places, of clinical departments, of journeys and means
of transport, of nationalities and of languages, for the track of this name of IberLEF 2023. The corpus is read
where its authors distribute it, the record 8403498 of Zenodo (CC BY 4.0), in the BRAT standoff
format, with its own splits: 750 cases to train and 250 to test. **It has no validation set.**

The task is the recognition of its ten entities:

- `GPE_NOM`, `GPE_GEN`: a country, a region or a city, by its name (`China`) or not (`su país`);
- `GEO_NOM`, `GEO_GEN`: a place of nature, as a river or a mountain, by its name or not;
- `FAC_NOM`, `FAC_GEN`: a building or a facility, by its name (`Hospital Maternoinfantil de Wuhan`)
  or not (`domicilio`);
- `DEPARTAMENTO`: a clinical department (`Urgencias`);
- `TRANSPORTE`: a journey, a transfer or a means of transport (`viaje`, `traslado`, `coche`);
- `COMUNIDAD`: a nationality, or where a person is from (`española`);
- `IDIOMA`: a language.

The codes of the entities and their classes, the other subtasks of the track, are not read.
`drbenchmark.corpus.brat` says how the documents are made sentences, with one label for each word.

The archive also has translations of the cases in eight languages, whose entities were projected
and not revised: their authors say to use them experimentally, and count that 29% of the
entities were not projected for Dutch. They are not read.

    python -m drbenchmark.corpus.cli download MEDDOPLACE

Its directory has, in `meddoplace_train+test+gazz+crossmap+multilingual/`,
`meddoplace_train/brat/meddoplace_brat_train/` and `meddoplace_test/brat/meddoplace_brat_test/`,
as the archive `meddoplace_train+test+gazz+crossmap+multilingual_231003.zip` unpacks: a text file
and an annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ARCHIVE = "meddoplace_train+test+gazz+crossmap+multilingual_231003.zip"
# The directory that the archive unpacks, which does not have the date of its name
ROOT = "meddoplace_train+test+gazz+crossmap+multilingual"
# The directory of the documents of each split, in the archive
DOCUMENTS = {split: os.path.join(ROOT, f"meddoplace_{split}", "brat", f"meddoplace_brat_{split}") for split in ("train", "test")}
# The entities of the task, in the order of the classes of the words
LABELS = ("GPE_NOM", "GPE_GEN", "GEO_NOM", "GEO_GEN", "FAC_NOM", "FAC_GEN", "DEPARTAMENTO", "TRANSPORTE", "COMUNIDAD", "IDIOMA")


class MEDDOPLACE(Corpus):
    source = Zenodo(8403498, {ARCHIVE: "0bc53871c5e64a9768a6e3f26897df202ac29559e9994d089347d600a8cd6932"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/8403498"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: a training set and a test set, in sentences. It has no subset."""
        return brat.corpus_of_splits({split: os.path.join(directory, documents) for split, documents in DOCUMENTS.items()}, LABELS, "MEDDOPLACE", ARCHIVE)
