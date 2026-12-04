"""FRASIMED: synthetic clinical cases in French, with the annotations of the Spanish cases that they are translated from.

FRASIMED (French Annotated Resource with Semantic Information for Medical Entities Detection) has
two subsets, which are the French versions of two Spanish corpora: their annotations were projected
on the translated texts. The corpus is read where its authors distribute it, the record 8355629 of
Zenodo (CC BY 4.0), in the BRAT standoff format.

The benchmark reads one subset:

- `distemist`: DISTEMIST-FR, 750 clinical cases whose entities are the mentions of diseases
  (`disease`).

The other subset, CANTEMIST-FR, has the 1,301 documents of the corpus FRACCO, where they are
annotated by hand: the benchmark reads them there. `drbenchmark.corpus.brat` says how the documents
are made sentences, with one label for each word.

**The corpus has no splits**: the converter splits its documents, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%).

    python -m drbenchmark.corpus.cli download FRASIMED

Its directory has `DISTEMIST-FRASIMED/`, as the archive `FRASIMED.zip` unpacks: a text file and an
annotation file for each document.
"""

import os

from ... import brat, splits
from ...base import Corpus
from ...sources import Zenodo

# The directory of the documents of each subset, in the archive
DOCUMENTS = {"distemist": "DISTEMIST-FRASIMED"}
LABELS = ("disease",)


class FRASIMED(Corpus):
    # The subset that is read: the archive has the two subsets of the corpus
    source = Zenodo(8355629, {"distemist": {"FRASIMED.zip": "9b801c8e1d97c6ed1835e0d4869ed64d74f8a0030bedeeda4be875334cf7e067"}})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/8355629"

    def convert(self, directory, subset=None):
        """A subset of the corpus, from the directory that its archive is unpacked in: its three splits, in sentences."""
        if subset not in DOCUMENTS:
            raise ValueError(f"FRASIMED has no subset {subset}: the subset that the benchmark reads is {', '.join(DOCUMENTS)}")
        documents = os.path.join(directory, DOCUMENTS[subset])
        if not os.path.isdir(documents):
            raise FileNotFoundError(f"{documents} does not exist: the directory of FRASIMED has {DOCUMENTS[subset]}/, as its archive FRASIMED.zip unpacks")
        return brat.corpus(documents, LABELS, splits.split)
