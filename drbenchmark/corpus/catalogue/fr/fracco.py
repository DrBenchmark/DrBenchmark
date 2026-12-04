"""FRACCO: clinical cases of oncology in French, annotated by hand with the entities of the ICD-O classification.

FRACCO (French Annotated Corpus for Clinical Oncology) has 1,301 synthetic clinical cases: the
ones of the Spanish corpus CANTEMIST, translated in French for the corpus FRASIMED, and annotated
again by hand. The corpus is read where its authors distribute it, the record 17284817 of Zenodo
(CC BY 4.0), in the BRAT standoff format.

The task of the benchmark is the one that its authors trained their models on: three entities.

- `morphologie`: the morphology of a tumour (`carcinome`, `adénopathie`);
- `topographie`: its site (`pulmonaire`, `sous-carinaire`);
- `differenciation`: its histological differentiation (`bien différencié`).

The fourth label of the files, `expression_CIM`, is the whole expression that an ICD-O code is
given to: it covers the other entities, and is not read. `drbenchmark.corpus.brat` says how the
documents are made sentences, with one label for each word.

**The corpus has no splits**: the converter splits its documents, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%).

    python -m drbenchmark.corpus.cli download FRACCO

Its directory has `FRACCO/ann_txt_files/`, as the archive `FRACCO.zip` unpacks: a text file and an
annotation file for each document.
"""

import os

from ... import brat, splits
from ...base import Corpus
from ...sources import Zenodo

DOCUMENTS = os.path.join("FRACCO", "ann_txt_files")
# The entities of the task, in the order of the classes of the words
LABELS = ("morphologie", "topographie", "differenciation")


class FRACCO(Corpus):
    source = Zenodo(17284817, {"FRACCO.zip": "bdd1c949eaa7b2c90a1d9ffe39f0ef2537ef711b9dbc926485c3c84954d772a2"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/17284817"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: its three splits, in sentences. It has no subset."""
        documents = os.path.join(directory, DOCUMENTS)
        if not os.path.isdir(documents):
            raise FileNotFoundError(f"{documents} does not exist: the directory of FRACCO has {DOCUMENTS}/, as its archive FRACCO.zip unpacks")
        return brat.corpus(documents, LABELS, splits.split)
