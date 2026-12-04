"""PharmaCoNER: clinical cases in Spanish, annotated by hand with the mentions of chemical compounds, drugs and proteins.

PharmaCoNER (Pharmacological Substances, Compounds and proteins Named Entity Recognition) has
1,000 clinical cases of the Spanish Clinical Case Corpus (SPACCC), annotated for the track of this
name of the BioNLP Open Shared Tasks 2019. The corpus is read where its authors distribute it, the
record 4270158 of Zenodo (CC BY 4.0), in the BRAT standoff format, with its own splits.

The task is the first subtask of the track: three entities.

- `NORMALIZABLES`: a chemical compound or a drug that has a code in SNOMED CT (`paracetamol`);
- `NO_NORMALIZABLES`: one that has none;
- `PROTEINAS`: a protein or a gene (`hemoglobina`).

The fourth label of the files, `UNCLEAR`, is the mention of a general class of substances: the
track did not evaluate it, and it is not read. Neither are the codes of the second subtask.
`drbenchmark.corpus.brat` says how the documents are made sentences, with one label for each word.

    python -m drbenchmark.corpus.cli download PharmaCoNER

Its directory has `pharmaconer/train-set_1.1/train/subtrack1/`, `pharmaconer/dev-set_1.1/dev/subtrack1/`
and `pharmaconer/test-set_1.1/test/subtrack1/`, as the archive `pharmaconer.zip` unpacks: a text
file and an annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

# The directory of the documents of each split, in the archive: the validation set is the one that the corpus calls `dev`
DOCUMENTS = {split: os.path.join("pharmaconer", f"{name}-set_1.1", name, "subtrack1") for split, name in (("train", "train"), ("validation", "dev"), ("test", "test"))}
# The entities of the task, in the order of the classes of the words
LABELS = ("NORMALIZABLES", "NO_NORMALIZABLES", "PROTEINAS")


class PharmaCoNER(Corpus):
    source = Zenodo(4270158, {"pharmaconer.zip": "caefaa606a5ef736dc4964a1d00223002e35b066d8b29085b80390fe9636817b"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/4270158"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: its three splits, in sentences. It has no subset."""
        return brat.corpus_of_splits({split: os.path.join(directory, documents) for split, documents in DOCUMENTS.items()}, LABELS, "PharmaCoNER", "pharmaconer.zip")
