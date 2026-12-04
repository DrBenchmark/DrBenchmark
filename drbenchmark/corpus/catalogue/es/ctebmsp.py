"""CT-EBM-SP: texts about clinical trials in Spanish, annotated by hand with medical entities, with the cues of negation and with relations.

CT-EBM-SP (Clinical Trials for Evidence-Based Medicine in Spanish) has 1,200 texts about clinical
trials: 500 abstracts of medical journals, and 700 announcements of the Spanish and European
registers of clinical trials. Its version 3 is annotated with entities, with their attributes,
with their concepts of the UMLS and with relations. The corpus is read where its authors
distribute it, the record 18048413 of Zenodo, in the BRAT standoff format, with its own splits.
**Its licence is CC BY-NC-SA 4.0**, as the licence file of its archive says: the record of
Zenodo says CC BY 4.0, and the stricter one is given here.

Its annotation scheme has five groups of entities. Two of them are read, each as a subset:

- `umls`: the semantic groups of the UMLS, `ANAT` (anatomy), `CHEM` (chemicals and drugs),
  `CONC` (concepts and ideas), `DEVI` (devices), `DISO` (disorders), `GENE` (genes),
  `LIVB` (living beings), `PHYS` (physiology) and `PROC` (procedures);
- `cues`: what expresses a negation, `Neg_cue` (`no`, `sin`), or a possibility, `Spec_cue`.

The three other groups, the drug regimens, the temporal expressions and the other entities, are
not read, nor are the attributes of the entities, their concepts and their relations.
`drbenchmark.corpus.brat` says how the documents are made sentences, with one label for each
word: the entities of a subset that have a word in common are not all kept.

    python -m drbenchmark.corpus.cli download CTEBMSP

Its directory has `brat/train/`, `brat/dev/` and `brat/test/`, as the archive `CT-EBM-SP-v3.zip`
unpacks: a text file and an annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ARCHIVE = {"CT-EBM-SP-v3.zip": "461b101acf91ab058200ff17950d294156f27404c791d3798fb60730a2d126fc"}
# The directory of the documents of each split, in the archive: the validation set is the one that the corpus calls `dev`
DOCUMENTS = {"train": os.path.join("brat", "train"), "validation": os.path.join("brat", "dev"), "test": os.path.join("brat", "test")}
# The entities of each subset, in the order of the classes of the words: two of the groups of the annotation scheme of the corpus
LABELS = {
    "umls": ("ANAT", "CHEM", "CONC", "DEVI", "DISO", "GENE", "LIVB", "PHYS", "PROC"),
    "cues": ("Neg_cue", "Spec_cue"),
}


class CTEBMSP(Corpus):
    # The two subsets are made of the same archive
    source = Zenodo(18048413, {subset: ARCHIVE for subset in LABELS})
    # The one of the licence file of the archive: the record of Zenodo says cc-by-4.0
    licence = "cc-by-nc-sa-4.0"
    homepage = "https://zenodo.org/records/18048413"

    def convert(self, directory, subset=None):
        """A subset of the corpus, from the directory that its archive is unpacked in: its three splits, in sentences."""
        if subset not in LABELS:
            raise ValueError(f"CT-EBM-SP has no subset {subset}: its subsets are {', '.join(LABELS)}")
        return brat.corpus_of_splits({split: os.path.join(directory, documents) for split, documents in DOCUMENTS.items()}, LABELS[subset], "CT-EBM-SP", "CT-EBM-SP-v3.zip")
