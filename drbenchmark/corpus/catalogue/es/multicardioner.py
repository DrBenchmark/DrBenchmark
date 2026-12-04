"""MultiCardioNER: clinical cases in Spanish, annotated by hand with the mentions of diseases and of drugs, to adapt a model to cardiology; the drugs in English and Italian too.

MultiCardioNER (Multilingual Adaptation of Clinical NER Systems to the Cardiology Domain) is the
corpus of the track of this name of BioASQ 2024: models that are trained on clinical cases of
several specialities are evaluated on CardioCCC, 508 clinical cases of cardiology. The corpus is
read where its authors distribute it, the record 11368861 of Zenodo (CC BY 4.0), in the BRAT
standoff format, with its own splits.

Each of its two subsets has the annotations of a track, which has one entity:

- `disease`: the mentions of diseases (`ENFERMEDAD`), in Spanish. The training set has the 1,000
  cases of DisTEMIST, another corpus of the catalogue;
- `drug`: the mentions of drugs (`FARMACO`), in Spanish. The training set has the same 1,000
  cases, annotated for the corpus DrugTEMIST.

The validation and test sets of both are the cases of CardioCCC: 258 and 250 of them. **The
training set has the test sets of other corpora**: its 1,000 cases are the training and the test
cases of DisTEMIST together, which SympTEMIST, MedProcNER, PharmaCoNER, MEDDOCAN and CodiEsp
annotate too. The second track has the same cases in English and in Italian: its authors
translated them by machine, projected the annotations on the translations, and had clinicians
who are native speakers revise them. They are the subsets `drug_en` and `drug_it`, which are saved when they are asked for (`python -m drbenchmark.corpus.cli
download MultiCardioNER --languages it`), and a task reads them under its name followed by the
language, `multicardioner-ner_drug@it`. `drbenchmark.corpus.brat` says how the documents are
made sentences, with one label for each word.

    python -m drbenchmark.corpus.cli download MultiCardioNER

Its directory has, in `multicardioner_train+dev+test+bg+mappings_240528/`, `track1/` and
`track2/`, each with the directories of its training, development and test sets, as the archive
of this name unpacks: a text file and an annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

ROOT = "multicardioner_train+dev+test+bg+mappings_240528"
ARCHIVE = {ROOT + ".zip": "3926c2cc270f62485f74dcdcf5ae47bf876535c444b887fff2e490ce72ce0aea"}
# The directories of the splits of a track, in the archive: the validation set is the one that the corpus calls `dev`
SPLITS = {"train": "{}_train", "validation": "cardioccc_dev", "test": "cardioccc_test"}
# Each subset: its track, the corpus of its training set, the language of its directories for the track that has several, and its entity
SUBSETS = {
    "disease": ("track1", "distemist", None, "ENFERMEDAD"),
    "drug": ("track2", "drugtemist", "es", "FARMACO"),
    "drug_en": ("track2", "drugtemist", "en", "FARMACO"),
    "drug_it": ("track2", "drugtemist", "it", "FARMACO"),
}


class MultiCardioNER(Corpus):
    # Every subset is made of the same archive
    source = Zenodo(11368861, {subset: ARCHIVE for subset in SUBSETS})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/11368861"
    subsets = ("disease", "drug")
    # The track of the diseases is in Spanish alone
    others = {"en": (None, "drug_en"), "it": (None, "drug_it")}

    def convert(self, directory, subset=None):
        """A subset of the corpus, from the directory that its archive is unpacked in: its three splits, in sentences."""
        if subset not in SUBSETS:
            raise ValueError(f"MultiCardioNER has no subset {subset}: its subsets are {', '.join(SUBSETS)}")
        track, training, language, label = SUBSETS[subset]
        places = {split: os.path.join(directory, ROOT, track, name.format(training), *([language] if language else []), "brat") for split, name in SPLITS.items()}
        return brat.corpus_of_splits(places, (label,), "MultiCardioNER", ROOT + ".zip")
