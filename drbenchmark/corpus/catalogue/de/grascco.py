"""GraSCCo: synthetic clinical letters in German, annotated with the personal data that de-identification removes.

GraSCCo (Graz Synthetic Clinical text Corpus) has 63 clinical summaries in German, written as
the letters of a hospital to the physician of a patient: they were made up, and changed several
times, so that no one is described. Its version GraSCCo_PHI is annotated with protected health
information, for the de-identification of the corpus of the German Medical Text Project
(GeMTeX): a pipeline annotated the letters, and annotators then corrected its annotations by
hand. A later record, 15747389, has a second version of these annotations, with other types:
it is not the one that is read. The corpus is read where its authors distribute it, the record 11502329 of Zenodo
(CC BY 4.0): one JSON file for each letter, as the annotation platform INCEpTION exports it, with
the text of the letter and its annotations.

The task is the recognition of the nineteen types of information that the letters have: dates
(`DATE`), names (`NAME_PATIENT`, `NAME_DOCTOR`, `NAME_TITLE`, `NAME_RELATIVE`, `NAME_EXT`,
`NAME_USERNAME`), places (`LOCATION_CITY`, `LOCATION_ZIP`, `LOCATION_STREET`,
`LOCATION_HOSPITAL`, `LOCATION_ORGANIZATION`, `LOCATION_COUNTRY`), contact details
(`CONTACT_PHONE`, `CONTACT_FAX`, `CONTACT_EMAIL`), identifiers (`ID`), ages (`AGE`) and
professions (`PROFESSION`). Seven of them are in the letters once or twice. One annotation has
no type, and is not read. `drbenchmark.corpus.brat` says how the letters are made sentences,
with one label for each word.

**The corpus has no splits**: the converter splits its letters, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%).

    python -m drbenchmark.corpus.cli download GraSCCo

Its directory has `grascco_phi_annotation_json/`, as the archive
`grascco_phi_annotation_json.zip` unpacks: a file `<letter>.txt_phi.json` for each letter.
"""

import json
import os

from ... import brat, splits
from ...base import Corpus
from ...sources import Zenodo

DOCUMENTS = "grascco_phi_annotation_json"
# What the name of the file of a letter ends with
END = ".txt_phi.json"
# The types of information that the letters have, in the order of the classes of the words: alphabetical
LABELS = (
    "AGE", "CONTACT_EMAIL", "CONTACT_FAX", "CONTACT_PHONE", "DATE", "ID", "LOCATION_CITY", "LOCATION_COUNTRY", "LOCATION_HOSPITAL", "LOCATION_ORGANIZATION",
    "LOCATION_STREET", "LOCATION_ZIP", "NAME_DOCTOR", "NAME_EXT", "NAME_PATIENT", "NAME_RELATIVE", "NAME_TITLE", "NAME_USERNAME", "PROFESSION")
# The types of what a file has: the text of a letter, and an annotation of protected health information, whose type is its `kind`
TEXT, ANNOTATION = "uima.cas.Sofa", "webanno.custom.PHI"


def letter_of(path):
    """The text of a letter and its annotations, from its file: (text, [(start, end, label)])."""
    with open(path, encoding="utf-8") as f:
        structures = json.load(f)["%FEATURE_STRUCTURES"]
    texts = [structure["sofaString"] for structure in structures if structure.get("%TYPE") == TEXT]
    if len(texts) != 1:
        raise ValueError(f"{path} has {len(texts)} texts: the file of a letter has one")
    fragments = [(structure["begin"], structure["end"], structure.get("kind")) for structure in structures if structure.get("%TYPE") == ANNOTATION]
    return texts[0], [fragment for fragment in fragments if fragment[2] in LABELS and fragment[1] > fragment[0]]


class GraSCCo(Corpus):
    source = Zenodo(11502329, {"grascco_phi_annotation_json.zip": "f78b4521b087a64c85f7f933a1e737d6bf14fbeef246866a7a0ef7696349a52a"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/11502329"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: its three splits, in sentences. It has no subset."""
        letters = os.path.join(directory, DOCUMENTS)
        names = sorted(name[:-len(END)] for name in os.listdir(letters) if name.endswith(END)) if os.path.isdir(letters) else []
        if not names:
            raise FileNotFoundError(f"{letters} {'has no letter' if os.path.isdir(letters) else 'does not exist'}: the directory of GraSCCo has {DOCUMENTS}/, as its archive "
                                    f"grascco_phi_annotation_json.zip unpacks, with a file `<letter>{END}` for each letter")
        where = splits.split(names)
        documents = {split: [] for split in ("train", "validation", "test")}
        for name in names:
            documents[where[name]].append((name, *letter_of(os.path.join(letters, name + END))))
        return brat.corpus_of(documents, LABELS)
