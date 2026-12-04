"""MEDDOCAN: clinical cases in Spanish, annotated by hand with the personal data that anonymisation removes.

MEDDOCAN (Medical Document Anonymization) has 1,000 clinical cases in Spanish, to which personal
data that are not the ones of real patients were added, as they are written in medical records.
They are annotated with 22 types of protected health information, for the track of this name of
IberLEF 2019. The corpus is read where its authors distribute it, the record 4279323 of Zenodo
(CC BY 4.0), in the BRAT standoff format, with its own splits.

The task is the recognition of these 22 entities: names (`NOMBRE_SUJETO_ASISTENCIA`,
`NOMBRE_PERSONAL_SANITARIO`), dates (`FECHAS`), places (`TERRITORIO`, `CALLE`, `PAIS`,
`HOSPITAL`), identifiers, contact details, age, sex and profession. `LABELS` has them in
alphabetical order. `drbenchmark.corpus.brat` says how the documents are made sentences, with one
label for each word.

    python -m drbenchmark.corpus.cli download MEDDOCAN

Its directory has `meddocan/train/brat/`, `meddocan/dev/brat/` and `meddocan/test/brat/`, as the
archive `meddocan.zip` unpacks: a text file and an annotation file for each document.
"""

import os

from ... import brat
from ...base import Corpus
from ...sources import Zenodo

# The directory of the documents of each split, in the archive: the validation set is the one that the corpus calls `dev`
DOCUMENTS = {split: os.path.join("meddocan", name, "brat") for split, name in (("train", "train"), ("validation", "dev"), ("test", "test"))}
# The entities of the task, in the order of the classes of the words: alphabetical
LABELS = (
    "CALLE", "CENTRO_SALUD", "CORREO_ELECTRONICO", "EDAD_SUJETO_ASISTENCIA", "FAMILIARES_SUJETO_ASISTENCIA", "FECHAS", "HOSPITAL", "ID_ASEGURAMIENTO",
    "ID_CONTACTO_ASISTENCIAL", "ID_EMPLEO_PERSONAL_SANITARIO", "ID_SUJETO_ASISTENCIA", "ID_TITULACION_PERSONAL_SANITARIO", "INSTITUCION",
    "NOMBRE_PERSONAL_SANITARIO", "NOMBRE_SUJETO_ASISTENCIA", "NUMERO_FAX", "NUMERO_TELEFONO", "OTROS_SUJETO_ASISTENCIA", "PAIS", "PROFESION",
    "SEXO_SUJETO_ASISTENCIA", "TERRITORIO")


class MEDDOCAN(Corpus):
    source = Zenodo(4279323, {"meddocan.zip": "d0e4708b58689bc1440ede6f89e017e58d667827d927827622d73810cd68eac3"})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/4279323"

    def convert(self, directory, subset=None):
        """The corpus, from the directory that its archive is unpacked in: its three splits, in sentences. It has no subset."""
        return brat.corpus_of_splits({split: os.path.join(directory, documents) for split, documents in DOCUMENTS.items()}, LABELS, "MEDDOCAN", "meddocan.zip")
