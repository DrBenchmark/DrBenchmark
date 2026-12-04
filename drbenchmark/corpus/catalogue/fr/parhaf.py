"""PARHAF: clinical reports of fictional patients, written by medical residents of twenty specialties.

The corpus is read where its authors distribute it, the repository `HealthDataHub/PARHAF` of the
HuggingFace Hub (CC BY 4.0 and Etalab 2.0). A patient has from one to three reports: a
hospitalisation, a consultation, an operation, a pathology report... The task of the benchmark
is to find the specialty that a report was written in.

- **An example is a report**, with the specialty of its patient. The title of a report, which is
  its first line and often names the specialty (`Compte rendu d'hospitalisation du service de
  Pneumologie`), is taken out of the text that a model reads: it is kept in the column `header`.
- **The corpus is distributed as one set**: its test set is not published. The converter splits
  it, always in the same way (`drbenchmark.corpus.splits`): the patients of each specialty are
  split in a training (70%), a validation (10%) and a test set (20%), and the reports of a
  patient are all in the split of the patient.

    python -m drbenchmark.corpus.cli download PARHAF

Its directory has `data/train-00000-of-00001.parquet`.
"""

import os
import tempfile

from ... import splits
from ...base import Corpus
from ...sources import HubFiles

FILE = os.path.join("data", "train-00000-of-00001.parquet")
SPLITS = ("train", "validation", "test")

# The specialties, as the corpus names them: the classes of the task
SPECIALTIES = (
    "ANATOMOPATHOLOGIE", "CANCERO ADULTE", "CARDIOLOGIE", "CHIR ORTHO ET TRAUMATO", "CHIR.CARDIO-VASC.", "CHIRURGIE VISCERALE", "GYNECOLOGIE",
    "HEMATOLOGIE CLINIQUE", "HEPATO-GASTRO-ENTERO", "MALADIES INFECTIEUSES", "MEDECINE GERIATRIQUE", "MEDECINE INTER-SPECIALITES", "MEDECINE INTERNE",
    "MEDECINE PEDIATRIQUE", "NEPHROLOGIE", "NEUROLOGIE", "OBSTETRIQUE", "PNEUMOLOGIE", "REANIMATION", "UROLOGIE",
)


class PARHAF(Corpus):
    source = HubFiles("HealthDataHub/PARHAF", "60426ccdbbbb335e0281f2e5c236b89100ffbd42", {
        "data/train-00000-of-00001.parquet": "e125c9e9726a3472227c94f54ec8a476c98b9dbabab4e52192021417985dfc85",
    })
    licence = "cc-by-4.0 and etalab-2.0"
    homepage = "https://huggingface.co/datasets/HealthDataHub/PARHAF"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its file: its three splits. It has no subset."""
        import datasets

        path = os.path.join(directory, FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist: the directory of PARHAF has {FILE}")
        with tempfile.TemporaryDirectory(prefix="drbenchmark_") as cache:
            # The file is read in memory: `datasets` keeps nothing of it
            patients = list(datasets.Dataset.from_parquet(path, cache_dir=cache, keep_in_memory=True))
        by_specialty = {}
        for patient in patients:
            by_specialty.setdefault(patient["specialty"], []).append(patient["id"])
        split_of = splits.stratified(by_specialty)
        examples = {split: [] for split in SPLITS}
        for patient in patients:
            examples[split_of[patient["id"]]].extend(examples_of(patient))
        return datasets.DatasetDict({split: datasets.Dataset.from_list(examples[split], features=features()) for split in SPLITS})


def features():
    """The columns of the corpus: a report, and the specialty of its patient."""
    import datasets

    return datasets.Features({
        "id": datasets.Value("string"),
        "patient_id": datasets.Value("string"),
        "document_type": datasets.Value("string"),
        "header": datasets.Value("string"),
        "text": datasets.Value("string"),
        "specialty": datasets.ClassLabel(names=list(SPECIALTIES)),
    })


def documents_of(patient):
    """The reports of a patient: [{type, header, text}]. A file has them as lists of types, of headers and of texts."""
    documents = patient["documents"]
    if isinstance(documents, dict):
        documents = [dict(zip(documents, values)) for values in zip(*documents.values())]
    return documents


def without_header(text, header):
    """The text of a report without its title, which is its first line."""
    if header and text.startswith(header):
        text = text[len(header):]
    return text.strip()


def examples_of(patient):
    """The examples of a patient: one for each of its reports."""
    if patient["specialty"] not in SPECIALTIES:
        raise ValueError(f"PARHAF has a specialty that is not known: {patient['specialty']!r}")
    for number, document in enumerate(documents_of(patient), start=1):
        header = document.get("header") or ""
        yield {
            "id": f"{patient['id']}-{number}",
            "patient_id": patient["id"],
            "document_type": document.get("type") or "",
            "header": header,
            "text": without_header(document.get("text") or "", header),
            "specialty": SPECIALTIES.index(patient["specialty"]),
        }
