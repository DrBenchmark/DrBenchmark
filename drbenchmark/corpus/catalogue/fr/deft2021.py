"""DEFT-2021: clinical cases in French, annotated with fine-grained entities and with the clinical profile of the patient.

DEFT-2021 is a subset of 275 clinical cases taken from DEFT-2019, annotated for two tasks of the
French Text Mining Challenge. Each of its subsets has the data of a task:

- `ner`: 13 types of entities;
- `cls`: the clinical profile of the patient, from the diseases, signs or symptoms that the case
  mentions. A case has several labels, among 23 axes derived from Chapter C of the Medical
  Subject Headings (MeSH).

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/DEFT2021`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class DEFT2021(Corpus):
    source = Hub("DrBenchmark/DEFT2021")
    homepage = "https://aclanthology.org/2021.jeptalnrecital-deft.1/"
    subsets = ("cls", "ner")
