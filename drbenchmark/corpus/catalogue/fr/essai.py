"""ESSAI: clinical trial protocols in French, annotated for four tasks.

ESSAI is a corpus of clinical trial protocols, split into 7,247 sentences, annotated for the
same four tasks as CAS. Each of its subsets has the annotations of a task: the part of speech of
the words (`pos`), whether a sentence contains a negation, a speculation, both or none (`cls`),
and the scope of the negations (`ner_neg`) and of the speculations (`ner_spec`).

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/ESSAI`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class ESSAI(Corpus):
    source = Hub("DrBenchmark/ESSAI")
    homepage = "https://web.archive.org/web/20240506123112/http://clementdalloux.fr/?page_id=28"
    subsets = ("pos", "cls", "ner_neg", "ner_spec")
