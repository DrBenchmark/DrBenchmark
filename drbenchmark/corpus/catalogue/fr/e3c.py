"""E3C: clinical narratives in five languages, annotated with clinical entities and with temporal information.

E3C is a multilingual corpus of clinical narratives, in French, English, Italian, Spanish and
Basque. A language has two subsets, one for each type of annotation: the clinical entities, as
pathologies (`French_clinical`), and the temporal information and factuality, as events
(`French_temporal`).

The benchmark has the French subsets. The ones of the other languages are saved when they are
asked for (`python -m drbenchmark.corpus.cli download E3C --languages en it`), and a task reads
them under its name followed by the language, `e3c-ner_clinical@en`.

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/E3C`, with
the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class E3C(Corpus):
    source = Hub("DrBenchmark/E3C")
    homepage = "https://github.com/hltfbk/E3C-Corpus"
    subsets = ("French_clinical", "French_temporal")
    others = {
        "eu": ("Basque_clinical", "Basque_temporal"),
        "en": ("English_clinical", "English_temporal"),
        "it": ("Italian_clinical", "Italian_temporal"),
        "es": ("Spanish_clinical", "Spanish_temporal"),
    }
