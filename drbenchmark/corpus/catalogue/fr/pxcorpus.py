"""PxCorpus: transcribed drug prescriptions that were dictated in French, annotated with entities and with intents.

PxCorpus is a corpus of spoken language understanding on medical drug prescriptions: 4 hours of
transcribed and annotated dialogues, 1,981 recordings of 55 participants, experts and
non-experts. The words of an utterance have one of 38 classes, in the IOB2 format, and an
utterance has one of 4 intents (medical prescription, replace, negate or none). It has no
subset: the two tasks of the benchmark read the same utterances.

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/PxCorpus`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class PxCorpus(Corpus):
    source = Hub("DrBenchmark/PxCorpus")
    homepage = "https://zenodo.org/record/6524162"
