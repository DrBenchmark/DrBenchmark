"""DiaMED: clinical cases in French, annotated with a chapter of the ICD-10.

DiaMED is a corpus of 739 clinical cases collected from an open-access journal, The Pan African
Medical Journal, and annotated by hand into the 22 chapters of the International Classification
of Diseases, 10th Revision (ICD-10): the general type of a disease or of an injury. It has no
subset.

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/DiaMED`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class DiaMED(Corpus):
    source = Hub("DrBenchmark/DiaMED")
    homepage = "https://huggingface.co/datasets/DrBenchmark/DiaMED"
