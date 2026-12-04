"""WL: referrals of the Chilean public health system in Spanish, annotated by hand with clinical entities.

The Chilean Waiting List corpus has medical and dental referrals for a consultation with a
specialist, from the waiting list of the public hospitals of Chile: short texts that say what
the patient is suspected of, and why. They are annotated with clinical entities. The corpus is
read where its authors distribute it, the repository `plncmm/wl` of the HuggingFace Hub, in
CoNLL files, with its own splits. **Its licence is CC BY-NC-SA 4.0**, as the record of the
corpus on Zenodo says (7555181): the loading script of this repository, which has no card, says
CC BY 4.0, and the stricter one is given here.

The entities of the corpus are nested. These files have one label for each word: the task is the
recognition of the entities as they give them, eleven types of which the record counts ten.

- `Disease`, `Sign_or_Symptom`, `Clinical_Finding`, `Laboratory_or_Test_Result`: what a patient has;
- `Diagnostic_Procedure`, `Laboratory_Procedure`, `Therapeutic_Procedure`: what is done;
- `Medication`, `Body_Part`, `Family_Member`, `Abbreviation`.

    python -m drbenchmark.corpus.cli download WL

Its directory has `train.conll`, `dev.conll` and `test.conll`: one word per line with its label,
and an empty line after each sentence. **An example is a sentence of a referral**: the files do
not say which sentences are the ones of a referral, and their splits are not made of whole
referrals.
"""

import os

from ... import conll
from ...base import Corpus
from ...sources import HubFiles

# The file of each split: the validation set is the one that the corpus calls `dev`
FILES = {"train": "train.conll", "validation": "dev.conll", "test": "test.conll"}
# The entities of the task, in the order of the classes of the words: the one of the loading script of the repository
LABELS = ("Disease", "Medication", "Abbreviation", "Body_Part", "Family_Member", "Sign_or_Symptom", "Laboratory_or_Test_Result", "Clinical_Finding",
          "Diagnostic_Procedure", "Laboratory_Procedure", "Therapeutic_Procedure")


class WL(Corpus):
    source = HubFiles("plncmm/wl", "23598273ec0b11157955df3c97e10c650793f6a8", {
        "train.conll": "e385449eeba0f9cff435a9903dab02591f1d5080dd10c22c7ee5085edc45feeb",
        "dev.conll": "77dc5f2fa3309ae624c4e4045d008a91af86c1bcd5b89212b8d771a9f522ef55",
        "test.conll": "49b3bfbd7de7925613c91ce62ec735d814026a1b301235e2869098aa307f5839",
    })
    licence = "cc-by-nc-sa-4.0"
    homepage = "https://huggingface.co/datasets/plncmm/wl"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its files: its three splits. It has no subset."""
        return conll.corpus({split: os.path.join(directory, name) for split, name in FILES.items()}, LABELS, "WL")
