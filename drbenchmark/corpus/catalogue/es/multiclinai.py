"""MultiClinAI: clinical cases in seven languages, annotated with the mentions of diseases, of symptoms and of procedures.

MultiClinAI (Multilingual Clinical Entity Annotation Projection and Extraction) is the corpus of
the shared task of this name of the workshop SMM4H-HeaRD 2026: 1,258 clinical cases in Spanish,
750 training cases of the corpora DisTEMIST, SympTEMIST and MedProcNER and the 508 cases of
CardioCCC, with their annotations, and the same cases in Czech, Dutch, English, Italian,
Romanian and Swedish. For these languages, its authors translated the cases and, on their own,
the mentions that are annotated in them, by machine (DeepL), found the translated mentions in
the translated cases, and had bilingual clinical experts validate the result. The corpus is read
where its authors distribute it, the record 19334278 of Zenodo (CC BY 4.0).

A subset is the cases with the mentions of one entity, in a language: `disease` (`DISEASE`),
`symptom` (`SYMPTOM`) and `procedure` (`PROCEDURE`) in Spanish, and `disease_it` for the diseases
in Italian. The texts of a case differ a little from one entity to the other, in the languages
that were translated. The subsets of another language are saved when they are asked for
(`python -m drbenchmark.corpus.cli download MultiClinAI --languages it nl`), and a task reads them
under its name followed by the language, `multiclinai-ner_disease@it`.

**Only the training set of the task has its annotations**: its test set is distributed as texts
alone. The converter splits the cases of the training set, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%): a
case is in the same split for every entity and in every language. `drbenchmark.corpus.brat` says
how the cases are made sentences, with one label for each word.

**The archive is 3.1 GB, and has 1.4 million files**: the texts of the test and background sets
of the task. The files that are unpacked are the ones of the annotated training sets, about
50,000 of them. The subsets are made of the same archive, which is downloaded once for the ones
that a command saves.

    python -m drbenchmark.corpus.cli download MultiClinAI

Its directory has, in `MultiClinAI-training+NER_test_bg+CORPUS_test_bg_v1.3_260330/MultiClinNER/`,
a directory for each language, `MultiClinNER-es/MultiClinNER-es-train/`, with a directory for
each entity, `MultiClinNER-es-train-disease/`: the text files of the cases (`txt/`) and the table
of their entities (`tsv/`).
"""

import os

from ... import brat, splits
from ...base import Corpus
from ...sources import Zenodo

ROOT = "MultiClinAI-training+NER_test_bg+CORPUS_test_bg_v1.3_260330"
ARCHIVE = {ROOT + ".zip": "64fda168f054469b214002298e11b8e8c68253a99474ff19776383276be31258"}
# The entity of each subset: its name in the archive, and the label of its mentions
ENTITIES = {"disease": "DISEASE", "symptom": "SYMPTOM", "procedure": "PROCEDURE"}
# The languages of the corpus, each with the code that its directories have in the archive: the Spanish cases are the ones of the corpus
LANGUAGES = {"es": "es", "cs": "cz", "en": "en", "it": "it", "nl": "nl", "ro": "ro", "sv": "sv"}
# A label that one mention of the Italian tables has, the Spanish word for a symptom, and the label that it is read as
MISSPELT = {"SINTOMA": "SYMPTOM"}


def annotated(name):
    """Whether a file of the archive is one of the annotated training sets of the recognition subtask, which are what is unpacked of it."""
    return "/MultiClinNER/" in name and "-train/" in name


def subsets_in(language):
    """The subsets of a language, in the order of the entities: `disease` in Spanish, `disease_it` in Italian."""
    return tuple(entity if language == "es" else f"{entity}_{language}" for entity in ENTITIES)


class MultiClinAI(Corpus):
    # Every subset is made of the same archive, whose annotated training sets are unpacked
    source = Zenodo(19334278, {subset: ARCHIVE for language in LANGUAGES for subset in subsets_in(language)}, unpacked=annotated)
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/19334278"
    subsets = subsets_in("es")
    others = {language: subsets_in(language) for language in LANGUAGES if language != "es"}

    def convert(self, directory, subset=None):
        """A subset of the corpus, from the directory that its archive is unpacked in: the cases of the training set of the task, split in three, in sentences."""
        entity, _, language = (subset or "").partition("_")
        language = language or "es"
        if entity not in ENTITIES or language not in LANGUAGES or subset not in subsets_in(language):
            raise ValueError(f"MultiClinAI has no subset {subset}: its subsets are {', '.join(ENTITIES)} in Spanish, and the same ones followed by the code of another of its "
                             f"languages, as disease_it: {', '.join(self.others)}")
        name = f"MultiClinNER-{LANGUAGES[language]}-train-{entity}"
        place = os.path.join(directory, ROOT, "MultiClinNER", f"MultiClinNER-{LANGUAGES[language]}", f"MultiClinNER-{LANGUAGES[language]}-train", name)
        label = ENTITIES[entity]
        try:
            cases = brat.Table(os.path.join(place, "txt"), os.path.join(place, "tsv", name + ".tsv")).documents((label, *MISSPELT))
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{error}: the directory of MultiClinAI has the cases of this subset and the table of their entities there, as its archive {ROOT}.zip unpacks")
        # A case has the same number in every language and for every entity: what ends the name of its document
        numbers = {case: case.rpartition("-")[2] for case, _, _ in cases}
        where = splits.split(sorted(set(numbers.values())))
        documents = {split: [] for split in ("train", "validation", "test")}
        for case, text, fragments in cases:
            documents[where[numbers[case]]].append((case, text, [(start, end, label) for start, end, read in fragments if MISSPELT.get(read, read) == label]))
        return brat.corpus_of(documents, (label,))
