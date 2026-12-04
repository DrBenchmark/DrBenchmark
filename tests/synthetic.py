"""Tiny synthetic datasets with the same schema as the datasets of the benchmark.

They let the recipes run end to end without network access and without the real data.
Only the columns read by the training scripts are generated. The label names follow the
style of the real ones (IOB2 tags, `B_scope_neg`, ICD-10 chapters, ...), but most label
sets are shortened.
"""

import functools
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value

WORDS = (
    "le patient présente une douleur thoracique aiguë depuis trois jours sans fièvre ni toux "
    "avec dyspnée modérée traitement par aspirine et repos examen clinique normal"
).split()

# Number of examples of each split. 12 training examples keep the arithmetic of the
# gradient accumulation tests simple (see tests/train/test_recipes.py).
SPLIT_SIZES = {"train": 12, "validation": 6, "test": 6}


def sentence(i):
    """Deterministic sentence of 6 to 10 words."""
    start = i % len(WORDS)
    words = WORDS[start:] + WORDS[:start]
    return words[:6 + i % 5]


def text(i):
    return " ".join(sentence(i))


def tags(i, n_labels):
    """One tag per word of `sentence(i)`, cycling through every label."""
    return [(i + j) % n_labels for j in range(len(sentence(i)))]


def one_hot(i, n_labels):
    """One or two active labels per example."""
    active = {i % n_labels}
    if i % 2:
        active.add((i + 1) % n_labels)
    return sorted(active)


def build(columns, features):
    """Build the three splits of a dataset from column generators.

    `columns` maps a column name to a function of the example index.
    """
    splits = {}
    offset = 0
    for split, size in SPLIT_SIZES.items():
        indices = range(offset, offset + size)
        splits[split] = Dataset.from_dict(
            {name: [make(i) for i in indices] for name, make in columns.items()},
            features=Features(features),
        )
        offset += size
    return DatasetDict(splits)


def token_classification(labels, tag_column="ner_tags", extra_columns=None, extra_features=None, first=0):
    """Sentences with a label for each word. `first` is the number of the first sentence: other sentences for another number."""
    columns = {
        "id": str,
        "tokens": lambda i: sentence(first + i),
        tag_column: lambda i: tags(first + i, len(labels)),
    }
    features = {
        "id": Value("string"),
        "tokens": Sequence(Value("string")),
        tag_column: Sequence(ClassLabel(names=labels)),
    }
    columns.update(extra_columns or {})
    features.update(extra_features or {})
    return build(columns, features)


def multi_label(labels, text_column):
    def one_hot_vector(i):
        active = one_hot(i, len(labels))
        return [float(j in active) for j in range(len(labels))]

    return build(
        {
            "id": str,
            text_column: text,
            "specialities": lambda i: one_hot(i, len(labels)),
            "specialities_one_hot": one_hot_vector,
        },
        {
            "id": Value("string"),
            text_column: Value("string"),
            "specialities": Sequence(ClassLabel(names=labels)),
            "specialities_one_hot": Sequence(Value("float32")),
        },
    )


POS_TAGS = ["B-ADJ", "B-DET:ART", "B-NOM", "B-PRP", "B-PUN", "B-SENT", "B-VER:", "B-VER:pres"]
NEGATION_CLASSES = ["negation_speculation", "negation", "neutral", "speculation"]
UMLS_TAGS = ["O", "B-ANAT", "I-ANAT", "B-CHEM", "I-CHEM", "B-DISO", "I-DISO", "B-PROC", "I-PROC"]
# The classes of the abstracts of MantraGSC in the other languages than French: one that the French ones do not have, and one less
UMLS_TAGS_ELSEWHERE = ["O", "B-ANAT", "B-CHEM", "I-CHEM", "B-DISO", "I-DISO", "B-PROC", "I-PROC", "B-GEOG"]
E3C_TAGS = {
    "clinical": ["O", "B-CLINENTITY", "I-CLINENTITY"],
    "temporal": ["O", "B-EVENT", "B-ACTOR", "B-BODYPART", "B-TIMEX3", "B-RML", "I-EVENT", "I-ACTOR", "I-BODYPART", "I-TIMEX3", "I-RML"],
}
# The languages of the corpora that have several, as their subsets name them, the French one first. The subsets of the other
# languages have other sentences than the French ones, with the same words: the tiny models of the tests know no other word
E3C_LANGUAGES = ("French", "Basque", "English", "Italian", "Spanish")
MANTRAGSC_SUBSETS = {"fr": ("emea", "medline", "patents"), "de": ("emea", "medline", "patents"), "en": ("emea", "patents"), "es": ("emea", "medline"), "nl": ("emea", "medline")}


def cas_like(negation_tags, speculation_tags, first=0):
    """CAS and ESSAI share their schema: the scope labels differ, and the sentences that are classified, which begin at the sentence `first`.

    A model that is asked about the test set of the other corpus reads other sentences than the ones of its own, under
    other identifiers: the number of their sentence.
    """
    return {
        "pos": token_classification(POS_TAGS, tag_column="pos_tags"),
        "cls": build(
            {"id": lambda i: str(first + i), "tokens": lambda i: sentence(first + i), "label": lambda i: i % len(NEGATION_CLASSES)},
            {"id": Value("string"), "tokens": Sequence(Value("string")), "label": ClassLabel(names=NEGATION_CLASSES)},
        ),
        "ner_neg": token_classification(negation_tags),
        "ner_spec": token_classification(speculation_tags),
    }


def french_med_mcqa():
    answers = [[0], [1, 2], [0, 3, 4], [4], [0, 1, 2, 3], [0, 1, 2, 3, 4], [2, 3]]
    letters = ["a", "b", "c", "d", "e"]
    columns = {
        "id": str,
        "question": text,
        "correct_answers": lambda i: answers[i % len(answers)],
        "number_correct_answers": lambda i: len(answers[i % len(answers)]) - 1,
    }
    features = {
        "id": Value("string"),
        "question": Value("string"),
        "correct_answers": Sequence(ClassLabel(names=letters)),
        "number_correct_answers": ClassLabel(names=["1", "2", "3", "4", "5"]),
    }
    for rank, letter in enumerate(letters):
        columns[f"answer_{letter}"] = lambda i, rank=rank: text(i + rank + 1)
        features[f"answer_{letter}"] = Value("string")
    return build(columns, features)


def sentences_of_documents(labels):
    """The sentences of documents with the entities of some labels, as `drbenchmark.corpus.brat` gives them: three sentences for a document."""
    names = ["O"] + [f"{prefix}-{label}" for label in labels for prefix in ("B", "I")]
    return token_classification(names, extra_columns={"document_id": lambda i: f"document-{i // 3}"}, extra_features={"document_id": Value("string")})


def questions(answers, columns=None, features=None):
    """Questions with five answers to choose among, as the converters of the corpora of questions give them: `answers` are the sets of right answers.

    `columns` are the other columns of the corpus, and the ones that it has otherwise; `features` the types of the ones that are not texts.
    """
    letters = ["a", "b", "c", "d", "e"]
    made = {"id": str, "question": text, "correct_answers": lambda i: answers[i % len(answers)]}
    types = {"id": Value("string"), "question": Value("string"), "correct_answers": Sequence(ClassLabel(names=letters))}
    for rank, letter in enumerate(letters):
        made[f"answer_{letter}"] = lambda i, rank=rank: text(i + rank + 1)
        types[f"answer_{letter}"] = Value("string")
    made.update(columns or {})
    types.update({name: Value("string") for name in made if name not in types})
    types.update(features or {})
    return build(made, types)


def medi_qal(answers):
    """MediQAl: a question out of two comes with a clinical case."""
    return questions(answers, {
        "clinical_case": lambda i: text(i + 7) if i % 2 else "",
        "medical_subject": lambda i: ["Cardiology", "Neurology"][i % 2], "question_type": lambda i: ["Understanding", "Reasoning"][i % 2],
    })


def med_exp_qa():
    """MedExpQA: a question out of two has four answers, and its fifth one is empty."""
    return questions(
        [[0], [1], [2], [3], [4], [2]],
        {"answer_e": lambda i: text(i + 5) if i % 2 == 0 else "", "explanation": lambda i: text(i + 9), "type": lambda i: ["PÉDIATRIE", "NEUROLOGIE"][i % 2],
         "year": lambda i: 2011 + i % 12},
        {"year": Value("int32")},
    )


def head_qa():
    """HEAD-QA: a question out of two has four answers, and its fifth one is empty; a question has its examination, its field and its year, and may be about an image."""
    return questions(
        [[0], [1], [2], [3], [4], [2]],
        {"answer_e": lambda i: text(i + 5) if i % 2 == 0 else "", "exam": lambda i: f"Cuaderno_{2013 + i % 5}_1_{'ME'[i % 2]}", "category": lambda i: ["medicine", "nursing"][i % 2],
         "year": lambda i: 2013 + i % 5, "image": lambda i: i % 7 == 0},
        {"year": Value("int32"), "image": Value("bool")},
    )


def summaries_of_experiments():
    """The corpus of CLEF eHealth 2019: summaries of animal experiments with their parts, the text that is read of them, and several codes of the ICD-10."""
    labels, parts = ["C00-C97", "II", "IX", "VI"], ("title", "goals", "harms", "replacement", "reduction", "refinement")

    def one_hot_vector(i):
        active = one_hot(i, len(labels))
        return [float(j in active) for j in range(len(labels))]

    return build(
        {"id": str, "text": text, **{part: (lambda i, rank=rank: text(i + rank)) for rank, part in enumerate(parts)},
         "specialities": lambda i: one_hot(i, len(labels)), "specialities_one_hot": one_hot_vector},
        {"id": Value("string"), "text": Value("string"), **{part: Value("string") for part in parts},
         "specialities": Sequence(ClassLabel(names=labels)), "specialities_one_hot": Sequence(Value("float32"))},
    )


def questions_of_four():
    """Questions with four answers and one right one, each with its subject: the Italian translations of MedQA and of MedMCQA."""
    letters = ["a", "b", "c", "d"]
    made = {"id": str, "question": text, "correct_answers": lambda i: [i % 4], "subject": lambda i: ["Pathology", "Anatomy"][i % 2]}
    types = {"id": Value("string"), "question": Value("string"), "correct_answers": Sequence(ClassLabel(names=letters)), "subject": Value("string")}
    for rank, letter in enumerate(letters):
        made[f"answer_{letter}"] = lambda i, rank=rank: text(i + rank + 1)
        types[f"answer_{letter}"] = Value("string")
    return build(made, types)


def parhaf():
    """PARHAF: reports of four of its twenty specialties, two for each patient."""
    from drbenchmark.corpus.catalogue.fr.parhaf import SPECIALTIES

    kinds = ["CRH", "CRC", "CRO", "ANAPATH"]
    return build(
        {"id": lambda i: f"{SPECIALTIES[i % 4]}-{i // 2:05d}-{i % 2 + 1}", "patient_id": lambda i: f"{SPECIALTIES[i % 4]}-{i // 2:05d}", "document_type": lambda i: kinds[i % 4],
         "header": lambda i: "Compte rendu", "text": text, "specialty": lambda i: i % 4},
        {"id": Value("string"), "patient_id": Value("string"), "document_type": Value("string"), "header": Value("string"), "text": Value("string"),
         "specialty": ClassLabel(names=list(SPECIALTIES))},
    )


def fr_b_med_qa():
    """FrBMedQA: a question in which an entity is missing, its three candidates and its passage."""
    words = ["douleur", "fièvre", "toux"]
    return build(
        {"id": str, "passage": text, "question": lambda i: f"le patient présente une @placeholder depuis {i} jours", "candidates": lambda i: " | ".join(words[i % 3:] + words[:i % 3]),
         "answer": lambda i: i % 3},
        {"id": Value("string"), "passage": Value("string"), "question": Value("string"), "candidates": Value("string"), "answer": ClassLabel(names=[str(number) for number in range(39)])},
    )


def px_corpus():
    intents = ["medical_prescription", "negate", "none", "replace"]
    return token_classification(
        ["O", "B-A", "B-drug", "I-drug", "B-dos_val", "B-dos_uf", "B-rhythm_tdte"],
        extra_columns={"text": text, "label": lambda i: i % len(intents)},
        extra_features={"text": Value("string"), "label": ClassLabel(names=intents)},
    )


def dia_med():
    chapters = [
        "A00-B99  Certain infectious and parasitic diseases",
        "C00-D49  Neoplasms",
        "G00-G99  Diseases of the nervous system",
        "J00-J99  Diseases of the respiratory system",
    ]
    return build(
        {"identifier": str, "clinical_case": text, "icd-10": lambda i: i % len(chapters)},
        {"identifier": Value("string"), "clinical_case": Value("string"), "icd-10": ClassLabel(names=chapters)},
    )


def build_all():
    """Return every dataset used by the recipes, as {recipe: {subset: DatasetDict}}.

    The subset `None` stands for the datasets that have a single configuration: the
    recipes read them in the directory `default/` of their corpus.
    """
    return {
        "cas": cas_like(["O", "B_scope_neg", "I_scope_neg"], ["O", "B_xcope_inc", "I_xcope_inc"]),
        "essai": cas_like(
            ["O", "B_cue_neg", "B_scope_neg", "I_scope_neg"],
            ["O", "B_cue_spec", "B_scope_spec", "I_scope_spec"],
            first=4,
        ),
        "quaero": {subset: token_classification(UMLS_TAGS) for subset in ("emea", "medline")},
        "e3c": {
            f"{language}_{task}": token_classification(labels, first=7 * number)
            for number, language in enumerate(E3C_LANGUAGES) for task, labels in E3C_TAGS.items()
        },
        "mantragsc": {
            f"{language}_{source}": token_classification(UMLS_TAGS if language == "fr" or source != "medline" else UMLS_TAGS_ELSEWHERE, first=7 * number)
            for number, (language, sources) in enumerate(MANTRAGSC_SUBSETS.items()) for source in sources
        },
        "deft2019": {
            None: token_classification([
                "O", "B-age", "I-age", "B-genre", "I-genre", "B-issue", "I-issue", "B-origine", "I-origine",
            ]),
        },
        "deft2021": {
            "ner": token_classification(["O", "B-anatomie", "I-anatomie", "B-sosy", "I-sosy", "B-dose", "I-dose"]),
            "cls": multi_label(["immunitaire", "infections", "tumeur", "nerveux"], text_column="text"),
        },
        "morfitt": {
            "source": multi_label(["microbiology", "etiology", "virology", "physiology"], text_column="abstract"),
        },
        "parhaf": {None: parhaf()},
        "pxcorpus": {None: px_corpus()},
        "diamed": {None: dia_med()},
        "fracco": {None: sentences_of_documents(["morphologie", "topographie", "differenciation"])},
        "frasimed": {"distemist": sentences_of_documents(["disease"])},
        "frbmedqa": {None: fr_b_med_qa()},
        "frenchmedmcqa": {None: french_med_mcqa()},
        # The French questions, which have no subset, and the ones of the three other languages of the corpus
        "medexpqa": {subset: med_exp_qa() for subset in (None, "en", "es", "it")},
        "mediqal": {
            "mcqu": medi_qal([[0], [1], [2], [3], [4]]),
            "mcqm": medi_qal([[0, 1], [1, 2], [0, 3, 4], [0, 1, 2, 3], [0, 1, 2, 3, 4], [2, 3]]),
        },
        "clister": {
            "source": build(
                {"id": str, "text_1": text, "text_2": lambda i: text(i + 3), "label": lambda i: float(i % 6)},
                {"id": Value("string"), "text_1": Value("string"), "text_2": Value("string"), "label": Value("float32")},
            ),
        },
        "deft2020": {
            "task_1": build(
                {"id": str, "source": text, "cible": lambda i: text(i + 3), "moy": lambda i: float(i % 6)},
                {"id": Value("string"), "source": Value("string"), "cible": Value("string"), "moy": Value("float32")},
            ),
            "task_2": build(
                {
                    "id": str,
                    "source": text,
                    "cible_1": lambda i: text(i + 1),
                    "cible_2": lambda i: text(i + 2),
                    "cible_3": lambda i: text(i + 3),
                    "correct_cible": lambda i: i % 3,
                },
                {
                    "id": Value("string"),
                    "source": Value("string"),
                    "cible_1": Value("string"),
                    "cible_2": Value("string"),
                    "cible_3": Value("string"),
                    "correct_cible": ClassLabel(names=["1", "2", "3"]),
                },
            ),
        },
        # The corpora of the other languages
        "pharmaconer": {None: sentences_of_documents(["NORMALIZABLES", "NO_NORMALIZABLES", "PROTEINAS"])},
        "cantemist": {None: sentences_of_documents(["MORFOLOGIA_NEOPLASIA"])},
        "distemist": {None: sentences_of_documents(["ENFERMEDAD"])},
        "medprocner": {None: sentences_of_documents(["PROCEDIMIENTO"])},
        "meddocan": {
            None: sentences_of_documents([
                "CALLE", "CENTRO_SALUD", "CORREO_ELECTRONICO", "EDAD_SUJETO_ASISTENCIA", "FAMILIARES_SUJETO_ASISTENCIA", "FECHAS", "HOSPITAL",
                "ID_ASEGURAMIENTO", "ID_CONTACTO_ASISTENCIAL", "ID_EMPLEO_PERSONAL_SANITARIO", "ID_SUJETO_ASISTENCIA", "ID_TITULACION_PERSONAL_SANITARIO",
                "INSTITUCION", "NOMBRE_PERSONAL_SANITARIO", "NOMBRE_SUJETO_ASISTENCIA", "NUMERO_FAX", "NUMERO_TELEFONO", "OTROS_SUJETO_ASISTENCIA", "PAIS",
                "PROFESION", "SEXO_SUJETO_ASISTENCIA", "TERRITORIO"]),
        },
        "meddoprof": {
            "ner": sentences_of_documents(["PROFESION", "SITUACION_LABORAL", "ACTIVIDAD"]),
            "class": sentences_of_documents(["PACIENTE", "FAMILIAR", "SANITARIO", "OTROS"]),
        },
        "meddoplace": {
            None: sentences_of_documents([
                "GPE_NOM", "GPE_GEN", "GEO_NOM", "GEO_GEN", "FAC_NOM", "FAC_GEN", "DEPARTAMENTO", "TRANSPORTE", "COMUNIDAD", "IDIOMA"]),
        },
        "ctebmsp": {
            "umls": sentences_of_documents(["ANAT", "CHEM", "CONC", "DEVI", "DISO", "GENE", "LIVB", "PHYS", "PROC"]),
            "cues": sentences_of_documents(["Neg_cue", "Spec_cue"]),
        },
        "symptemist": {None: sentences_of_documents(["SINTOMA"])},
        "livingner": {None: sentences_of_documents(["SPECIES", "HUMAN"])},
        "multicardioner": {"disease": sentences_of_documents(["ENFERMEDAD"]), **{subset: sentences_of_documents(["FARMACO"]) for subset in ("drug", "drug_en", "drug_it")}},
        "wl": {None: token_classification(["O"] + [f"{prefix}-{label}" for label in ("Disease", "Medication", "Abbreviation", "Body_Part", "Family_Member", "Sign_or_Symptom", "Laboratory_or_Test_Result", "Clinical_Finding", "Diagnostic_Procedure", "Laboratory_Procedure", "Therapeutic_Procedure") for prefix in "BI"])},
        "codiesp": {subset: multi_label(codes, text_column="text") for subset, codes in (("diagnoses", ["a23.9", "n44.8", "r52", "r60.9"]), ("procedures", ["3e02329", "bn20", "bw03zzz"]))},
        "multiclinai": {(entity if language == "es" else f"{entity}_{language}"): sentences_of_documents([entity.upper()])
                        for language in ("es", "cs", "en", "it", "nl", "ro", "sv") for entity in ("disease", "symptom", "procedure")},
        "headqa": {subset: head_qa() for subset in (None, "en")},
        "headqav2": {subset: head_qa() for subset in (None, "en", "gl", "it", "ru")},
        "psynit": {
            None: sentences_of_documents([
                "TRATTAMENTO_FARMACOLOGICO", "TEST", "DIAGNOSI_E_COMORBIDITÀ", "SINTOMI_COGNITIVI", "SINTOMI_NEUROPSICHIATRICI"]),
        },
        "medqait": {None: questions_of_four()},
        "medmcqait": {None: questions_of_four()},
        "grascco": {
            None: sentences_of_documents([
                "AGE", "CONTACT_EMAIL", "CONTACT_FAX", "CONTACT_PHONE", "DATE", "ID", "LOCATION_CITY", "LOCATION_COUNTRY", "LOCATION_HOSPITAL",
                "LOCATION_ORGANIZATION", "LOCATION_STREET", "LOCATION_ZIP", "NAME_DOCTOR", "NAME_EXT", "NAME_PATIENT", "NAME_RELATIVE", "NAME_TITLE",
                "NAME_USERNAME", "PROFESSION"]),
        },
        "gptnermed": {None: token_classification(["O", "B-Medikation", "I-Medikation", "B-Dosis", "I-Dosis", "B-Diagnose", "I-Diagnose"])},
        "clefehealth2019": {None: summaries_of_experiments()},
        "medqadutch": {None: questions([[0], [1], [2], [3], [4]])},
    }


@functools.lru_cache(maxsize=None)
def dataset_of(recipe, subset):
    """The dataset that a recipe reads for a subset: `None`, also as a text, for a dataset that has a single configuration."""
    return build_all()[recipe][None if subset in (None, "None") else subset]


def corpus_dir(root, recipe, subset):
    """Where the corpus of a recipe is saved for a subset, in the directory of corpora `root`: `<root>/<recipe>/<subset>/`."""
    from drbenchmark.corpus import store

    return Path(store.directory(recipe, None if subset in (None, "None") else subset, str(root)))


def save(dataset, root, recipe, subset=None):
    """Save a dataset as the corpus of a recipe, in the format that the runs read: with its manifest."""
    from drbenchmark.corpus import store

    path = corpus_dir(root, recipe, subset)
    store.save(dataset, str(path), recipe, subset, {"type": "synthetic"})
    return path


def save_all(root):
    """Save every dataset as a corpus in `root`, where the recipes read them with `--data_dir <root>`."""
    for recipe, subsets in build_all().items():
        for subset, dataset in subsets.items():
            save(dataset, root, recipe, subset)


def test_set(root, recipe, subset):
    """The test set of the corpus of a recipe that is saved in `root`."""
    from datasets import load_from_disk

    return load_from_disk(str(corpus_dir(root, recipe, subset) / "dataset"))["test"]
