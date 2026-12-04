"""Tests of the converters of the corpora that are in other languages than French.

The files are small ones, written as the ones of each corpus are: nothing is downloaded.
"""

import collections
import csv
import json
import os
import shutil

import pyarrow
import pytest

import synthetic
from distributed import classes, document, json_lines, mention, parquet, sentences, table, tags_of, write

from drbenchmark.corpus import registry, splits

SPLITS = ("train", "validation", "test")


def convert(corpus, directory, subset=None):
    """What a corpus of the catalogue makes of the files of a directory: its splits."""
    return registry.CORPORA[corpus].convert(str(directory), subset)


def assert_same_columns(dataset, recipe, subset=None):
    """The synthetic corpus that the tests train on has the columns of the corpus that the converter gives, in each split that it gives."""
    expected = synthetic.dataset_of(recipe, subset)["train"].features
    for split in dataset:
        assert dataset[split].features == expected, split


def refused(error, *arguments):
    """The message of what a converter raises for what it is given."""
    with pytest.raises(error) as raised:
        convert(*arguments)
    return str(raised.value)


# ---------------------------------------------------------------------------------------------
# The corpora whose documents are in a directory for each split
# ---------------------------------------------------------------------------------------------

MEDDOCAN = ["CALLE", "CENTRO_SALUD", "CORREO_ELECTRONICO", "EDAD_SUJETO_ASISTENCIA", "FAMILIARES_SUJETO_ASISTENCIA", "FECHAS", "HOSPITAL", "ID_ASEGURAMIENTO", "ID_CONTACTO_ASISTENCIAL",
            "ID_EMPLEO_PERSONAL_SANITARIO", "ID_SUJETO_ASISTENCIA", "ID_TITULACION_PERSONAL_SANITARIO", "INSTITUCION", "NOMBRE_PERSONAL_SANITARIO", "NOMBRE_SUJETO_ASISTENCIA", "NUMERO_FAX",
            "NUMERO_TELEFONO", "OTROS_SUJETO_ASISTENCIA", "PAIS", "PROFESION", "SEXO_SUJETO_ASISTENCIA", "TERRITORIO"]
MEDPROCNER, MEDDOPLACE, SYMPTEMIST = "medprocner_gs_train+test+gazz+multilingual+crossmap_230808", "meddoplace_train+test+gazz+crossmap+multilingual", "symptemist-complete_240208"
# (corpus, its name in what it says, its archive, the directory of the documents of each split, its entities in the order of the classes)
IN_DIRECTORIES = [
    ("medprocner", "MedProcNER", MEDPROCNER + ".zip", {"train": f"{MEDPROCNER}/medprocner_train/brat/medprocner_brat_train_subtask1", "test": f"{MEDPROCNER}/medprocner_test/brat"}, ["PROCEDIMIENTO"]),
    ("meddocan", "MEDDOCAN", "meddocan.zip", {"train": "meddocan/train/brat", "validation": "meddocan/dev/brat", "test": "meddocan/test/brat"}, MEDDOCAN),
    ("meddoplace", "MEDDOPLACE", MEDDOPLACE + "_231003.zip", {"train": f"{MEDDOPLACE}/meddoplace_train/brat/meddoplace_brat_train", "test": f"{MEDDOPLACE}/meddoplace_test/brat/meddoplace_brat_test"},
     ["GPE_NOM", "GPE_GEN", "GEO_NOM", "GEO_GEN", "FAC_NOM", "FAC_GEN", "DEPARTAMENTO", "TRANSPORTE", "COMUNIDAD", "IDIOMA"]),
    ("symptemist", "SympTEMIST", SYMPTEMIST + ".zip", {"train": f"{SYMPTEMIST}/symptemist_train/subtask1-ner/brat", "test": f"{SYMPTEMIST}/symptemist_test/subtask1-ner/brat"}, ["SINTOMA"]),
]


@pytest.mark.parametrize("corpus, name, archive, places, labels", IN_DIRECTORIES, ids=[corpus for corpus, *_ in IN_DIRECTORIES])
def test_corpus_whose_splits_are_directories_of_documents(tmp_path, corpus, name, archive, places, labels):
    """The documents of a split are the ones of its directory in the archive, and the classes of the words are the entities of the corpus, in their order."""
    first, last = labels[0], labels[-1]
    for rank, place in enumerate(places.values()):
        document(tmp_path / place, f"caso-{rank}", "Se realiza una prueba.\nNada más.\n", [(first, "una prueba"), (last, "Nada"), ("OTRA", "más")], other=["#1\tAnnotatorNotes T1\t71388002"])
    dataset = convert(corpus, tmp_path)
    assert list(dataset) == list(places) and classes(dataset) == tags_of(labels)
    # A corpus that has no validation set gives none; a label that is not one of its entities is not read
    assert sentences(dataset) == {split: [(str(2 * rank), f"caso-{rank}", "Se realiza una prueba .", f"O O B-{first} I-{first} O"), (str(2 * rank + 1), f"caso-{rank}", "Nada más .", f"B-{last} O O")]
                                  for rank, split in enumerate(places)}
    assert_same_columns(dataset, corpus)
    # A directory that has no document, and one that is not there: the corpus, the split and the archive are said
    there = f"the directory of {name} has the documents of its test set there, as its archive {archive} unpacks"
    (tmp_path / places["test"] / f"caso-{len(places) - 1}.ann").unlink()
    assert refused(FileNotFoundError, corpus, tmp_path) == f"{tmp_path}/{places['test']} has no document: {there}"
    shutil.rmtree(tmp_path / places["test"])
    assert refused(FileNotFoundError, corpus, tmp_path) == f"{tmp_path}/{places['test']} does not exist: {there}"


def test_pharmaconer_reads_the_entities_that_its_track_evaluated(tmp_path):
    """Three of the four labels of its files, in the directory of the first subtask of each split: an entity that is in another one is left out."""
    root = tmp_path / "pharmaconer"
    document(root / "train-set_1.1" / "train" / "subtrack1", "S0004-1", "Tratamiento con paracetamol y heparina de bajo peso molecular.\nGlucosa normal.\n",
             [("NORMALIZABLES", "paracetamol"), ("NO_NORMALIZABLES", "heparina de bajo peso molecular"), ("NORMALIZABLES", "heparina"), ("UNCLEAR", "Glucosa")], other=["#1\tAnnotatorNotes T1\t387517004"])
    document(root / "dev-set_1.1" / "dev" / "subtrack1", "S0004-2", "Hemoglobina de 8 g/dl.\n", [("PROTEINAS", "Hemoglobina")])
    document(root / "test-set_1.1" / "test" / "subtrack1", "S0004-3", "Sin tratamiento.\n")
    # The codes of the second subtask are not read
    write(root / "train-set_1.1" / "train" / "subtrack2" / "S0004-1.tsv", "S0004-1\t387517004\n")
    dataset = convert("pharmaconer", tmp_path)
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == ["O", "B-NORMALIZABLES", "I-NORMALIZABLES", "B-NO_NORMALIZABLES", "I-NO_NORMALIZABLES", "B-PROTEINAS", "I-PROTEINAS"]
    assert sentences(dataset) == {
        "train": [("0", "S0004-1", "Tratamiento con paracetamol y heparina de bajo peso molecular .",
                   "O O B-NORMALIZABLES O B-NO_NORMALIZABLES I-NO_NORMALIZABLES I-NO_NORMALIZABLES I-NO_NORMALIZABLES I-NO_NORMALIZABLES O"), ("1", "S0004-1", "Glucosa normal .", "O O O")],
        "validation": [("2", "S0004-2", "Hemoglobina de 8 g / dl .", "B-PROTEINAS O O O O O O")],
        "test": [("3", "S0004-3", "Sin tratamiento .", "O O O")]}
    assert_same_columns(dataset, "pharmaconer")
    shutil.rmtree(root / "dev-set_1.1")
    assert refused(FileNotFoundError, "pharmaconer", tmp_path) == (
        f"{root}/dev-set_1.1/dev/subtrack1 does not exist: the directory of PharmaCoNER has the documents of its validation set there, as its archive pharmaconer.zip unpacks")


def test_cantemist_has_two_development_sets_as_its_validation_set(tmp_path):
    """The documents of the first development set, then the ones of the second: the archive has no directory above the ones of its splits."""
    for directory, name, text, entities in (("train-set", "cc_onco1", "Carcinoma ductal infiltrante de mama.\n", ["Carcinoma ductal infiltrante"]), ("dev-set1", "cc_onco3", "Metástasis hepáticas.\n", ["Metástasis"]),
                                            ("dev-set2", "cc_onco2", "Sin adenopatías.\n", []), ("test-set", "cc_onco4", "Adenocarcinoma.\n", ["Adenocarcinoma"])):
        document(tmp_path / directory / "cantemist-ner", name, text, [("MORFOLOGIA_NEOPLASIA", words) for words in entities])
        # The directory of another subtask, whose documents are not read
        document(tmp_path / directory / "cantemist-norm", name + "-norm", text)
    dataset = convert("cantemist", tmp_path)
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == ["O", "B-MORFOLOGIA_NEOPLASIA", "I-MORFOLOGIA_NEOPLASIA"]
    assert sentences(dataset) == {
        "train": [("0", "cc_onco1", "Carcinoma ductal infiltrante de mama .", "B-MORFOLOGIA_NEOPLASIA I-MORFOLOGIA_NEOPLASIA I-MORFOLOGIA_NEOPLASIA O O O")],
        "validation": [("1", "cc_onco3", "Metástasis hepáticas .", "B-MORFOLOGIA_NEOPLASIA O O"), ("2", "cc_onco2", "Sin adenopatías .", "O O O")],
        "test": [("3", "cc_onco4", "Adenocarcinoma .", "B-MORFOLOGIA_NEOPLASIA O")]}
    assert_same_columns(dataset, "cantemist")
    shutil.rmtree(tmp_path / "dev-set2")
    assert refused(FileNotFoundError, "cantemist", tmp_path) == (
        f"{tmp_path}/dev-set2/cantemist-ner does not exist: the directory of CANTEMIST has the documents of its validation set there, as its archive cantemist.zip unpacks")


def test_distemist_has_a_table_for_its_training_set_and_no_validation_set(tmp_path):
    """The entities of the training set are the lines of a table, next to the text files, and the test set has annotation files."""
    root = tmp_path / "distemist_zenodo"
    texts = {"es-S0210-1": "Paciente con diabetes mellitus tipo 2.\n", "es-S0210-2": "Sin antecedentes.\n"}
    for name, text in texts.items():
        write(root / "training" / "text_files" / f"{name}.txt", text)
    mentions = table(root / "training" / "subtrack1_entities" / "distemist_subtrack1_training_mentions.tsv", ("filename", "mark", "label", "off0", "off1", "span"),
                     [mention("es-S0210-1", texts["es-S0210-1"], "ENFERMEDAD", words) for words in ("diabetes mellitus tipo 2", "diabetes")])
    document(root / "test_annotated" / "brat", "es-S0210-3", "Insuficiencia renal.\n", [("ENFERMEDAD", "Insuficiencia renal")], other=["#1\tAnnotatorNotes T1\t42399005"])
    dataset = convert("distemist", tmp_path)
    # A text that the table gives no entity to is a document, and an entity that is in another one is left out
    assert list(dataset) == ["train", "test"] and classes(dataset) == ["O", "B-ENFERMEDAD", "I-ENFERMEDAD"]
    assert sentences(dataset) == {
        "train": [("0", "es-S0210-1", "Paciente con diabetes mellitus tipo 2 .", "O O B-ENFERMEDAD I-ENFERMEDAD I-ENFERMEDAD I-ENFERMEDAD O"), ("1", "es-S0210-2", "Sin antecedentes .", "O O O")],
        "test": [("2", "es-S0210-3", "Insuficiencia renal .", "B-ENFERMEDAD I-ENFERMEDAD O")]}
    assert_same_columns(dataset, "distemist")
    mentions.unlink()
    assert refused(FileNotFoundError, "distemist", tmp_path) == f"{mentions} does not exist: the directory of DisTEMIST has the documents of its train set there, as its archive distemist_zenodo.zip unpacks"


def test_meddoprof_reads_the_documents_of_its_two_lists(tmp_path):
    """Its two subsets have the same mentions with other labels, in two directories: a split is a list of documents, and a document of neither list is not read."""
    root = tmp_path / "MEDDOPROF_GS"
    cases = (("caso1", "La paciente es enfermera.\n", "enfermera", "PROFESION", "PACIENTE"), ("caso2", "Su padre está jubilado.\n", "jubilado", "SITUACION_LABORAL", "FAMILIAR"),
             ("caso3", "Un médico de otro centro.\n", "médico", "PROFESION", "SANITARIO"))
    for name, text, words, what, whose in cases:
        document(root / "meddoprof-ner", name, text, [(what, words)])
        document(root / "meddoprof-class", name, text, [(whose, words)])
    write(root / "meddoprof_train_filenames.txt", "caso1\n")
    write(root / "meddoprof_test_filenames.txt", "caso2\n")
    expected = {"ner": ("B-PROFESION", "B-SITUACION_LABORAL", ["PROFESION", "SITUACION_LABORAL", "ACTIVIDAD"]), "class": ("B-PACIENTE", "B-FAMILIAR", ["PACIENTE", "FAMILIAR", "SANITARIO", "OTROS"])}
    for subset, (first, second, labels) in expected.items():
        dataset = convert("meddoprof", tmp_path, subset)
        assert list(dataset) == ["train", "test"] and classes(dataset) == tags_of(labels)
        assert sentences(dataset) == {"train": [("0", "caso1", "La paciente es enfermera .", f"O O O {first} O")], "test": [("1", "caso2", "Su padre está jubilado .", f"O O O {second} O")]}
        assert_same_columns(dataset, "meddoprof", subset)
    assert refused(ValueError, "meddoprof", tmp_path, "norm") == "MEDDOPROF has no subset norm: its subsets are ner, class"
    # A document of a list that the directory does not have, and a list that is not there
    there = "the directory of MEDDOPROF has the documents of its {} set there, as its archive MEDDOPROF_GS.zip unpacks"
    write(root / "meddoprof_test_filenames.txt", "caso2\ncaso9\n")
    assert refused(FileNotFoundError, "meddoprof", tmp_path, "class") == f"{root}/meddoprof-class does not have the text file and the annotation file of caso9: " + there.format("test")
    (root / "meddoprof_train_filenames.txt").unlink()
    assert refused(FileNotFoundError, "meddoprof", tmp_path, "ner") == f"{root}/meddoprof_train_filenames.txt does not exist: " + there.format("train")


def test_ctebmsp_reads_two_groups_of_its_entities(tmp_path):
    """Each subset has the entities of a group of the annotation scheme, in the same documents: the ones of the other groups are not read, and an entity in another one is left out."""
    document(tmp_path / "brat" / "train", "2015-000001-10", "No se administró insulina en el cáncer de pulmón.\n",
             [("Neg_cue", "No"), ("CHEM", "insulina"), ("DISO", "cáncer de pulmón"), ("ANAT", "pulmón"), ("Observation", "administró")], other=["R1\tNegation Arg1:T1 Arg2:T2", "A1\tAssertion T2 Negated"])
    document(tmp_path / "brat" / "dev", "2016-000002-20", "Puede ser útil.\n", [("Spec_cue", "Puede")])
    document(tmp_path / "brat" / "test", "2017-000003-30", "Sin datos durante 2 semanas.\n", [("Neg_cue", "Sin"), ("Duration", "2 semanas")])
    umls, cues = convert("ctebmsp", tmp_path, "umls"), convert("ctebmsp", tmp_path, "cues")
    assert list(umls) == list(cues) == ["train", "validation", "test"]
    assert classes(umls) == tags_of(["ANAT", "CHEM", "CONC", "DEVI", "DISO", "GENE", "LIVB", "PHYS", "PROC"]) and classes(cues) == ["O", "B-Neg_cue", "I-Neg_cue", "B-Spec_cue", "I-Spec_cue"]
    words = ("No se administró insulina en el cáncer de pulmón .", "Puede ser útil .", "Sin datos durante 2 semanas .")
    assert sentences(umls) == {"train": [("0", "2015-000001-10", words[0], "O O O B-CHEM O O B-DISO I-DISO I-DISO O")], "validation": [("1", "2016-000002-20", words[1], "O O O O")],
                               "test": [("2", "2017-000003-30", words[2], "O O O O O O")]}
    assert sentences(cues) == {"train": [("0", "2015-000001-10", words[0], "B-Neg_cue O O O O O O O O O")], "validation": [("1", "2016-000002-20", words[1], "B-Spec_cue O O O")],
                               "test": [("2", "2017-000003-30", words[2], "B-Neg_cue O O O O O")]}
    assert_same_columns(umls, "ctebmsp", "umls")
    assert_same_columns(cues, "ctebmsp", "cues")
    # The corpus is read by one of its subsets: without one, the subset that it does not have is None
    for subset in ("temporal", None):
        assert refused(ValueError, "ctebmsp", tmp_path, subset) == f"CT-EBM-SP has no subset {subset}: its subsets are umls, cues"
    shutil.rmtree(tmp_path / "brat" / "dev")
    assert refused(FileNotFoundError, "ctebmsp", tmp_path, "cues") == (
        f"{tmp_path}/brat/dev does not exist: the directory of CT-EBM-SP has the documents of its validation set there, as its archive CT-EBM-SP-v3.zip unpacks")


def test_livingner_has_a_table_for_each_split(tmp_path):
    """The entities of a split are the lines of its table, next to its text files: the tables are named after the splits, and not as their directories."""
    root = tmp_path / "livingner-bundle_training_valid_test_background_multilingual"
    cases = {("training", "training"): ("caso-1", "Mujer con infección por Brucella.\n", [("HUMAN", "Mujer"), ("SPECIES", "Brucella")]),
             ("valid", "validation"): ("caso-2", "El paciente tiene un perro.\n", [("HUMAN", "paciente"), ("SPECIES", "perro")]), ("test", "test"): ("caso-3", "Sin hallazgos.\n", [])}
    for (directory, named), (name, text, entities) in cases.items():
        write(root / directory / "text-files" / f"{name}.txt", text)
        table(root / directory / "subtask1-NER" / f"{named}_entities_subtask1.tsv", ("filename", "mark", "label", "off0", "off1", "span"), [mention(name, text, label, words) for label, words in entities])
    dataset = convert("livingner", tmp_path)
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == ["O", "B-SPECIES", "I-SPECIES", "B-HUMAN", "I-HUMAN"]
    assert sentences(dataset) == {"train": [("0", "caso-1", "Mujer con infección por Brucella .", "B-HUMAN O O O B-SPECIES O")], "validation": [("1", "caso-2", "El paciente tiene un perro .", "O B-HUMAN O O B-SPECIES O")],
                                  "test": [("2", "caso-3", "Sin hallazgos .", "O O O")]}
    assert_same_columns(dataset, "livingner")
    (root / "valid" / "subtask1-NER" / "validation_entities_subtask1.tsv").unlink()
    assert refused(FileNotFoundError, "livingner", tmp_path) == (
        f"{root}/valid/subtask1-NER/validation_entities_subtask1.tsv does not exist: the directory of LivingNER has the documents of its validation set there, as its archive "
        "livingner-bundle_training_valid_test_background_multilingual.zip unpacks")


def test_multicardioner_has_a_track_for_each_entity_and_three_languages_for_the_drugs(tmp_path):
    """A subset is a track, in Spanish, or the track of the drugs in another language: its training set is in the directory of another corpus than its two other sets."""
    root = tmp_path / "multicardioner_train+dev+test+bg+mappings_240528"
    texts = {
        "disease": ("ENFERMEDAD", ["track1"], ("distemist_train", "Paciente con hipertensión.\n", "hipertensión"), ("cardioccc_dev", "Infarto de miocardio.\n", "Infarto de miocardio"), ("cardioccc_test", "Sin cardiopatía.\n", "cardiopatía")),
        "drug": ("FARMACO", ["track2", "es"], ("drugtemist_train", "Se pauta aspirina.\n", "aspirina"), ("cardioccc_dev", "Toma bisoprolol.\n", "bisoprolol"), ("cardioccc_test", "Sin fármacos.\n", None)),
        "drug_en": ("FARMACO", ["track2", "en"], ("drugtemist_train", "Aspirin was started.\n", "Aspirin"), ("cardioccc_dev", "He takes bisoprolol.\n", "bisoprolol"), ("cardioccc_test", "No drugs.\n", None)),
        "drug_it": ("FARMACO", ["track2", "it"], ("drugtemist_train", "Si inizia aspirina.\n", "aspirina"), ("cardioccc_dev", "Assume bisoprololo.\n", "bisoprololo"), ("cardioccc_test", "Nessun farmaco.\n", None)),
    }
    for subset, (label, (track, *language), *places) in texts.items():
        for directory, text, words in places:
            document(root.joinpath(track, directory, *language, "brat"), f"caso-{directory}", text, [(label, words)] if words else [])
    expected = {
        "disease": [("Paciente con hipertensión .", "O O B-ENFERMEDAD O"), ("Infarto de miocardio .", "B-ENFERMEDAD I-ENFERMEDAD I-ENFERMEDAD O"), ("Sin cardiopatía .", "O B-ENFERMEDAD O")],
        "drug": [("Se pauta aspirina .", "O O B-FARMACO O"), ("Toma bisoprolol .", "O B-FARMACO O"), ("Sin fármacos .", "O O O")],
        "drug_en": [("Aspirin was started .", "B-FARMACO O O O"), ("He takes bisoprolol .", "O O B-FARMACO O"), ("No drugs .", "O O O")],
        "drug_it": [("Si inizia aspirina .", "O O B-FARMACO O"), ("Assume bisoprololo .", "O B-FARMACO O"), ("Nessun farmaco .", "O O O")],
    }
    for subset, of_the_splits in expected.items():
        dataset = convert("multicardioner", tmp_path, subset)
        assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == tags_of([texts[subset][0]])
        assert sentences(dataset) == {split: [(str(rank), f"caso-{texts[subset][2 + rank][0]}", words, tags)] for rank, (split, (words, tags)) in enumerate(zip(SPLITS, of_the_splits))}
        assert_same_columns(dataset, "multicardioner", subset)
    assert refused(ValueError, "multicardioner", tmp_path, "drug_fr") == "MultiCardioNER has no subset drug_fr: its subsets are disease, drug, drug_en, drug_it"
    shutil.rmtree(root / "track2" / "cardioccc_test" / "it")
    assert refused(FileNotFoundError, "multicardioner", tmp_path, "drug_it") == (
        f"{root}/track2/cardioccc_test/it/brat does not exist: the directory of MultiCardioNER has the documents of its test set there, as its archive "
        "multicardioner_train+dev+test+bg+mappings_240528.zip unpacks")


def test_multiclinai_splits_the_cases_of_its_training_set(tmp_path):
    """A subset is the cases with the mentions of an entity in a language, in the training set of the task: a case is in the same split for every entity and in every language."""
    numbers = [f"{number:04d}" for number in range(1, 11)]
    where = splits.split(numbers)
    assert collections.Counter(where.values()) == {"train": 7, "validation": 1, "test": 2}
    # (the code of the language in the archive, the entity): the text of each case, the mention of the entity, and the words of the case with their labels
    cases = {("es", "disease"): ("Paciente con diabetes y dolor.\n", "diabetes", "Paciente con diabetes y dolor .", "O O B-DISEASE O O O"), ("es", "symptom"): ("Refiere dolor.\n", "dolor", "Refiere dolor .", "O B-SYMPTOM O"),
             ("cz", "procedure"): ("Provedena biopsie.\n", "biopsie", "Provedena biopsie .", "O B-PROCEDURE O"), ("it", "symptom"): ("Riferisce dolore.\n", "dolore", "Riferisce dolore .", "O B-SYMPTOM O")}
    places = {}
    for (code, entity), (case, words, _, _) in cases.items():
        name = f"MultiClinNER-{code}-train-{entity}"
        places[code, entity] = tmp_path / "MultiClinAI-training+NER_test_bg+CORPUS_test_bg_v1.3_260330" / "MultiClinNER" / f"MultiClinNER-{code}" / f"MultiClinNER-{code}-train" / name
        for number in numbers:
            write(places[code, entity] / "txt" / f"{name}-{number}.txt", case)
        # A mention for each case: one of the Italian ones has the Spanish word for a symptom as its label, as in the files of the corpus
        rows = [(f"{name}-{number}", "SINTOMA" if (code, number) == ("it", "0003") else entity.upper(), case.index(words), case.index(words) + len(words), words) for number in numbers]
        # The mention of another entity, and a symptom among the diseases, are not read
        rows += [(f"{name}-0001", "OTHER", 0, 4, case[:4])] + ([(f"{name}-0002", "SINTOMA", case.index("dolor"), case.index("dolor") + 5, "dolor")] if entity == "disease" else [])
        table(places[code, entity] / "tsv" / f"{name}.tsv", ("filename", "label", "start_span", "end_span", "text"), rows)
    for subset, (code, entity) in (("disease", ("es", "disease")), ("symptom", ("es", "symptom")), ("procedure_cs", ("cz", "procedure")), ("symptom_it", ("it", "symptom"))):
        dataset = convert("multiclinai", tmp_path, subset)
        _, _, read, tags = cases[code, entity]
        assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == tags_of([entity.upper()])
        # The cases of a split are in the order of their names, and the sentences are numbered from one split to the next
        found = sentences(dataset)
        assert {split: [(document, words, labels) for _, document, words, labels in found[split]] for split in found} == {
            split: [(f"MultiClinNER-{code}-train-{entity}-{number}", read, tags) for number in numbers if where[number] == split] for split in SPLITS}
        assert [number for split in SPLITS for number, _, _, _ in found[split]] == [str(number) for number in range(10)]
        assert_same_columns(dataset, "multiclinai", subset)
    # What is unpacked of its archive, which has much more: the annotated training sets of the recognition subtask, in every language
    unpacked = registry.CORPORA["multiclinai"].source.unpacked
    assert [unpacked(name) for name in ("R/MultiClinNER/MultiClinNER-it/MultiClinNER-it-train/MultiClinNER-it-train-disease/txt/a.txt", "R/MultiClinNER/MultiClinNER-cz/MultiClinNER-cz-train/MultiClinNER-cz-train-symptom/tsv/a.tsv",
                                        "R/MultiClinNER/MultiClinNER-it/MultiClinNER-it-test_batch1/a.txt", "R/MultiClinCorpus/MultiClinCorpus-it/MultiClinCorpus-it-train/a.ann", "R/README.md")] == [True, True, False, False, False]
    # A subset is an entity, alone in Spanish and with the code of another language: the Spanish ones do not have theirs
    for subset in (None, "disease_es", "drug", "disease_fr", "it"):
        assert refused(ValueError, "multiclinai", tmp_path, subset) == (
            f"MultiClinAI has no subset {subset}: its subsets are disease, symptom, procedure in Spanish, and the same ones followed by the code of another of its languages, as disease_it: cs, en, it, nl, ro, sv")
    there = "the directory of MultiClinAI has the cases of this subset and the table of their entities there, as its archive MultiClinAI-training+NER_test_bg+CORPUS_test_bg_v1.3_260330.zip unpacks"
    # The cases of an entity in a language that the directory does not have, and a table that is not there
    assert refused(FileNotFoundError, "multiclinai", tmp_path, "disease_nl") == f"{str(places['es', 'disease']).replace('-es', '-nl')}/txt does not exist: {there}"
    (places["it", "symptom"] / "tsv" / "MultiClinNER-it-train-symptom.tsv").unlink()
    assert refused(FileNotFoundError, "multiclinai", tmp_path, "symptom_it") == f"{places['it', 'symptom']}/tsv/MultiClinNER-it-train-symptom.tsv does not exist: {there}"


def test_wl_is_read_from_its_conll_files(tmp_path):
    """A referral is an example, with the words and the labels of its file: the classes are in the order of the loading script of its repository."""
    write(tmp_path / "train.conll", "PERDIDA B-Disease\nDE I-Disease\nDIENTES I-Disease\n\nSe O\nsolicita O\nProtesis B-Therapeutic_Procedure\n")
    write(tmp_path / "dev.conll", "HTA\tB-Abbreviation\n")
    write(tmp_path / "test.conll", "Dolor B-Sign_or_Symptom\nlumbar I-Sign_or_Symptom\n")
    dataset = convert("wl", tmp_path)
    labels = ["Disease", "Medication", "Abbreviation", "Body_Part", "Family_Member", "Sign_or_Symptom", "Laboratory_or_Test_Result", "Clinical_Finding", "Diagnostic_Procedure", "Laboratory_Procedure",
              "Therapeutic_Procedure"]
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == tags_of(labels)
    assert sentences(dataset) == {"train": [("0", None, "PERDIDA DE DIENTES", "B-Disease I-Disease I-Disease"), ("1", None, "Se solicita Protesis", "O O B-Therapeutic_Procedure")],
                                  "validation": [("2", None, "HTA", "B-Abbreviation")], "test": [("3", None, "Dolor lumbar", "B-Sign_or_Symptom I-Sign_or_Symptom")]}
    assert_same_columns(dataset, "wl")
    write(tmp_path / "test.conll", "Dolor B-Symptom\n")
    assert refused(ValueError, "wl", tmp_path) == f"{tmp_path}/test.conll: B-Symptom is not among the labels of WL, which are {', '.join(tags_of(labels))}"
    (tmp_path / "dev.conll").unlink()
    assert refused(FileNotFoundError, "wl", tmp_path) == f"{tmp_path}/dev.conll does not exist: the directory of WL has the file of its validation set there"


# ---------------------------------------------------------------------------------------------
# The questions: HEAD-QA and its second version, MedExpQA in its other languages, MedQA and MedMCQA in Italian, MedQA in Dutch
# ---------------------------------------------------------------------------------------------

def head_question(number, right, words, answers=4, image=""):
    return {"qid": str(number), "qtext": f"{words[0]} {number}:", "ra": str(right), "answers": [{"aid": rank, "atext": f"{words[1]} {number}.{rank}"} for rank in range(1, answers + 1)], "image": image}


def head_files(directory, name, words):
    """The files of HEAD-QA for a language, as its archive unpacks them: the examinations of each split, each with its field, its year and its questions."""
    exams = {
        "train": [("Cuaderno_2013_1_B", "biology", "2013", [head_question(1, 3, words, answers=5), head_question(2, 5, words, answers=5, image="./data/BIR/Cuaderno_2013_1_B.images/BIR-2013-img1.png")]),
                  ("Cuaderno_2014_1_M", " medicine ", "2014", [head_question(1, 1, words, answers=5, image=" ")])],
        "dev": [("Cuaderno_2015_1_E", "nursery", "2015", [head_question(1, 4, words)])],
        "test": [("Cuaderno_2016_1_Q", "chemistry", "2016", [head_question(7, 2, words)])],
    }
    for split, of_the_split in exams.items():
        content = {"version": "1.0", "exams": {exam: {"name": exam, "category": category, "year": year, "data": questions} for exam, category, year, questions in of_the_split}}
        write(directory / name / f"{split}_{name}.json", json.dumps(content, ensure_ascii=False))
    return directory


def test_headqa_is_read_from_the_examinations_of_its_archive(tmp_path):
    """The Spanish questions without a subset, and the English ones for `en`: the answers 1 to 5 are the answers a to e, and a question has its examination, its field and its year."""
    head_files(head_files(tmp_path, "HEAD", ("Pregunta", "Respuesta")), "HEAD_EN", ("Question", "Answer"))
    for subset, (asked, answered) in ((None, ("Pregunta", "Respuesta")), ("en", ("Question", "Answer"))):
        dataset = convert("headqa", tmp_path, subset)
        assert list(dataset) == ["train", "validation", "test"] and classes(dataset, "correct_answers") == ["a", "b", "c", "d", "e"]
        assert {split: [(row["id"], row["correct_answers"], row["year"], row["category"], row["image"]) for row in dataset[split]] for split in dataset} == {
            "train": [("Cuaderno_2013_1_B-1", [2], 2013, "biology", False), ("Cuaderno_2013_1_B-2", [4], 2013, "biology", True), ("Cuaderno_2014_1_M-1", [0], 2014, "medicine", False)],
            "validation": [("Cuaderno_2015_1_E-1", [3], 2015, "nursery", False)], "test": [("Cuaderno_2016_1_Q-7", [1], 2016, "chemistry", False)]}
        assert dataset["train"][0] == {"id": "Cuaderno_2013_1_B-1", "question": f"{asked} 1:", **{f"answer_{letter}": f"{answered} 1.{rank}" for rank, letter in enumerate("abcde", start=1)},
                                       "correct_answers": [2], "exam": "Cuaderno_2013_1_B", "category": "biology", "year": 2013, "image": False}
        # A question that has four answers has an empty fifth one
        assert [dataset["test"][0][f"answer_{letter}"] for letter in "abcde"] == [f"{answered} 7.1", f"{answered} 7.2", f"{answered} 7.3", f"{answered} 7.4", ""]
        assert_same_columns(dataset, "headqa", subset)
    assert refused(ValueError, "headqa", tmp_path, "it") == "HEAD-QA has no subset it: its Spanish questions have none, and its English ones are `en`"
    (tmp_path / "HEAD_EN" / "dev_HEAD_EN.json").unlink()
    assert refused(FileNotFoundError, "headqa", tmp_path, "en") == f"{tmp_path}/HEAD_EN/dev_HEAD_EN.json does not exist: the directory of HEAD-QA has HEAD_EN/, as its archive head-qa-es-en-pdfs.zip unpacks"


def head_v2_file(directory, language, word, images="path"):
    """The file of HEAD-QA v2 for a language: a question for each of the ten examinations of two fields, then three questions of the first examination."""
    answer = pyarrow.struct([("aid", pyarrow.int32()), ("atext", pyarrow.string())])
    schema = pyarrow.schema([("qid", pyarrow.int32()), ("qtext", pyarrow.string()), ("ra", pyarrow.int32()), ("answers", pyarrow.list_(answer)), ("year", pyarrow.int32()), ("category", pyarrow.string()),
                             ("name", pyarrow.string())] + ([("image", pyarrow.struct([("bytes", pyarrow.binary()), ("path", pyarrow.string())]))] if images else []))

    def question(number, right, name, field, year, answers=4, image=None):
        asked = {"qid": number, "qtext": f"{word} {name} {number}:", "ra": right, "answers": [{"aid": rank, "atext": f"{word} {rank}"} for rank in range(1, answers + 1)], "year": year, "category": field, "name": name}
        return {**asked, "image": image} if images else asked

    # The questions of 2013 are asked about an image: the file has the name of its file, with its bytes for one of the two, or its bytes alone
    image = {letter: {"bytes": b"\x89PNG" if images == "bytes" or letter == "M" else None, "path": None if images == "bytes" else f"{letter}-2013-img1.png"} for letter in "ME"}
    rows = [question(1, 1 + year % 4, f"Cuaderno_{year}_1_{letter}", field, year, image=image[letter] if year == 2013 else None)
            for letter, field in (("M", "medicine"), ("E", "nursing")) for year in range(2013, 2023)]
    # A question that has five answers, one whose right answer the file does not give, and one whose right answer is none of its answers
    rows += [question(2, 5, "Cuaderno_2013_1_M", "medicine", 2013, answers=5), question(3, 0, "Cuaderno_2013_1_M", "medicine", 2013), question(4, 5, "Cuaderno_2013_1_M", "medicine", 2013)]
    parquet(directory / language / "train-00000-of-00001.parquet", rows, schema)
    return [(row["name"], row["qid"]) for row in rows if row["qid"] in (1, 2)]


def test_headqav2_is_split_by_examination_in_each_field(tmp_path):
    """The file has no splits: seven examinations out of ten of each field are the training set, one the validation set and two the test set, the same ones in every language."""
    for language, word in (("es", "Pregunta"), ("en", "Question"), ("gl", "Cuestión"), ("it", "Domanda"), ("ru", "Вопрос")):
        read = head_v2_file(tmp_path, language, word)
    converted = {subset: convert("headqav2", tmp_path, subset) for subset in (None, "en", "gl", "it", "ru")}
    spanish, italian = converted[None], converted["it"]
    where = splits.stratified({field: [f"Cuaderno_{year}_1_{letter}" for year in range(2013, 2023)] for letter, field in (("M", "medicine"), ("E", "nursing"))})
    assert collections.Counter(where.values()) == {"train": 14, "validation": 2, "test": 4}
    for subset, dataset in converted.items():
        assert list(dataset) == ["train", "validation", "test"] and classes(dataset, "correct_answers") == ["a", "b", "c", "d", "e"]
        # The questions of a split are in the order of the file: the ones whose right answer is not known are not read
        assert {split: dataset[split]["id"] for split in dataset} == {split: [f"{name}-{number}" for name, number in read if where[name] == split] for split in SPLITS}
        assert sum(len(dataset[split]) for split in dataset) == 21
        for split, exams in (("train", 7), ("validation", 1), ("test", 2)):
            assert collections.Counter(field for _, field in {(row["exam"], row["category"]) for row in dataset[split]}) == {"medicine": exams, "nursing": exams}
        assert_same_columns(dataset, "headqav2", subset)
    # A question has its examination, its field and its year; whether it is asked about an image is kept, and the image is not read
    first = next(row for split in SPLITS for row in italian[split] if row["id"] == "Cuaderno_2013_1_M-1")
    assert first == {"id": "Cuaderno_2013_1_M-1", "question": "Domanda Cuaderno_2013_1_M 1:", "answer_a": "Domanda 1", "answer_b": "Domanda 2", "answer_c": "Domanda 3", "answer_d": "Domanda 4", "answer_e": "",
                     "correct_answers": [1], "exam": "Cuaderno_2013_1_M", "category": "medicine", "year": 2013, "image": True}
    assert sorted(row["id"] for split in SPLITS for row in spanish[split] if row["image"]) == ["Cuaderno_2013_1_E-1", "Cuaderno_2013_1_M-1"]
    five = next(row for split in SPLITS for row in spanish[split] if row["id"] == "Cuaderno_2013_1_M-2")
    assert (five["answer_e"], five["correct_answers"], five["image"]) == ("Pregunta 5", [4], False)
    # A file that has no column of images: no question is asked about one
    head_v2_file(tmp_path / "without", "es", "Pregunta", images=None)
    assert [sum(split["image"]) for split in convert("headqav2", tmp_path / "without").values()] == [0, 0, 0]
    for subset in ("es", "de"):
        assert refused(ValueError, "headqav2", tmp_path, subset) == f"HEAD-QA v2 has no subset {subset}: its Spanish questions have none, and its other languages are en, gl, it, ru"
    (tmp_path / "gl" / "train-00000-of-00001.parquet").unlink()
    assert refused(FileNotFoundError, "headqav2", tmp_path, "gl") == f"{tmp_path}/gl/train-00000-of-00001.parquet does not exist: the directory of HEAD-QA v2 has gl/train-00000-of-00001.parquet"


def test_headqav2_sees_an_image_that_has_no_file_name(tmp_path):
    """A question is asked about an image when the file has the bytes of one, whether or not it has the name of its file."""
    head_v2_file(tmp_path, "es", "Pregunta", images="bytes")
    dataset = convert("headqav2", tmp_path)
    assert sorted(row["id"] for split in SPLITS for row in dataset[split] if row["image"]) == ["Cuaderno_2013_1_E-1", "Cuaderno_2013_1_M-1"]


def test_medexpqa_has_its_questions_in_three_other_languages(tmp_path):
    """Each other language is a subset that has its code, and its files have this code where the French ones have `fr`."""
    def question(number, right, language):
        return {"id": number, "correct_option": right, "full_question": f"Caso {number} ({language})?", "options": {"1": "Uno.", "2": "Dos.", "3": "Tres.", "4": "Cuatro.", "5": None}, "full_answer": f"Explicación {number}.",
                "lang": language, "type": "PEDIATRÍA", "year": 2016}

    for language in ("en", "es", "it"):
        for name, rows in (("train", [question(402, 3, language), question(7, 1, language)]), ("dev", [question(274, 4, language)]), ("test", [question(190, 2, language)])):
            json_lines(tmp_path / "data" / language / f"{name}.{language}.casimedicos.rag.jsonl", rows)
        dataset = convert("medexpqa", tmp_path, language)
        assert {split: [(row["id"], row["correct_answers"]) for row in dataset[split]] for split in dataset} == {"train": [("402", [2]), ("7", [0])], "validation": [("274", [3])], "test": [("190", [1])]}
        assert dataset["train"][0] == {"id": "402", "question": f"Caso 402 ({language})?", "answer_a": "Uno.", "answer_b": "Dos.", "answer_c": "Tres.", "answer_d": "Cuatro.", "answer_e": "", "correct_answers": [2],
                                       "explanation": "Explicación 402.", "type": "PEDIATRÍA", "year": 2016}
        assert_same_columns(dataset, "medexpqa", language)
    # French is the language of the questions that have no subset, and the files of a language are the ones that are said to be missing
    for subset in ("fr", "de"):
        assert refused(ValueError, "medexpqa", tmp_path, subset) == f"MedExpQA has no subset {subset}: its French part has none, and its other languages are en, es, it"
    (tmp_path / "data" / "it" / "dev.it.casimedicos.rag.jsonl").unlink()
    assert refused(FileNotFoundError, "medexpqa", tmp_path, "it") == (
        f"{tmp_path}/data/it/dev.it.casimedicos.rag.jsonl does not exist: the directory of MedExpQA has data/it/train.it.casimedicos.rag.jsonl, data/it/dev.it.casimedicos.rag.jsonl, "
        "data/it/test.it.casimedicos.rag.jsonl")


def fbk_file(directory, split, questions):
    """A file of a repository of FBK: the questions of a split, each with its English text, its translation, its four answers and the number of the right one."""
    schema = pyarrow.schema([("id", pyarrow.string()), ("question", pyarrow.string()), ("full_question", pyarrow.string()), ("correct_option", pyarrow.int64()), ("subject_name", pyarrow.string()),
                             ("options", pyarrow.struct([(str(rank), pyarrow.string()) for rank in range(1, 5)]))])
    rows = [{"id": name, "question": f"Question {name}?", "full_question": f"Domanda {name}?", "correct_option": right, "subject_name": subject,
             "options": {str(rank): (f"Risposta {name}.{rank}" if rank < 4 or name != "q2" else None) for rank in range(1, 5)}} for name, right, subject in questions]
    parquet(directory / split / "train-00000-of-00001.parquet", rows, schema)


def test_medqait_and_medmcqait_are_read_from_the_files_of_their_splits(tmp_path):
    """A question has its Italian text and four answers; MedMCQA-it is tested on the validation set of its files, whose test set has no answers."""
    for split, questions in (("train", [("q1", 3, "Pathology"), ("q2", 1, None), ("q3", None, "Anatomy"), ("q4", 5, "Anatomy")]), ("validation", [("q5", 4, "Anatomy")]), ("test", [("q6", 2, "")])):
        fbk_file(tmp_path / "medqa", split, questions)
        if split != "test":
            fbk_file(tmp_path / "medmcqa", split, questions)
    first = {"id": "q1", "question": "Domanda q1?", "answer_a": "Risposta q1.1", "answer_b": "Risposta q1.2", "answer_c": "Risposta q1.3", "answer_d": "Risposta q1.4", "correct_answers": [2], "subject": "Pathology"}
    # A question whose right answer the file does not give is left out; a subject and an answer that the file does not have are empty texts
    second = {"id": "q2", "question": "Domanda q2?", "answer_a": "Risposta q2.1", "answer_b": "Risposta q2.2", "answer_c": "Risposta q2.3", "answer_d": "", "correct_answers": [0], "subject": ""}
    medqa, medmcqa = convert("medqait", tmp_path / "medqa"), convert("medmcqait", tmp_path / "medmcqa")
    assert list(medqa) == ["train", "validation", "test"] and list(medmcqa) == ["train", "test"]
    assert list(medqa["train"]) == [first, second] == list(medmcqa["train"])
    assert [(row["id"], row["correct_answers"]) for row in medqa["validation"]] == [("q5", [3])] == [(row["id"], row["correct_answers"]) for row in medmcqa["test"]]
    assert [(row["id"], row["correct_answers"], row["subject"]) for row in medqa["test"]] == [("q6", [1], "")]
    for dataset, recipe in ((medqa, "medqait"), (medmcqa, "medmcqait")):
        assert classes(dataset, "correct_answers") == ["a", "b", "c", "d"]
        assert_same_columns(dataset, recipe)
    file = "train-00000-of-00001.parquet"
    (tmp_path / "medqa" / "test" / file).unlink()
    assert refused(FileNotFoundError, "medqait", tmp_path / "medqa") == f"{tmp_path}/medqa/test/{file} does not exist: the directory of MedQA-it has test/{file}"
    (tmp_path / "medmcqa" / "validation" / file).unlink()
    assert refused(FileNotFoundError, "medmcqait", tmp_path / "medmcqa") == f"{tmp_path}/medmcqa/validation/{file} does not exist: the directory of MedMCQA-it has validation/{file}"


def test_medqadutch_reads_the_questions_whose_answers_are_told_apart(tmp_path):
    """The answers of a question are listed in a sentence, in Dutch and in English: a question is read when both lists have five parts and its right answer is one of them."""
    def question(number, answers="Astma, Griep, Jicht, Reuma, Tyfus", english="Asthma,Flu,Gout,Rheumatism,Typhoid", right="Jicht"):
        return {"id": str(number), "question": f"Een patiënt heeft koorts ({number}). Wat is de diagnose?\nDe opties zijn: {answers}.", "answer": f"Het antwoord is: {right}.",
                "original_question_answer": f"A patient has a fever ({number}). What is the diagnosis?\nThe options are: {english}.\n|SPLIT|The answer is: Gout"}

    rows = [question(number, right=("Astma", "Griep", "Jicht", "Reuma", "Tyfus")[number % 5]) for number in range(10)]
    # An answer that has a comma, an English list that has another number of parts, a right answer that is not one of the parts, and a question that lists no answer
    rows += [question(10, answers="Koorts, hoest, Griep, Jicht, Reuma, Tyfus"), question(11, english="Asthma,Flu,Gout, acute,Rheumatism,Typhoid"), question(12, right="Jicht van de voet"),
             {**question(13), "question": "Wat is de diagnose?"}]
    json_lines(tmp_path / "GPT41_mini_MEDQA.jsonl", rows)
    dataset = convert("medqadutch", tmp_path)
    where = splits.split([str(number) for number in range(10)])
    assert collections.Counter(where.values()) == {"train": 7, "validation": 1, "test": 2}
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset, "correct_answers") == ["a", "b", "c", "d", "e"]
    assert {split: dataset[split]["id"] for split in dataset} == {split: [str(number) for number in range(10) if where[str(number)] == split] for split in SPLITS}
    # The question without the list of its answers, the answers without the full stop of the list, and the rank of the right one
    third = next(row for split in SPLITS for row in dataset[split] if row["id"] == "3")
    assert third == {"id": "3", "question": "Een patiënt heeft koorts (3). Wat is de diagnose?", "answer_a": "Astma", "answer_b": "Griep", "answer_c": "Jicht", "answer_d": "Reuma", "answer_e": "Tyfus", "correct_answers": [3]}
    assert sorted((row["id"], row["correct_answers"]) for split in SPLITS for row in dataset[split]) == [(str(number), [number % 5]) for number in range(10)]
    assert_same_columns(dataset, "medqadutch")
    assert refused(FileNotFoundError, "medqadutch", tmp_path / "missing") == f"{tmp_path}/missing/GPT41_mini_MEDQA.jsonl does not exist: the directory of MedQA_Dutch has GPT41_mini_MEDQA.jsonl"


# ---------------------------------------------------------------------------------------------
# The corpora that are split here: PsyNIT, GraSCCo and GPTNERMED; and the texts that have several codes: CLEF eHealth 2019, CodiEsp
# ---------------------------------------------------------------------------------------------

def test_psynit_is_split_by_report(tmp_path):
    """A report has sections, each with its text and its entities: the sections of a report are in its split, and the labels have underscores where the file has spaces."""
    sections = [["Farmaci Madopar.\n", {"entities": [[8, 15, "TRATTAMENTO FARMACOLOGICO"]]}],
                ["MMSE 20/30 con anomia.\n", {"entities": [[0, 4, "TEST"], [15, 21, "SINTOMI COGNITIVI"], [11, 14, "ALTRO"], [5, 5, "TEST"]]}]]
    labels = ["TRATTAMENTO FARMACOLOGICO", "TEST", "DIAGNOSI E COMORBIDITÀ", "SINTOMI COGNITIVI", "SINTOMI NEUROPSICHIATRICI"]
    write(tmp_path / "PsyNIT.json", json.dumps([{"classes": labels, "annotations": sections}] * 10, ensure_ascii=False))
    underscored = ["TRATTAMENTO_FARMACOLOGICO", "TEST", "DIAGNOSI_E_COMORBIDITÀ", "SINTOMI_COGNITIVI", "SINTOMI_NEUROPSICHIATRICI"]
    dataset = convert("psynit", tmp_path)
    names = [f"report-{rank:03d}" for rank in range(1, 11)]
    where = splits.split(names)
    assert collections.Counter(where.values()) == {"train": 7, "validation": 1, "test": 2}
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == tags_of(underscored)
    # Two sentences for a report, one for each of its sections: the reports are named by their ranks in the file, and are in its order in their split
    found = sentences(dataset)
    assert {split: [document for _, document, _, _ in found[split]] for split in found} == {split: [name for name in names if where[name] == split for _ in sections] for split in SPLITS}
    assert [number for split in SPLITS for number, _, _, _ in found[split]] == [str(number) for number in range(20)]
    assert {(words, tags) for split in found for _, _, words, tags in found[split]} == {
        ("Farmaci Madopar .", "O B-TRATTAMENTO_FARMACOLOGICO O"), ("MMSE 20 / 30 con anomia .", "B-TEST O O O O B-SINTOMI_COGNITIVI O")}
    assert_same_columns(dataset, "psynit")
    assert refused(FileNotFoundError, "psynit", tmp_path / "missing") == f"{tmp_path}/missing/PsyNIT.json does not exist: the directory of PsyNIT has PsyNIT.json"


def letter(directory, name, text, annotations, texts=1):
    """The file of a letter of GraSCCo, as the annotation platform exports it: what it has are structures, among which its text and its annotations, each with its positions and its kind."""
    structures = [{"%ID": rank, "%TYPE": "uima.cas.Sofa", "sofaNum": rank, "sofaID": "_InitialView", "mimeType": "text", "sofaString": text} for rank in range(1, texts + 1)]
    structures.append({"%ID": 10, "%TYPE": "de.tudarmstadt.ukp.dkpro.core.api.metadata.type.DocumentMetaData", "@sofa": 1, "begin": 0, "end": len(text), "documentTitle": f"{name}.txt"})
    for rank, (kind, words) in enumerate(annotations, start=11):
        structures.append({"%ID": rank, "%TYPE": "webanno.custom.PHI", "@sofa": 1, "begin": text.index(words), "end": text.index(words) + len(words), **({"kind": kind} if kind else {})})
    content = {"%TYPES": {}, "%FEATURE_STRUCTURES": structures, "%VIEWS": {"_InitialView": {"%SOFA": 1, "%MEMBERS": [10]}}}
    return write(directory / "grascco_phi_annotation_json" / f"{name}.txt_phi.json", json.dumps(content, ensure_ascii=False))


def test_grascco_is_split_by_letter(tmp_path):
    """A letter is a file that has its text and its annotations: an annotation is an entity of its kind, and one that has no kind, or another kind, is not read."""
    names = ["Albers", "Baastrup", "Beuerle", "Boeck", "Cajal", "Clausthal", "Dewald", "Dupuytren", "Fabry", "Fuss"]
    for name in names:
        letter(tmp_path, name, f"Herr {name} wurde am 4.4.1997 aufgenommen.\n", [("NAME_PATIENT", name), ("DATE", "4.4.1997"), (None, "Herr"), ("OTHER", "wurde")])
    # A file of the directory that is not the one of a letter
    write(tmp_path / "grascco_phi_annotation_json" / "README.txt", "GraSCCo\n")
    dataset = convert("grascco", tmp_path)
    where = splits.split(names)
    assert collections.Counter(where.values()) == {"train": 7, "validation": 1, "test": 2}
    assert list(dataset) == ["train", "validation", "test"]
    assert classes(dataset) == tags_of(["AGE", "CONTACT_EMAIL", "CONTACT_FAX", "CONTACT_PHONE", "DATE", "ID", "LOCATION_CITY", "LOCATION_COUNTRY", "LOCATION_HOSPITAL", "LOCATION_ORGANIZATION", "LOCATION_STREET",
                                        "LOCATION_ZIP", "NAME_DOCTOR", "NAME_EXT", "NAME_PATIENT", "NAME_RELATIVE", "NAME_TITLE", "NAME_USERNAME", "PROFESSION"])
    # The letters of a split are in the order of their names, and the sentences are numbered from one split to the next
    found = sentences(dataset)
    assert {split: [(document, words, tags) for _, document, words, tags in found[split]] for split in found} == {
        split: [(name, f"Herr {name} wurde am 4.4.1997 aufgenommen .", "O B-NAME_PATIENT O O B-DATE O O") for name in names if where[name] == split] for split in SPLITS}
    assert [number for split in SPLITS for number, _, _, _ in found[split]] == [str(number) for number in range(10)]
    assert_same_columns(dataset, "grascco")
    # A file that is not the one of a letter: two texts; then a directory that has no letter, and one that is not there
    twice = letter(tmp_path / "twice", "Albers", "Ein Brief.\n", [], texts=2)
    assert refused(ValueError, "grascco", tmp_path / "twice") == f"{twice} has 2 texts: the file of a letter has one"
    there = "the directory of GraSCCo has grascco_phi_annotation_json/, as its archive grascco_phi_annotation_json.zip unpacks, with a file `<letter>.txt_phi.json` for each letter"
    twice.unlink()
    assert refused(FileNotFoundError, "grascco", tmp_path / "twice") == f"{tmp_path}/twice/grascco_phi_annotation_json has no letter: {there}"
    assert refused(FileNotFoundError, "grascco", tmp_path / "missing") == f"{tmp_path}/missing/grascco_phi_annotation_json does not exist: {there}"


def test_gptnermed_is_split_by_sentence(tmp_path):
    """A line of the file is an example, which is not cut again: a sentence that the file has twice, whatever its spaces, is in one split, and a label that is not an entity of the corpus is not read."""
    def sentence(text, *entities):
        return {"text": text, "label": [[text.index(words), text.index(words) + len(words), label] for label, words in entities]}

    texts = [f"Patient {number} erhält Ibuprofen 400 mg." for number in range(9)]
    rows = [sentence(text, ("Medikation", "Ibuprofen"), ("Dosis", "400 mg"), ("Frequenz", "erhält")) for text in texts]
    # The first sentence again, as it is and with other spaces, and a line that has no word
    rows += [sentence("Diagnose: Asthma. Therapie mit Salbutamol.", ("Diagnose", "Asthma"), ("Medikation", "Salbutamol")), rows[0],
             sentence("Patient 0  erhält Ibuprofen 400 mg .", ("Medikation", "Ibuprofen")), sentence(" ")]
    json_lines(tmp_path / "sentences.jsonl", rows)
    dataset = convert("gptnermed", tmp_path)
    # The sentences are split by their words: the ten ones that differ
    words_of = {row["text"]: " ".join(row["text"].replace(".", " .").replace(":", " :").split()) for row in rows}
    where = splits.split(sorted(set(words_of.values()) - {""}))
    assert collections.Counter(where.values()) == {"train": 7, "validation": 1, "test": 2}
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset) == ["O", "B-Medikation", "I-Medikation", "B-Dosis", "I-Dosis", "B-Diagnose", "I-Diagnose"]
    # An example has the rank of its line, and no document: the thirteenth line has no word, and is no example
    found = sentences(dataset)
    assert {split: [number for number, _, _, _ in found[split]] for split in found} == {
        split: [str(rank) for rank, row in enumerate(rows[:12]) if where[words_of[row["text"]]] == split] for split in SPLITS}
    by_rank = {number: (document, words, tags) for split in found for number, document, words, tags in found[split]}
    assert by_rank["3"] == (None, "Patient 3 erhält Ibuprofen 400 mg .", "O O O B-Medikation B-Dosis I-Dosis O") and by_rank["10"] == (None, "Patient 0 erhält Ibuprofen 400 mg .", by_rank["0"][2])
    # The same words with other spaces are the same sentence for the splits, with the labels of its own line
    assert by_rank["11"] == (None, "Patient 0 erhält Ibuprofen 400 mg .", "O O O B-Medikation O O O")
    assert len({split for split in found for number, _, _, _ in found[split] if number in ("0", "10", "11")}) == 1
    assert by_rank["9"] == (None, "Diagnose : Asthma . Therapie mit Salbutamol .", "O O B-Diagnose O O O B-Medikation O")
    assert_same_columns(dataset, "gptnermed")
    assert refused(FileNotFoundError, "gptnermed", tmp_path / "missing") == f"{tmp_path}/missing/sentences.jsonl does not exist: the directory of GPTNERMED has sentences.jsonl"


def test_clefehealth2019_gives_a_summary_its_codes(tmp_path):
    """A summary has several codes, which a vertical bar separates in its file: the classes are the codes of every split, and a model reads the title and the goals."""
    columns = ("id", "title", "goals", "harms", "replacement", "reduction", "refinement", "labels")
    summaries = {"train": [(1, "Titel eins", 'Ziele, "eins".\nZweite Zeile.', "Schäden 1", "Ersatz 1", "Verminderung 1", "Verbesserung 1", "II|C00-C97"), (2, " Titel zwei ", "", "Schäden 2", "", "", "", "IX")],
                 "validation": [(3, "Titel drei", "Ziele drei.", "", "", "", "", "IX|II")], "test": [(4, "Titel vier", "Ziele vier.", "Schäden " * 20000, "", "", "", "VI")]}
    for split, rows in summaries.items():
        (tmp_path / "data").mkdir(exist_ok=True)
        with open(tmp_path / "data" / f"{split}.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([columns, *rows])
    # A part of a summary may be longer than what Python reads in a cell when it is not told: this limit is the one of Python, which the converter raises
    csv.field_size_limit(131072)
    dataset = convert("clefehealth2019", tmp_path)
    assert list(dataset) == ["train", "validation", "test"] and classes(dataset, "specialities") == ["C00-C97", "II", "IX", "VI"]
    # The codes of a summary in the order of its file, and as a vector of 0 and 1 in the order of the classes: a code may be in the test set alone
    assert dataset["train"][0] == {"id": "1", "text": 'Titel eins\nZiele, "eins".\nZweite Zeile.', "title": "Titel eins", "goals": 'Ziele, "eins".\nZweite Zeile.', "harms": "Schäden 1", "replacement": "Ersatz 1",
                                   "reduction": "Verminderung 1", "refinement": "Verbesserung 1", "specialities": [1, 0], "specialities_one_hot": [1.0, 1.0, 0.0, 0.0]}
    # A summary that has no goals is read by its title
    assert (dataset["train"][1]["text"], dataset["train"][1]["title"], dataset["train"][1]["specialities"]) == ("Titel zwei", " Titel zwei ", [2])
    assert [(row["id"], row["specialities"], row["specialities_one_hot"]) for split in ("validation", "test") for row in dataset[split]] == [("3", [2, 1], [0.0, 1.0, 1.0, 0.0]), ("4", [3], [0.0, 0.0, 0.0, 1.0])]
    assert (len(dataset["test"][0]["harms"]), dataset["test"][0]["text"]) == (160000, "Titel vier\nZiele vier.")
    # The classes are the codes of the files: the ones of this test are the ones of the synthetic corpus
    assert_same_columns(dataset, "clefehealth2019")
    (tmp_path / "data" / "validation.csv").unlink()
    assert refused(FileNotFoundError, "clefehealth2019", tmp_path) == f"{tmp_path}/data/validation.csv does not exist: the directory of the corpus of CLEF eHealth 2019 has data/validation.csv"


def test_codiesp_gives_a_case_the_codes_of_its_table(tmp_path, monkeypatch):
    """A case is a text file, and its codes are the lines that the table of the subset has for it: the classes are the codes of the cases of every split."""
    # The cases of a split are in the order of their names, whatever the order that the disk lists its files in
    listed = os.listdir
    monkeypatch.setattr(os, "listdir", lambda path: sorted(listed(path), reverse=True))
    root = tmp_path / "final_dataset_v4_to_publish"
    for name, cases in (("train", {"S0004-1": "Dolor torácico.\n", "S0004-2": " Sin fiebre.\n\n"}), ("dev", {"S0004-3": "Tos.\n"}), ("test", {"S0004-4": "Nada.\n"})):
        for case, content in cases.items():
            write(root / name / "text_files" / f"{case}.txt", content)
        # The English translations of the cases are not read
        write(root / name / "text_files_en" / "S0004-1.txt", "Chest pain.\n")
    # The codes of a case in the order of the table: a code that it has twice, a case that has no text file, and a line that has no code
    tables = {("train", "D"): "S0004-1\tr52\nS0004-1\tn44.8\nS0004-1\tr52\nS0004-9\tz99\nS0004-2\t\n", ("dev", "D"): "S0004-3\tr60.9\r\n", ("test", "D"): "S0004-4\ta23.9\nS0004-4\tr52\n",
              ("train", "P"): "S0004-1\tbw03zzz\n", ("dev", "P"): "", ("test", "P"): "S0004-4\t3e02329\nS0004-4\tbn20\n"}
    for (name, letter), content in tables.items():
        write(root / name / f"{name}{letter}.tsv", content)
    diagnoses, procedures = convert("codiesp", tmp_path, "diagnoses"), convert("codiesp", tmp_path, "procedures")
    assert list(diagnoses) == list(procedures) == ["train", "validation", "test"]
    assert classes(diagnoses, "specialities") == ["a23.9", "n44.8", "r52", "r60.9"] and classes(procedures, "specialities") == ["3e02329", "bn20", "bw03zzz"]
    # The codes of a case, and a vector of 0 and 1 in the order of the classes: a case that has no code is an example
    assert {split: list(diagnoses[split]) for split in diagnoses} == {
        "train": [{"id": "S0004-1", "text": "Dolor torácico.", "specialities": [2, 1], "specialities_one_hot": [0.0, 1.0, 1.0, 0.0]},
                  {"id": "S0004-2", "text": "Sin fiebre.", "specialities": [], "specialities_one_hot": [0.0, 0.0, 0.0, 0.0]}],
        "validation": [{"id": "S0004-3", "text": "Tos.", "specialities": [3], "specialities_one_hot": [0.0, 0.0, 0.0, 1.0]}],
        "test": [{"id": "S0004-4", "text": "Nada.", "specialities": [0, 2], "specialities_one_hot": [1.0, 0.0, 1.0, 0.0]}]}
    assert [(row["id"], row["specialities"]) for split in procedures for row in procedures[split]] == [("S0004-1", [2]), ("S0004-2", []), ("S0004-3", []), ("S0004-4", [0, 1])]
    # The codes of this test are the ones of the synthetic corpus, whose classes are then the same ones
    assert_same_columns(diagnoses, "codiesp", "diagnoses")
    assert_same_columns(procedures, "codiesp", "procedures")
    for subset in ("codes", None):
        assert refused(ValueError, "codiesp", tmp_path, subset) == f"CodiEsp has no subset {subset}: its subsets are diagnoses, procedures"
    # The table of a subset that is not there, and the directory of the texts of a split
    there = "the directory of CodiEsp has final_dataset_v4_to_publish/{}/, with the text files of its {} set and the tables of their codes, as its archive codiesp.zip unpacks"
    (root / "dev" / "devP.tsv").unlink()
    assert refused(FileNotFoundError, "codiesp", tmp_path, "procedures") == f"{root}/dev/devP.tsv does not exist: " + there.format("dev", "validation")
    shutil.rmtree(root / "test" / "text_files")
    assert refused(FileNotFoundError, "codiesp", tmp_path, "diagnoses") == f"{root}/test/text_files does not exist: " + there.format("test", "test")
