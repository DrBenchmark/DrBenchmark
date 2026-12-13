"""Tests of the converters: what makes a corpus of the files that its authors distribute.

The files are small ones, written as the ones of each corpus are: nothing is downloaded.
"""

import json
import re
import urllib.parse

import pytest

import synthetic
from helpers import ALL_TASKS, OF_OTHER_CORPORA, Task, load_module

from drbenchmark.corpus import registry, sources

SPLITS = ("train", "validation", "test")
# The corpora of the benchmark that are read where their authors distribute them
ON_THE_WEB = [corpus for corpus in registry.CORPORA.values() if isinstance(corpus.source, sources.Web)]


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def task_of(name):
    """The task that the script of a task of the benchmark creates."""
    task = Task(name)
    return load_module("drbenchmark_script_of_" + name.replace("-", "_"), task.scripts_dir / task.script).TASK


def address_of(source, name):
    """The address that a file of a source has: the one of a version that does not change, a record of Zenodo or a commit of a repository."""
    name = urllib.parse.quote(name)
    if isinstance(source, sources.Zenodo):
        assert isinstance(source.record, int)
        return f"https://zenodo.org/records/{source.record}/files/{name}?download=1"
    if isinstance(source, sources.HubFiles):
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", source.repository) and re.fullmatch(r"[0-9a-f]{40}", source.revision)
        return f"https://huggingface.co/datasets/{source.repository}/resolve/{source.revision}/{name}"
    if isinstance(source, sources.GitHub):
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", source.repository) and re.fullmatch(r"[0-9a-f]{40}", source.commit)
        return f"https://raw.githubusercontent.com/{source.repository}/{source.commit}/{name}"
    pytest.fail(f"The files of {type(source).__name__} are not the ones of a version that does not change")


def convert(corpus, directory, subset=None):
    """What a corpus of the catalogue makes of the files of a directory: its splits."""
    return registry.CORPORA[corpus].convert(directory, subset)


@pytest.mark.parametrize("corpus", ON_THE_WEB, ids=lambda corpus: corpus.name)
def test_corpus_of_the_web_has_its_files_and_its_converter(corpus):
    """Each subset has its files, at an address that always gives the same file, with its SHA-256; the class of the corpus reads them."""
    assert corpus.converter == corpus.name.lower() == corpus.source.converter and corpus.source.licence
    # The files of its subsets, then of the ones of its other languages
    assert tuple(corpus.source.files) == corpus.in_languages(corpus.languages()) and corpus.in_languages([corpus.language]) == corpus.subsets
    for subset, files in corpus.source.files.items():
        assert files, subset
        for name, (url, digest) in files.items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest), name
            # A commit of a repository of the HuggingFace Hub, or a record of Zenodo: neither a branch nor the last version
            assert url == address_of(corpus.source, name), url
    # Its class is the one of its module of the catalogue, in the directory of its language, and makes the corpus of these files
    assert type(corpus).__module__ == f"drbenchmark.corpus.catalogue.{corpus.language}.{corpus.converter}" and type(corpus).convert is not registry.Corpus.convert
    # The corpus has a recipe, and its tasks read its subsets: the tasks of the benchmark for a French corpus, the ones of the table of its language for another one
    assert {task.subset for task in ALL_TASKS + OF_OTHER_CORPORA if task.recipe == corpus.converter} == set(corpus.subsets)
    assert {task.language for task in ALL_TASKS + OF_OTHER_CORPORA if task.recipe == corpus.converter} == {corpus.language}


def assert_same_columns(dataset, recipe, subset):
    """The synthetic corpus that the tests train on has the columns of the corpus that the converter gives."""
    expected = synthetic.dataset_of(recipe, subset)["train"].features
    for split in SPLITS:
        assert dataset[split].features == expected, split


# ---------------------------------------------------------------------------------------------
# MediQAl
# ---------------------------------------------------------------------------------------------

def mediqal_question(number, answers, case=None, **changed):
    return {"id": str(number), "clinical_case": case, "question": f"Question {number} ?", "answer_a": "A", "answer_b": "B", "answer_c": "C", "answer_d": "D",
            "answer_e": "E", "correct_answers": answers, "task": "QCM", "medical_subject": "Cardiology", "question_type": "Reasoning", **changed}


def mediqal_files(directory):
    """The files of MediQAl, as its repository has them: one question per line, for each split of each subset."""
    questions = {
        "mcqu": {"train": [mediqal_question(1, "C"), mediqal_question(2, "A", "Un homme de 58 ans.")], "validation": [mediqal_question(3, "E", answer_e=None)],
                 "test": [mediqal_question(4, "B")]},
        "mcqm": {"train": [mediqal_question(5, "A,C,E", "Une fillette de 6 ans."), mediqal_question(6, "D, B")], "validation": [mediqal_question(7, "A,B,C,D,E")],
                 "test": [mediqal_question(8, "B,C")]},
    }
    for subset, splits in questions.items():
        for split, rows in splits.items():
            write(directory / subset / f"{split}.json", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return directory


def test_mediqal_is_read_from_the_files_of_its_repository(tmp_path):

    directory = mediqal_files(tmp_path / "mediqal")
    several = convert("mediqal", str(directory), "mcqm")
    assert {split: len(several[split]) for split in several} == {"train": 2, "validation": 1, "test": 1}
    assert several["train"].features["correct_answers"].feature.names == ["a", "b", "c", "d", "e"]
    assert several["train"][0] == {
        "id": "5", "clinical_case": "Une fillette de 6 ans.", "question": "Question 5 ?", "answer_a": "A", "answer_b": "B", "answer_c": "C", "answer_d": "D", "answer_e": "E",
        "correct_answers": [0, 2, 4], "medical_subject": "Cardiology", "question_type": "Reasoning"}
    # The right answers are given in the order of their letters, and a question without a clinical case has an empty one
    assert (several["train"][1]["correct_answers"], several["train"][1]["clinical_case"]) == ([1, 3], "")
    assert_same_columns(several, "mediqal", "mcqm")

    one = convert("mediqal", str(directory), "mcqu")
    assert [row["correct_answers"] for split in SPLITS for row in one[split]] == [[2], [0], [4], [1]]
    # An answer that the file does not have is an empty text
    assert one["validation"][0]["answer_e"] == ""
    assert_same_columns(one, "mediqal", "mcqu")

    (directory / "mcqu" / "test.json").unlink()
    with pytest.raises(FileNotFoundError) as error:
        convert("mediqal", str(directory), "mcqu")
    assert str(error.value) == f"{directory}/mcqu/test.json does not exist: the directory of MediQAl has mcqu/train.json, mcqu/validation.json, mcqu/test.json"
    with pytest.raises(ValueError, match="MediQAl has no subset oeq: its subsets are mcqu, mcqm"):
        convert("mediqal", str(directory), "oeq")


def test_tasks_of_mediqal_read_what_its_converter_gives(tmp_path):
    """The classes of the two tasks are the sets of right answers that their questions have: one answer, or several."""

    directory = mediqal_files(tmp_path / "mediqal")
    for name, subset, classes in (("mediqal-mcqa_mcqu", "mcqu", 5), ("mediqal-mcqa_mcqm", "mcqm", 26)):
        task, dataset = task_of(name), convert("mediqal", str(directory), subset)
        assert len(task.labels) == classes
        features = dataset["train"].features
        references = [task.reference(row, task.labels, features) for split in SPLITS for row in dataset[split]]
        assert references == {"mcqu": ["c", "a", "e", "b"], "mcqm": ["ace", "bd", "abcde", "bc"]}[subset]
        assert [task.labels[task.target(row, task.labels, features)] for split in SPLITS for row in dataset[split]] == references


# ---------------------------------------------------------------------------------------------
# MedExpQA
# ---------------------------------------------------------------------------------------------

def medexpqa_question(number, right, answers=5):
    options = {str(rank): (f"Réponse {rank}." if rank <= answers else None) for rank in range(1, 6)}
    return {"id": number, "correct_option": right, "full_question": f"Un cas clinique. Question {number} ?", "options": options, "full_answer": f"Explication {number}.",
            "full_answer_no_ref": f"Explication {number}.", "explanations": {}, "lang": "fr", "question_id_specific": number, "rag": {"clinical_case_options": {}},
            "type": "PÉDIATRIE", "year": 2013}


def medexpqa_files(directory):
    """The French files of MedExpQA, as its repository has them: one question per line, and a validation set that is called `dev`."""
    questions = {"train": [medexpqa_question(402, 3, answers=4), medexpqa_question(7, 5)], "dev": [medexpqa_question(274, 1)], "test": [medexpqa_question(190, 4)]}
    for name, rows in questions.items():
        write(directory / "data" / "fr" / f"{name}.fr.casimedicos.rag.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return directory


def test_medexpqa_is_read_from_the_files_of_its_repository(tmp_path):

    directory = medexpqa_files(tmp_path / "medexpqa")
    dataset = convert("medexpqa", str(directory))
    assert {split: len(dataset[split]) for split in dataset} == {"train": 2, "validation": 1, "test": 1}
    # The answers 1 to 5 are the answers a to e, and a question that has four answers has an empty fifth one
    assert dataset["train"][0] == {
        "id": "402", "question": "Un cas clinique. Question 402 ?", "answer_a": "Réponse 1.", "answer_b": "Réponse 2.", "answer_c": "Réponse 3.", "answer_d": "Réponse 4.",
        "answer_e": "", "correct_answers": [2], "explanation": "Explication 402.", "type": "PÉDIATRIE", "year": 2013}
    assert [row["correct_answers"] for split in SPLITS for row in dataset[split]] == [[2], [4], [0], [3]]
    assert dataset["train"][1]["answer_e"] == "Réponse 5."
    assert_same_columns(dataset, "medexpqa", None)

    # The task reads it: one right answer among five
    task, features = task_of("medexpqa-mcqa"), dataset["train"].features
    assert task.labels == ["a", "b", "c", "d", "e"]
    assert [task.reference(row, task.labels, features) for split in SPLITS for row in dataset[split]] == ["c", "e", "a", "d"]

    (directory / "data" / "fr" / "dev.fr.casimedicos.rag.jsonl").unlink()
    with pytest.raises(FileNotFoundError) as error:
        convert("medexpqa", str(directory))
    assert str(error.value) == (f"{directory}/data/fr/dev.fr.casimedicos.rag.jsonl does not exist: the directory of MedExpQA has data/fr/train.fr.casimedicos.rag.jsonl, "
                                "data/fr/dev.fr.casimedicos.rag.jsonl, data/fr/test.fr.casimedicos.rag.jsonl")


# ---------------------------------------------------------------------------------------------
# The splits of a corpus that is distributed without them, and PARHAF
# ---------------------------------------------------------------------------------------------

def test_split_of_a_document_only_depends_on_its_identifier():
    """Neither on the order that the documents are given in, nor on a random generator: the splits are always the same ones."""
    import collections
    import hashlib

    from drbenchmark.corpus import splits

    identifiers = [f"doc-{number}" for number in range(100)]
    found = splits.split(identifiers)
    assert collections.Counter(found.values()) == {"train": 70, "validation": 10, "test": 20}
    assert splits.split(reversed(identifiers)) == found and splits.split(sorted(identifiers, key=len)) == found
    # The order is the one of the SHA-256 of the identifiers: the splits of these documents never change
    assert splits.ordered(["b", "a", "c", "d"]) == sorted("abcd", key=lambda letter: hashlib.sha256(letter.encode()).hexdigest()) == ["d", "c", "b", "a"]
    assert [found[f"doc-{number}"] for number in range(10)] == ["validation", "validation", "train", "test", "train", "train", "train", "train", "train", "validation"]
    # A few documents: the training set first
    assert splits.split(["a", "b", "c"]) == {"c": "train", "b": "train", "a": "test"}
    assert splits.split([]) == {}
    with pytest.raises(ValueError, match="given twice"):
        splits.split(["a", "b", "a"])

    # Each group is split on its own: a class of a corpus has its share of each split
    groups = {"first": [f"first-{number}" for number in range(10)], "second": [f"second-{number}" for number in range(20)]}
    stratified = splits.stratified(groups)
    assert collections.Counter(split for identifier, split in stratified.items() if identifier.startswith("first")) == {"train": 7, "validation": 1, "test": 2}
    assert collections.Counter(split for identifier, split in stratified.items() if identifier.startswith("second")) == {"train": 14, "validation": 2, "test": 4}
    assert stratified == {**splits.split(groups["first"]), **splits.split(groups["second"])}


def parhaf_file(directory, patients):
    """The file of PARHAF, as its repository has it: a patient per row, with its reports as lists of types, of titles and of texts."""
    from datasets import Dataset

    rows = []
    for specialty, number, kinds in patients:
        header = f"Compte rendu du service de {specialty.capitalize()}"
        rows.append({
            "id": f"{specialty}-{number:05d}", "local_id": f"{number:05d}", "specialty": specialty, "author": "ABC", "reviewer": "DEF", "pool": "General",
            "documents": {"type": list(kinds), "header": [header] * len(kinds), "text": [f"{header}\n\nMonsieur {number}, rapport {kind}.\n" for kind in kinds],
                          "word_count": [8] * len(kinds)},
        })
    (directory / "data").mkdir(parents=True)
    Dataset.from_list(rows).to_parquet(str(directory / "data" / "train-00000-of-00001.parquet"))
    return directory


def test_parhaf_is_split_by_patient_in_each_specialty(tmp_path):
    import collections

    from drbenchmark.corpus.catalogue.fr import parhaf

    patients = [("PNEUMOLOGIE", number, ["CRH"]) for number in range(10)] + [("UROLOGIE", number, ["CRC", "CRO", "CRH"]) for number in range(10)]
    directory = parhaf_file(tmp_path / "parhaf", patients)
    dataset = convert("parhaf", str(directory))
    # Seven patients out of ten of each specialty are the training set, one the validation set and two the test set: a patient has one or three reports
    assert {split: len(dataset[split]) for split in dataset} == {"train": 7 + 21, "validation": 1 + 3, "test": 2 + 6}
    assert dataset["train"].features["specialty"].names == list(parhaf.SPECIALTIES) and len(parhaf.SPECIALTIES) == 20
    for split in SPLITS:
        assert collections.Counter(dataset[split]["specialty"]) == {17: len(dataset[split]) // 4, 19: 3 * len(dataset[split]) // 4}
    # The reports of a patient are in one split
    where = collections.defaultdict(set)
    for split in SPLITS:
        for row in dataset[split]:
            where[row["patient_id"]].add(split)
    assert len(where) == 20 and all(len(found) == 1 for found in where.values())
    # An example is a report, without its title
    report = next(row for split in SPLITS for row in dataset[split] if row["id"] == "UROLOGIE-00003-2")
    assert report == {"id": "UROLOGIE-00003-2", "patient_id": "UROLOGIE-00003", "document_type": "CRO", "header": "Compte rendu du service de Urologie",
                      "text": "Monsieur 3, rapport CRO.", "specialty": 19}
    assert_same_columns(dataset, "parhaf", None)
    # The splits do not depend on the order of the patients in the file
    again = convert("parhaf", str(parhaf_file(tmp_path / "again", list(reversed(patients)))))
    assert {split: sorted(again[split]["id"]) for split in SPLITS} == {split: sorted(dataset[split]["id"]) for split in SPLITS}

    with pytest.raises(ValueError, match="PARHAF has a specialty that is not known: 'DERMATOLOGIE'"):
        convert("parhaf", str(parhaf_file(tmp_path / "other", [("DERMATOLOGIE", 1, ["CRH"])])))
    with pytest.raises(FileNotFoundError) as error:
        convert("parhaf", str(tmp_path / "missing"))
    assert str(error.value) == f"{tmp_path}/missing/data/train-00000-of-00001.parquet does not exist: the directory of PARHAF has data/train-00000-of-00001.parquet"


def test_text_of_a_report_without_its_title():
    from drbenchmark.corpus.catalogue.fr import parhaf

    assert parhaf.without_header("Compte rendu\n\nMonsieur X.\n", "Compte rendu") == "Monsieur X."
    # A text that does not begin with its title, and a report without a title, are kept as they are
    assert parhaf.without_header("Monsieur X. Compte rendu", "Compte rendu") == "Monsieur X. Compte rendu"
    assert parhaf.without_header("  Monsieur X.  ", "") == "Monsieur X."
    assert task_of("parhaf-cls").encode({"text": "Monsieur X."}, lambda text, **options: {"read": text}, 512)["text"] == "Monsieur X."


# ---------------------------------------------------------------------------------------------
# The documents in the BRAT standoff format, and FRACCO
# ---------------------------------------------------------------------------------------------

def test_words_of_a_text_have_their_positions():
    from drbenchmark.corpus import brat

    text = "L'adénopathie sous-carinaire (2,5 cm) : pT2N0."
    words = brat.words_of(text)
    assert [word for _, _, word in words] == ["L'", "adénopathie", "sous", "-", "carinaire", "(", "2,5", "cm", ")", ":", "pT2N0", "."]
    assert all(text[start:end] == word for start, end, word in words)
    # A typographic apostrophe, a number before a full stop, and a number with its separators
    assert [word for _, _, word in brat.words_of("d’un poids de 70 kg. 1.000,5 mg\naujourd'hui")] == ["d’", "un", "poids", "de", "70", "kg", ".", "1.000,5", "mg", "aujourd'", "hui"]
    assert brat.words_of(" \n ") == []


def test_entities_of_an_annotation_file():
    """The lines `T` that have one of the labels, a fragment at a time: the notes, the attributes and the other labels are not read."""
    from drbenchmark.corpus import brat

    annotations = ("T1\tmorphologie 3 14\tadénopathie\n#1\tICD-O T1\t8000/6\nT2\ttopographie 15 19;20 29\tsous carinaire\n"
                   "T3\texpression_CIM 3 29\tadénopathie sous-carinaire\nA1\tNegation T1\n\nT4\tmorphologie 40 40\t\nT5\n")
    assert brat.entities_of(annotations, ("morphologie", "topographie")) == [(3, 14, "morphologie"), (15, 19, "topographie"), (20, 29, "topographie")]
    assert brat.entities_of(annotations, ("expression_CIM",)) == [(3, 29, "expression_CIM")]
    assert brat.tag_names(("first", "second")) == ["O", "B-first", "I-first", "B-second", "I-second"]


def test_sentences_of_a_document_and_labels_of_their_words():
    from drbenchmark.corpus import brat

    text = "Carcinome du sein gauche. Pas de métastase\nhépatique ni osseuse ! Tumeur bien différenciée"

    def span(words, label):
        return text.index(words), text.index(words) + len(words), label

    # An entity in another one is left out, and an entity over the end of a line keeps its words in one sentence
    fragments = [span("Carcinome", "morphologie"), span("sein", "topographie"), span("sein gauche", "topographie"), span("métastase\nhépatique", "morphologie"),
                 span("Tumeur", "morphologie"), span("bien différenciée", "differenciation")]
    assert brat.sentences_of(text, fragments) == [
        (["Carcinome", "du", "sein", "gauche", "."], ["B-morphologie", "O", "B-topographie", "I-topographie", "O"]),
        (["Pas", "de", "métastase", "hépatique", "ni", "osseuse", "!"], ["O", "O", "B-morphologie", "I-morphologie", "O", "O", "O"]),
        (["Tumeur", "bien", "différenciée"], ["B-morphologie", "B-differenciation", "I-differenciation"]),
    ]
    # Without the entity, a sentence ends with the line; two entities that follow each other are two entities
    assert [words for words, _ in brat.sentences_of("Pas de métastase\nhépatique", [])] == [["Pas", "de", "métastase"], ["hépatique"]]
    assert brat.sentences_of("sein gauche", [(0, 4, "topographie"), (5, 11, "topographie")])[0][1] == ["B-topographie", "B-topographie"]
    # An entity over a full stop keeps its words in one sentence: without it, the sentence ends there
    text = "Un ca. du sein. Fin."
    assert brat.sentences_of(text, [span("ca. du sein", "morphologie")]) == [(["Un", "ca", ".", "du", "sein", "."], ["O"] + ["B-morphologie"] + ["I-morphologie"] * 3 + ["O"]), (["Fin", "."], ["O", "O"])]
    assert [words for words, _ in brat.sentences_of(text, [span("du sein", "topographie")])] == [["Un", "ca", "."], ["du", "sein", "."], ["Fin", "."]]
    # Of two entities that have a word in common, the longest one is kept, and the one that begins first when they have the same length
    assert brat.sentences_of("abc def ghi", [(0, 7, "first"), (4, 11, "second")]) == brat.sentences_of("abc def ghi", [(4, 11, "second"), (0, 7, "first")]) == [
        (["abc", "def", "ghi"], ["B-first", "I-first", "O"])]
    assert brat.sentences_of("abc def ghi", [(0, 7, "first"), (4, 12, "second")]) == [(["abc", "def", "ghi"], ["O", "B-second", "I-second"])]
    # A part of a word is the word
    assert brat.sentences_of("hypoderme", [(4, 9, "topographie")]) == [(["hypoderme"], ["B-topographie"])]
    assert brat.sentences_of("", []) == []


def fracco_files(directory, documents=10):
    """The files of FRACCO, as its archive unpacks: a text file and an annotation file for each clinical case."""
    files = directory / "FRACCO" / "ann_txt_files"
    for number in range(documents):
        text = f"ANAMNÈSE\nPatient {number} : carcinome pulmonaire bien différencié. Pas d'adénopathie sous-carinaire.\n"
        annotations = [("morphologie", "carcinome"), ("topographie", "pulmonaire"), ("differenciation", "bien différencié"), ("expression_CIM", "carcinome pulmonaire bien différencié"),
                       ("morphologie", "adénopathie"), ("topographie", "sous-carinaire")]
        lines = [f"T{rank}\t{label} {text.index(words)} {text.index(words) + len(words)}\t{words}" for rank, (label, words) in enumerate(annotations, start=1)]
        write(files / f"cc_onco{number}.txt", text)
        write(files / f"cc_onco{number}.ann", "\n".join(lines + ["#1\tICD-O T1\t8010/3"]) + "\n")
    write(directory / "FRACCO" / "GuideAnnotation.docx", "a guide")
    return directory


def test_fracco_is_read_from_its_documents(tmp_path):
    import collections

    from drbenchmark.corpus import splits

    directory = fracco_files(tmp_path / "fracco")
    dataset = convert("fracco", str(directory))
    # Three sentences for a document, and seven documents out of ten in the training set
    assert {split: len(dataset[split]) for split in dataset} == {"train": 21, "validation": 3, "test": 6}
    assert dataset["train"].features["ner_tags"].feature.names == ["O", "B-morphologie", "I-morphologie", "B-topographie", "I-topographie", "B-differenciation", "I-differenciation"]
    where = splits.split([f"cc_onco{number}" for number in range(10)])
    for split in SPLITS:
        assert set(dataset[split]["document_id"]) == {name for name, found in where.items() if found == split}
    assert_same_columns(dataset, "fracco", None)
    # The sentences of the first document, in the order of the names of the documents: the whole expression that has a code is not an entity of the task
    names = dataset["train"].features["ner_tags"].feature.names
    first = [row for split in SPLITS for row in dataset[split] if row["document_id"] == "cc_onco0"]
    assert [(row["id"], row["tokens"], [names[tag] for tag in row["ner_tags"]]) for row in first] == [
        ("0", ["ANAMNÈSE"], ["O"]),
        ("1", ["Patient", "0", ":", "carcinome", "pulmonaire", "bien", "différencié", "."], ["O", "O", "O", "B-morphologie", "B-topographie", "B-differenciation", "I-differenciation", "O"]),
        ("2", ["Pas", "d'", "adénopathie", "sous", "-", "carinaire", "."], ["O", "O", "B-morphologie", "B-topographie", "I-topographie", "I-topographie", "O"]),
    ]
    assert collections.Counter(len(row["tokens"]) for split in SPLITS for row in dataset[split]) == {1: 10, 8: 10, 7: 10}
    assert sorted(int(row["id"]) for split in SPLITS for row in dataset[split]) == list(range(30))

    with pytest.raises(FileNotFoundError) as error:
        convert("fracco", str(tmp_path / "missing"))
    assert str(error.value) == f"{tmp_path}/missing/FRACCO/ann_txt_files does not exist: the directory of FRACCO has FRACCO/ann_txt_files/, as its archive FRACCO.zip unpacks"


def test_fracco_is_read_from_its_archive(tmp_path):
    """As the command that downloads does: the archive is checked, unpacked, and its documents are read."""
    import hashlib
    import shutil

    directory = fracco_files(tmp_path / "packed")
    archive = shutil.make_archive(str(tmp_path / "FRACCO"), "zip", directory)
    digest = hashlib.sha256(open(archive, "rb").read()).hexdigest()
    source = sources.Web({None: {"FRACCO.zip": ("file://" + archive, digest)}}, "fracco", "cc-by-4.0")
    dataset = source.fetch(None)
    assert {split: list(dataset[split]) for split in SPLITS} == {split: list(convert("fracco", str(directory))[split]) for split in SPLITS}
    # The address of the archive of the benchmark is the one of a record of Zenodo, which does not change
    (name, (url, _)), = registry.CORPORA["fracco"].source.files[None].items()
    assert (name, url) == ("FRACCO.zip", "https://zenodo.org/records/17284817/files/FRACCO.zip?download=1")


# ---------------------------------------------------------------------------------------------
# FRASIMED
# ---------------------------------------------------------------------------------------------

def frasimed_files(directory, documents=10):
    """The files of FRASIMED, as its archive unpacks: the documents of its two subsets, each in its directory."""
    for number in range(documents):
        text = f"Patient {number} avec une insuffisance rénale chronique.\nPas de diabète de type 2.\n"
        annotations = [("disease", "insuffisance rénale chronique"), ("disease", "insuffisance rénale"), ("disease", "diabète de type 2")]
        lines = [f"T{rank}\t{label} {text.index(words)} {text.index(words) + len(words)}\t{words}" for rank, (label, words) in enumerate(annotations, start=1)]
        write(directory / "DISTEMIST-FRASIMED" / f"S0004-{number}-1.txt", text)
        write(directory / "DISTEMIST-FRASIMED" / f"S0004-{number}-1.ann", "\n".join(lines + ["#1\tSNOMED T1\t90688005"]) + "\n")
    write(directory / "CANTEMIST-FRASIMED" / "cc_onco1.txt", "Un carcinome.\n")
    write(directory / "CANTEMIST-FRASIMED" / "cc_onco1.ann", "T1\tmorphology-onco 3 12\tcarcinome\n")
    return directory


def test_frasimed_is_read_from_the_documents_of_one_subset(tmp_path):

    directory = frasimed_files(tmp_path / "frasimed")
    dataset = convert("frasimed", str(directory), "distemist")
    # Two sentences for a document, and seven documents out of ten in the training set: the documents of the other subset are not read
    assert {split: len(dataset[split]) for split in dataset} == {"train": 14, "validation": 2, "test": 4}
    assert dataset["train"].features["ner_tags"].feature.names == ["O", "B-disease", "I-disease"]
    assert not any(name.startswith("cc_onco") for split in SPLITS for name in dataset[split]["document_id"])
    assert_same_columns(dataset, "frasimed", "distemist")
    # An entity in another one is left out
    first = [row for split in SPLITS for row in dataset[split] if row["document_id"] == "S0004-0-1"]
    assert [(row["tokens"], row["ner_tags"]) for row in first] == [
        (["Patient", "0", "avec", "une", "insuffisance", "rénale", "chronique", "."], [0, 0, 0, 0, 1, 2, 2, 0]),
        (["Pas", "de", "diabète", "de", "type", "2", "."], [0, 0, 1, 2, 2, 2, 0]),
    ]

    with pytest.raises(ValueError, match="FRASIMED has no subset cantemist: the subset that the benchmark reads is distemist"):
        convert("frasimed", str(directory), "cantemist")
    with pytest.raises(FileNotFoundError) as error:
        convert("frasimed", str(tmp_path / "missing"), "distemist")
    assert str(error.value) == f"{tmp_path}/missing/DISTEMIST-FRASIMED does not exist: the directory of FRASIMED has DISTEMIST-FRASIMED/, as its archive FRASIMED.zip unpacks"
    # Its only subset is the one that is meant without a name
    assert registry.subset_of("DrBenchmark/FRASIMED") == "distemist" and registry.CORPORA["frasimed"].subsets == ("distemist",)
    (name, (url, _)), = registry.CORPORA["frasimed"].source.files["distemist"].items()
    assert (name, url) == ("FRASIMED.zip", "https://zenodo.org/records/8355629/files/FRASIMED.zip?download=1")


# ---------------------------------------------------------------------------------------------
# FrBMedQA
# ---------------------------------------------------------------------------------------------

def frbmedqa_example(number, answer=1, entities=("Peau", "Épiderme", "Derme")):
    return {"passage": f". L'@entity1 {number} est une couche de la @entity0 (@entity{len(entities) - 1}, @entity7).",
            "question": f" La @entity0 a trois couches : l'@entity1, le @placeholder et l'hypo@entity{len(entities) - 1} ",
            "entities_list": [{f"@entity{rank}": name} for rank, name in enumerate(entities)], "answer": f"@entity{answer}"}


def frbmedqa_files(directory, splits=None):
    """The files of FrBMedQA, as its repository has them: a list of examples for each split, with the same example in several places."""
    splits = splits or {
        "train": [frbmedqa_example(0), frbmedqa_example(1, answer=2), frbmedqa_example(0), frbmedqa_example(2, answer=0, entities=("Sodium", "Calcium"))],
        "val": [frbmedqa_example(1, answer=2), frbmedqa_example(3)],
        "test": [frbmedqa_example(3), frbmedqa_example(0), frbmedqa_example(4, answer=11, entities=[f"Entité {rank}" for rank in range(12)])],
    }
    for name, rows in splits.items():
        write(directory / "FrBMedQA" / "Setting_a" / f"{name}.json", json.dumps(rows, ensure_ascii=False))
    return directory


def test_frbmedqa_has_the_names_of_its_entities_and_each_example_once(tmp_path):
    directory = frbmedqa_files(tmp_path / "frbmedqa")
    dataset = convert("frbmedqa", str(directory))
    # An example that is already in its set, in the training set or in the validation set is left out
    assert {split: len(dataset[split]) for split in dataset} == {"train": 3, "validation": 1, "test": 1}
    assert [row["id"] for split in SPLITS for row in dataset[split]] == ["0", "1", "2", "3", "4"]
    assert dataset["train"].features["answer"].names == [str(number) for number in range(39)]
    # The entities are their names in the texts: one that the example does not name is left as it is, and the missing one stays where it is
    assert dataset["train"][0] == {
        "id": "0", "passage": ". L'Épiderme 0 est une couche de la Peau (Derme, @entity7).", "question": "La Peau a trois couches : l'Épiderme, le @placeholder et l'hypoDerme",
        "candidates": "Peau | Épiderme | Derme", "answer": 1}
    assert (dataset["train"][2]["candidates"], dataset["train"][2]["answer"]) == ("Sodium | Calcium", 0)
    assert (dataset["test"][0]["answer"], dataset["test"][0]["candidates"].split(" | ")[11]) == (11, "Entité 11")
    assert_same_columns(dataset, "frbmedqa", None)

    # What the files are expected to have
    with pytest.raises(ValueError, match="whose answer is not one of its entities: '@entity5'"):
        convert("frbmedqa", str(frbmedqa_files(tmp_path / "answer", {"train": [frbmedqa_example(0, answer=5)], "val": [], "test": []})))
    gap = {**frbmedqa_example(0), "entities_list": [{"@entity0": "Peau"}, {"@entity2": "Derme"}]}
    with pytest.raises(ValueError, match="whose entities are not numbered from 0 to at most 38: @entity0, @entity2"):
        convert("frbmedqa", str(frbmedqa_files(tmp_path / "gap", {"train": [gap], "val": [], "test": []})))
    (directory / "FrBMedQA" / "Setting_a" / "val.json").unlink()
    with pytest.raises(FileNotFoundError) as error:
        convert("frbmedqa", str(directory))
    assert str(error.value) == (f"{directory}/FrBMedQA/Setting_a/val.json does not exist: the directory of FrBMedQA has FrBMedQA/Setting_a/train.json, "
                                "FrBMedQA/Setting_a/val.json, FrBMedQA/Setting_a/test.json")


def test_frbmedqa_reads_the_number_of_an_entity_before_the_digits_of_the_text(tmp_path):
    """`@entity33` is the entity 3 and the digit 3 in an example that has six entities: the files do not always have a space after a number."""
    from drbenchmark.corpus.catalogue.fr import frbmedqa

    six = ["Protéines", "Cellules", "Auto-immunité", "Vitamine D", "Glycosylation", "Sang"]
    # The digits that follow the number of an entity are the ones of the text, which keeps them
    assert frbmedqa.with_names("la @entity33 et le @entity5", six) == "la Vitamine D3 et le Sang"
    assert frbmedqa.with_names("< ref name=Thyroide@entity11999/ >", six) == "< ref name=ThyroideCellules1999/ >"
    # The number is the longest one that the example has an entity for
    twelve = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze"]
    assert frbmedqa.with_names("@entity1 @entity11 @entity10 @entity119 @entity12", twelve) == "un onze dix onze9 un2"
    # A number is written without a zero before it: what follows the entity 0 is text
    assert frbmedqa.with_names("< ref name=Saturnisme@entity094/ > @entity01 @entity0 @entity00", twelve) == "< ref name=Saturnismezéro94/ > zéro1 zéro zéro0"
    # An entity that the example does not name, whatever the number that is read, is left as it is
    assert frbmedqa.with_names("@entity7 et @entity94", six) == "@entity7 et @entity94"

    # In the corpus: the passage, the question and the candidates of an example whose numbers are followed by digits
    row = {"passage": "Le @entity01 % du @entity1.", "question": "@placeholder, ou @entity22", "entities_list": [{"@entity0": "Calcium"}, {"@entity1": "Sang"}, {"@entity2": "Vitamine D"}],
           "answer": "@entity2"}
    dataset = convert("frbmedqa", str(frbmedqa_files(tmp_path / "digits", {"train": [row], "val": [frbmedqa_example(1)], "test": [frbmedqa_example(2)]})))
    assert dataset["train"][0] == {"id": "0", "passage": "Le Calcium1 % du Sang.", "question": "@placeholder, ou Vitamine D2", "candidates": "Calcium | Sang | Vitamine D", "answer": 2}


def test_task_of_frbmedqa_gives_the_number_of_the_right_candidate(tmp_path):
    """The model reads the question, the candidates after their numbers and the passage; its classes are the numbers, and its scores the ones of the questions."""
    import types

    task = task_of("frbmedqa-mcqa")
    example = {"question": "le @placeholder et l'hypoderme", "candidates": "Peau | Épiderme | Derme", "passage": "Un passage."}
    with_mask = types.SimpleNamespace(cls_token="<s>", sep_token="</s>", eos_token="</s>", bos_token="<s>", special_tokens_map={"mask_token": "<mask>"})
    assert task.build_text(example, with_mask) == "<s> le <mask> et l'hypoderme </s> 0 : Peau </s> 1 : Épiderme </s> 2 : Derme </s> Un passage. </s>"
    # A tokenizer that has no token for a masked word reads the missing entity as the corpus writes it
    without_mask = types.SimpleNamespace(cls_token="<s>", sep_token="</s>", eos_token="</s>", bos_token="<s>", special_tokens_map={})
    assert task.build_text(example, without_mask) == "<s> le @placeholder et l'hypoderme </s> 0 : Peau </s> 1 : Épiderme </s> 2 : Derme </s> Un passage. </s>"

    dataset = convert("frbmedqa", str(frbmedqa_files(tmp_path / "frbmedqa")))
    labels, features = task.label_names(dataset), dataset["train"].features
    assert labels == [str(number) for number in range(39)] and task.labels is None
    assert [task.target(row, labels, features) for row in dataset["train"]] == [1, 2, 0]
    assert task.reference(dataset["test"][0], labels, features) == "11"
    # An answer is one number: `11` is neither `1` nor two answers. A question has one right answer: its accuracy comes first, and is the score of the task
    third = pytest.approx(1 / 3)
    assert task.metrics(["11", "1", "0"], ["1", "1", "10"], labels) == {"accuracy": third, "hamming_score": third, "exact_match": third}
    assert list(task.metrics(["11"], ["11"], labels)) == ["accuracy", "hamming_score", "exact_match"]
    scores, references, predictions = task.results([11, 1], [11, 0], labels)
    assert (scores, references, predictions) == ({"accuracy": 0.5, "hamming_score": 0.5, "exact_match": 0.5}, ["11", "1"], ["11", "0"])
    # The accuracy chooses the checkpoint of a run too
    assert task.metric_for_best_model == "accuracy"
