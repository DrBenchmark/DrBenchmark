"""Tests of the converters: what makes a corpus of the files that its authors distribute.

The files are small ones, written as the ones of each corpus are: nothing is downloaded.
"""

import importlib
import json
import re

import pytest

import synthetic
from helpers import ALL_TASKS, Task, load_module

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


@pytest.mark.parametrize("corpus", ON_THE_WEB, ids=lambda corpus: corpus.name)
def test_corpus_of_the_web_has_its_files_and_its_converter(corpus):
    """Each subset has its files, at an address that always gives the same file, with its SHA-256; a module of the package reads them."""
    assert corpus.converter == corpus.name.lower() == corpus.source.converter and corpus.source.licence
    assert tuple(corpus.source.files) == corpus.subsets
    for subset, files in corpus.source.files.items():
        assert files, subset
        for name, (url, digest) in files.items():
            assert re.fullmatch(r"[0-9a-f]{64}", digest), name
            # A commit of a repository of the HuggingFace Hub, or a record of Zenodo: neither a branch nor the last version
            assert re.fullmatch(r"https://huggingface\.co/datasets/[\w.-]+/[\w.-]+/resolve/[0-9a-f]{40}/" + re.escape(name), url) or re.fullmatch(
                r"https://zenodo\.org/records/\d+/files/" + re.escape(name) + r"\?download=1", url), url
    converter = importlib.import_module(f"drbenchmark.corpus.converters.{corpus.converter}")
    assert callable(converter.convert)
    # The corpus has a recipe, and its tasks read its subsets
    assert {task.subset for task in ALL_TASKS if task.recipe == corpus.converter} == set(corpus.subsets)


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
    from drbenchmark.corpus.converters import mediqal

    directory = mediqal_files(tmp_path / "mediqal")
    several = mediqal.convert(str(directory), "mcqm")
    assert {split: len(several[split]) for split in several} == {"train": 2, "validation": 1, "test": 1}
    assert several["train"].features["correct_answers"].feature.names == ["a", "b", "c", "d", "e"]
    assert several["train"][0] == {
        "id": "5", "clinical_case": "Une fillette de 6 ans.", "question": "Question 5 ?", "answer_a": "A", "answer_b": "B", "answer_c": "C", "answer_d": "D", "answer_e": "E",
        "correct_answers": [0, 2, 4], "medical_subject": "Cardiology", "question_type": "Reasoning"}
    # The right answers are given in the order of their letters, and a question without a clinical case has an empty one
    assert (several["train"][1]["correct_answers"], several["train"][1]["clinical_case"]) == ([1, 3], "")
    assert_same_columns(several, "mediqal", "mcqm")

    one = mediqal.convert(str(directory), "mcqu")
    assert [row["correct_answers"] for split in SPLITS for row in one[split]] == [[2], [0], [4], [1]]
    # An answer that the file does not have is an empty text
    assert one["validation"][0]["answer_e"] == ""
    assert_same_columns(one, "mediqal", "mcqu")

    (directory / "mcqu" / "test.json").unlink()
    with pytest.raises(FileNotFoundError) as error:
        mediqal.convert(str(directory), "mcqu")
    assert str(error.value) == f"{directory}/mcqu/test.json does not exist: the directory of MediQAl has mcqu/train.json, mcqu/validation.json, mcqu/test.json"
    with pytest.raises(ValueError, match="MediQAl has no subset oeq: its subsets are mcqu, mcqm"):
        mediqal.convert(str(directory), "oeq")


def test_tasks_of_mediqal_read_what_its_converter_gives(tmp_path):
    """The classes of the two tasks are the sets of right answers that their questions have: one answer, or several."""
    from drbenchmark.corpus.converters import mediqal

    directory = mediqal_files(tmp_path / "mediqal")
    for name, subset, classes in (("mediqal-mcqa_mcqu", "mcqu", 5), ("mediqal-mcqa_mcqm", "mcqm", 26)):
        task, dataset = task_of(name), mediqal.convert(str(directory), subset)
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
    from drbenchmark.corpus.converters import medexpqa

    directory = medexpqa_files(tmp_path / "medexpqa")
    dataset = medexpqa.convert(str(directory))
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
        medexpqa.convert(str(directory))
    assert str(error.value) == (f"{directory}/data/fr/dev.fr.casimedicos.rag.jsonl does not exist: the directory of MedExpQA has data/fr/train.fr.casimedicos.rag.jsonl, "
                                "data/fr/dev.fr.casimedicos.rag.jsonl, data/fr/test.fr.casimedicos.rag.jsonl")
