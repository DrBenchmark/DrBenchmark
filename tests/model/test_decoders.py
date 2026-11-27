"""Tests of `drbenchmark.model.decoders`: the prompts of a task, what a decoder is given for one, and how its answer is read.

No run is done here: the runs of the tasks with a small decoder are in `tests/train/test_decoders.py`.
"""

import subprocess
import sys

import pytest

import synthetic
from helpers import ALL_TASKS, REPO, Task, load_module

from drbenchmark.model import decoders
from drbenchmark.model.decoders import multi_label_classification, multiple_choice, prompts, regression, sequence_classification, token_classification
from drbenchmark.task import base
from drbenchmark.task import multi_label_classification as several_classes
from drbenchmark.task import multiple_choice as questions
from drbenchmark.task import regression as similarity
from drbenchmark.task import sequence_classification as classes
from drbenchmark.task import token_classification as word_labels

# The modules of the package that read an answer: one for each kind of task that a decoder answers
KINDS = ("multiple_choice", "sequence_classification", "multi_label_classification", "regression", "token_classification")
# The tasks of the benchmark that have prompts for a decoder
WITH_PROMPTS = [task for task in ALL_TASKS if (task.config_path.parents[1] / "prompts" / task.config_path.name).is_file()]

PROMPTS = """\
# What a decoder is asked
first:
  system: |-
    Tu es un assistant.
  user: |-
    {{ text }}
    Réponds par une classe : {{ labels | join(', ') }}.
second:
  user: "Phrase : {{ tokens | join(' ') }}"
  answer: "Classe :"
  max_new_tokens: 4
"""


def task_of(name):
    """The task that the script of a task of the benchmark creates."""
    task = Task(name)
    return load_module("drbenchmark_decoder_of_" + name.replace("-", "_"), task.scripts_dir / task.script).TASK


@pytest.fixture
def recipe(tmp_path):
    """A recipe with the YAML file of a task and the file of its prompts: the path of the YAML file."""
    (tmp_path / "yaml").mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "yaml" / "cls.yaml").write_text("task: mine-cls\n", encoding="utf-8")
    (tmp_path / "prompts" / "cls.yaml").write_text(PROMPTS, encoding="utf-8")
    return tmp_path / "yaml" / "cls.yaml"


# ---------------------------------------------------------------------------------------------
# The prompts of a task
# ---------------------------------------------------------------------------------------------

def test_prompts_of_a_task_are_next_to_its_yaml_file(recipe):
    assert prompts.file_of(recipe) == str(recipe.parents[1] / "prompts" / "cls.yaml")
    assert prompts.file_of("recipes/cas/yaml/ner_neg.yaml") == str(REPO / "recipes" / "cas" / "prompts" / "ner_neg.yaml")


def test_prompt_of_a_run_is_the_first_one_or_the_one_that_is_named(recipe):
    first, second = prompts.find(recipe), prompts.find(recipe, "second")
    assert (first.name, first.system, first.answer, first.max_new_tokens) == ("first", "Tu es un assistant.", "Réponse :", 32)
    assert first.user == "{{ text }}\nRéponds par une classe : {{ labels | join(', ') }}."
    assert (second.name, second.system, second.user, second.answer, second.max_new_tokens) == ("second", None, "Phrase : {{ tokens | join(' ') }}", "Classe :", 4)
    assert prompts.find(recipe, "first") == first and first.file == second.file == str(recipe.parents[1] / "prompts" / "cls.yaml")
    assert list(prompts.read(first.file)) == ["first", "second"]


def test_prompt_of_another_file_is_given_by_the_path_of_the_file(recipe, tmp_path, monkeypatch):
    other = tmp_path / "other.yaml"
    other.write_text("mine:\n  user: '{{ text }} ?'\nnext:\n  user: '{{ text }} !'\n", encoding="utf-8")
    assert (prompts.find(recipe, str(other)).name, prompts.find(recipe, str(other)).user) == ("mine", "{{ text }} ?")
    # A task that has no prompt of its own is asked the one of the file
    (tmp_path / "yaml" / "ner.yaml").write_text("task: mine-ner\n", encoding="utf-8")
    assert prompts.find(tmp_path / "yaml" / "ner.yaml", str(other)).file == str(other)
    # The name of a prompt of the task is this prompt, even when a file of the current directory has this name
    (tmp_path / "second").write_text("another:\n  user: '{{ text }}'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert prompts.find(recipe, "second").name == "second" and prompts.find(recipe, "other.yaml").name == "mine"


def test_prompt_of_a_run_is_the_one_that_its_arguments_name(recipe, tmp_path):
    """The arguments of a run have the name of its prompt and the file that has it: the run reads this prompt, wherever the file is."""
    from types import SimpleNamespace as Arguments

    other = tmp_path / "other.yaml"
    other.write_text("mine:\n  user: '{{ text }} ?'\nnext:\n  user: '{{ text }} !'\n", encoding="utf-8")
    assert prompts.of_a_run(Arguments(prompt="next", prompt_file=str(other))).user == "{{ text }} !"
    assert prompts.of_a_run(Arguments(prompt="second", prompt_file=prompts.file_of(recipe))) == prompts.find(recipe, "second")
    with pytest.raises(prompts.PromptError) as error:
        prompts.of_a_run(Arguments(prompt="first", prompt_file=str(other)))
    assert str(error.value) == f"`first` is not a prompt of {other} any more, which has `mine`, `next`."


def test_prompt_that_is_not_there_is_said(recipe, tmp_path):
    with pytest.raises(prompts.PromptError) as error:
        prompts.find(recipe, "third")
    assert str(error.value) == f"`third` is neither a prompt of {tmp_path / 'prompts' / 'cls.yaml'}, which has `first`, `second`, nor a file of prompts."
    (tmp_path / "yaml" / "ner.yaml").write_text("task: mine-ner\n", encoding="utf-8")
    for asked in (None, "first"):
        with pytest.raises(prompts.PromptError) as error:
            prompts.find(tmp_path / "yaml" / "ner.yaml", asked)
        assert str(error.value).startswith(f"A decoder has no prompt for this task: {tmp_path / 'prompts' / 'ner.yaml'} is not there. ")


@pytest.mark.parametrize("written, said", [
    ("", " has no prompt: a file of prompts gives each prompt a name, then its texts, `user` and `system`."),
    ("- first\n- second\n", " has no prompt: a file of prompts gives each prompt a name, then its texts, `user` and `system`."),
    ("first: [unclosed\n", " is not a YAML file: "),
    ("first: a text\n", ", prompt `first`: a prompt has a name, then its texts, `user` and `system`."),
    ("first:\n  system: Tu es un assistant.\n", ", prompt `first`: `user` is not given. It is what the model is asked for an example."),
    ("first:\n  user: '  '\n", ", prompt `first`: `user` is not given. It is what the model is asked for an example."),
    ("first:\n  user: '{{ text }}'\n  assistant: Oui\n", ", prompt `first`: `assistant` is not known. A prompt has `system`, `user`, `answer`, `max_new_tokens`, `reference`."),
    ("first:\n  user: '{{ text }}'\n  reference: [a]\n", ", prompt `first`: `reference` is a text, got ['a']."),
    ("first:\n  user: '{{ text }}'\n  reference: '{{ reference'\n", ", prompt `first`: `reference` is not a template that Jinja reads, line 1: "),
    ("first:\n  user: '{{ text }}'\n  system: [a, b]\n", ", prompt `first`: `system` is a text, got ['a', 'b']."),
    ("first:\n  user: '{{ text }}'\n  max_new_tokens: 0\n", ", prompt `first`: `max_new_tokens` is a whole number, at least 1, got 0."),
    ("first:\n  user: '{{ text }}'\n  max_new_tokens: '8'\n", ", prompt `first`: `max_new_tokens` is a whole number, at least 1, got '8'."),
    ("first:\n  user: '{{ text }'\n", ", prompt `first`: `user` is not a template that Jinja reads, line 1: "),
    ("first:\n  user: '{% if text %}{{ text }}'\n", ", prompt `first`: `user` is not a template that Jinja reads, line 1: "),
])
def test_file_that_is_not_one_of_prompts_is_said(written, said, tmp_path):
    path = tmp_path / "prompts.yaml"
    path.write_text(written, encoding="utf-8")
    with pytest.raises(prompts.PromptError) as error:
        prompts.read(path)
    assert str(error.value).startswith(f"{path}{said}")


def test_file_that_cannot_be_read_is_said(tmp_path):
    with pytest.raises(prompts.PromptError) as error:
        prompts.read(tmp_path / "not_there.yaml")
    assert str(error.value) == f"{tmp_path / 'not_there.yaml'} cannot be read: No such file or directory."


def test_prompt_is_named_by_what_it_has(recipe, tmp_path):
    """The digest of a prompt is the one of its texts and of its number of tokens: neither its name nor its file changes it."""
    first = prompts.find(recipe)
    assert len(first.digest) == 16 and int(first.digest, 16) >= 0
    other = tmp_path / "other.yaml"
    other.write_text(PROMPTS.replace("first:", "another:"), encoding="utf-8")
    assert prompts.find(recipe, str(other)).name == "another" and prompts.find(recipe, str(other)).digest == first.digest
    digests = {first.digest}
    for old, new in (("Tu es un assistant.", "Tu es un médecin."), ("Réponds par", "Donne"), ("first:\n", "first:\n  answer: 'Classe :'\n"), ("first:\n", "first:\n  max_new_tokens: 8\n")):
        other.write_text(PROMPTS.replace(old, new), encoding="utf-8")
        digests.add(prompts.find(recipe, str(other)).digest)
    assert len(digests) == 5
    # What a prompt does not say is what a run does without it: saying it changes nothing
    other.write_text(PROMPTS.replace("first:\n", "first:\n  answer: 'Réponse :'\n  max_new_tokens: 32\n"), encoding="utf-8")
    assert prompts.find(recipe, str(other)).digest == first.digest


def test_prompt_says_how_the_answer_of_an_example_is_written(recipe, tmp_path):
    """`reference` is a template for the answers of the examples that a run shows: a prompt that does not say it is the prompt that it was before."""
    first = prompts.find(recipe)
    assert first.reference is None and "reference" not in first.described()
    # The digests that the code gave before a prompt could say it: a run that was computed with such a prompt keeps its name
    assert (first.digest, prompts.find(recipe, "second").digest) == ("6ddf2ecc04a5d31b", "b33ba43c7ba44ca1")
    other = tmp_path / "other.yaml"
    other.write_text(PROMPTS.replace("first:\n", "first:\n  reference: '{{ reference | upper }}'\n"), encoding="utf-8")
    with_it = prompts.find(recipe, str(other))
    assert with_it.reference == "{{ reference | upper }}" and with_it.described()["reference"] == "{{ reference | upper }}"
    # Another way to write the answers is another prompt
    assert with_it.digest != first.digest
    # The template of the prompt, or the one that is given for a prompt that has none: it is also given what should be predicted
    values = {"text": "Le patient tousse.", "labels": ["negation", "neutral"], "reference": "neutral"}
    assert prompts.rendered(with_it, prompts.compiled(with_it, "reference", "{{ reference }}"), values) == "NEUTRAL"
    assert prompts.rendered(first, prompts.compiled(first, "reference", "{{ reference }} ({{ labels | length }})"), values) == "neutral (2)"
    assert prompts.rendered(first, prompts.compiled(first), values) == "Le patient tousse.\nRéponds par une classe : negation, neutral."


def test_prompt_is_described_in_the_results_with_its_texts(recipe, monkeypatch):
    described = prompts.find(recipe, "second").described()
    assert described == {
        "name": "second", "file": str(recipe.parents[1] / "prompts" / "cls.yaml"), "digest": prompts.find(recipe, "second").digest,
        "system": None, "user": "Phrase : {{ tokens | join(' ') }}", "answer": "Classe :", "max_new_tokens": 4,
    }
    # A file of the repository is written from its root
    assert prompts.find(REPO / "recipes" / "cas" / "yaml" / "cls.yaml").described()["file"] == "recipes/cas/prompts/cls.yaml"


def test_template_is_given_what_the_task_gives_to_read(recipe):
    """The columns of `Task.inputs`, and the names of the classes: not the column that has what the model should predict."""
    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text", "tokens": "words"})
    example = {"id": "7", "text": "Le patient tousse.", "tokens": ["Le", "patient", "tousse", "."], "label": 1}
    values = prompts.values_of(task, example, ["negation", "neutral"])
    assert values == {"text": "Le patient tousse.", "tokens": ["Le", "patient", "tousse", "."], "labels": ["negation", "neutral"]}
    first, second = prompts.find(recipe), prompts.find(recipe, "second")
    assert prompts.rendered(first, prompts.compiled(first), values) == "Le patient tousse.\nRéponds par une classe : negation, neutral."
    assert prompts.rendered(second, prompts.compiled(second), values) == "Phrase : Le patient tousse ."
    # A task without classes gives none
    assert prompts.values_of(task, example, None)["labels"] == []


def test_template_that_names_what_it_is_not_given_is_said(recipe, tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text("leak:\n  user: '{{ text }} ({{ label }})'\n", encoding="utf-8")
    prompt = prompts.find(recipe, str(other))
    with pytest.raises(prompts.PromptError) as error:
        prompts.rendered(prompt, prompts.compiled(prompt), {"text": "Le patient tousse.", "labels": ["negation"]})
    assert str(error.value) == (
        f"{other}, prompt `leak`: 'label' is undefined. The template is given `text`, `labels`: "
        "the columns that the task gives to read, and the names of its classes.")


def test_template_changes_nothing_of_what_it_is_given(recipe, tmp_path):
    """A template is read in a sandbox: it cannot change the values of an example."""
    other = tmp_path / "other.yaml"
    other.write_text("changes:\n  user: '{{ labels.append(1) }}'\n", encoding="utf-8")
    prompt = prompts.find(recipe, str(other))
    labels = ["negation"]
    with pytest.raises(prompts.PromptError):
        prompts.rendered(prompt, prompts.compiled(prompt), {"labels": labels})
    assert labels == ["negation"]


def test_blocks_of_a_template_leave_no_empty_line(recipe, tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text("with_blocks:\n  user: |-\n    {% if case %}\n    {{ case }}\n\n    {% endif %}\n    {{ text }}\n    {% for label in labels %}\n    - {{ label }}\n    {% endfor %}\n", encoding="utf-8")
    prompt = prompts.find(recipe, str(other))
    template = prompts.compiled(prompt)
    assert prompts.rendered(prompt, template, {"case": "Un cas.", "text": "Une question ?", "labels": ["a", "b"]}) == "Un cas.\n\nUne question ?\n- a\n- b"
    assert prompts.rendered(prompt, template, {"case": "", "text": "Une question ?", "labels": []}) == "Une question ?"


# ---------------------------------------------------------------------------------------------
# The prompts of the tasks of the benchmark
# ---------------------------------------------------------------------------------------------

def test_tasks_that_have_prompts():
    """Every task of the benchmark is one that a decoder answers: each has prompts, in a file that has the name of its YAML file."""
    assert WITH_PROMPTS == ALL_TASKS and len(ALL_TASKS) == 34
    files = sorted(str(path.relative_to(REPO / "recipes")) for path in (REPO / "recipes").glob("*/prompts/*"))
    assert files == sorted({f"{task.recipe}/prompts/{task.config_path.name}" for task in ALL_TASKS}) and len(files) == 30


@pytest.mark.parametrize("task", ALL_TASKS, ids=lambda task: task.name)
def test_task_has_prompts_when_a_decoder_answers_it(task):
    """A task names what a decoder does for it when it has prompts, and has prompts when it names it: a module that reads an answer."""
    defined = task_of(task.name)
    assert (defined.decoder is not None) == (task in WITH_PROMPTS)
    if defined.decoder is None:
        with pytest.raises(NotImplementedError) as error:
            decoders.of(defined)
        assert str(error.value) == f"{type(defined).__name__} does not name what a decoder does for it: `decoder`, a module of `drbenchmark.model.decoders`"
        return
    assert defined.decoder in KINDS
    module = decoders.of(defined)
    assert module.__name__ == f"drbenchmark.model.decoders.{defined.decoder}" and callable(module.read) and isinstance(module.REFERENCE, str)
    # The questions whose answers have letters are answered by their letters, and the tasks of the other kinds by what an encoder predicts for them:
    # the name of a class, the names of several classes, a score, or a label for each word
    expected = "multiple_choice" if isinstance(defined, questions.Task) else defined.encoder
    assert defined.decoder == expected
    assert (defined.decoder == "token_classification") == defined.word_labels == (task.kind in ("ner", "pos"))
    assert (defined.decoder == "regression") == (task.kind == "regr") and (defined.label_names(synthetic.dataset_of(task.recipe, task.subset)) is None) == (task.kind == "regr")


@pytest.mark.parametrize("task", WITH_PROMPTS, ids=lambda task: task.name)
def test_prompts_of_a_task_are_filled_with_its_examples(task):
    """Each prompt of a task of the benchmark is a template that an example of its corpus fills, with every column that the task gives to read."""
    defined = task_of(task.name)
    dataset = synthetic.dataset_of(task.recipe, task.subset)
    labels = defined.label_names(dataset)
    found = prompts.read(prompts.file_of(task.config_path))
    assert list(found)[0] == "default" and prompts.find(task.config_path) == found["default"]
    for prompt in found.values():
        assert prompt.system and prompt.answer == "Réponse :" and prompt.max_new_tokens == 32 and (prompt.reference is None) == (task.name != "diamed-cls")
        template = prompts.compiled(prompt)
        for example in dataset["test"]:
            asked = prompts.rendered(prompt, template, prompts.values_of(defined, example, labels))
            # Every text that the task gives to read is in what the model is asked, and no line of the template is left as it is written
            for column, kind in defined.inputs.items():
                parts = example[column] if kind == "words" else example[column].split("|")
                assert all(part.strip() in asked for part in parts), (prompt.name, column)
            assert "{{" not in asked and "{%" not in asked and "\n\n\n" not in asked
            if defined.word_labels:
                # The words of a sentence are given one on each line, in their order, as the model is asked to write them
                assert "\n".join(example["tokens"]) in asked


@pytest.mark.parametrize("task", [task for task in ALL_TASKS if task.kind in ("ner", "pos") or task.name in ("morfitt-cls", "deft2021-cls", "cas-cls", "essai-cls", "pxcorpus-cls")],
                         ids=lambda task: task.name)
def test_prompts_name_the_labels_that_the_model_writes(task):
    """The labels of words, and the classes of a corpus, are names that a model cannot guess: its prompt gives each of them, as the corpus writes it."""
    defined = task_of(task.name)
    dataset = synthetic.dataset_of(task.recipe, task.subset)
    labels = defined.label_names(dataset)
    for prompt in prompts.read(prompts.file_of(task.config_path)).values():
        asked = prompts.rendered(prompt, prompts.compiled(prompt), prompts.values_of(defined, dataset["test"][0], labels))
        assert labels and all(label in asked for label in labels), prompt.name


# ---------------------------------------------------------------------------------------------
# The answer of a model, read as a prediction
# ---------------------------------------------------------------------------------------------

QUESTION = questions.Task(dataset="Some/Dataset", build_text=None, inputs={"question": "text"}, labels=questions.LETTERS)


@pytest.mark.parametrize("answer, letters", [
    ("B", "b"),
    ("b", "b"),
    (" B.", "b"),
    ("**B**", "b"),
    ("(B)", "b"),
    ("A, C", "ac"),
    ("C, A", "ac"),
    ("A et C", "ac"),
    ("a et c", "ac"),
    ("A, C et E.", "ace"),
    ("ACE", "ace"),
    ("ace", "ace"),
    ("A A A A", "a"),
    ("AAAAAAAA", "a"),
    ("A ou B", "ab"),
    ("A and D", "ad"),
    ("Réponse : B", "b"),
    ("Réponses : A, C et E", "ace"),
    ("Les bonnes réponses sont : a, c", "ac"),
    ("Réponse :\nB", "b"),
    ("B. Parce que le patient a une fièvre.", "b"),
    ("B, D. La réponse A est fausse.", "bd"),
    ("A et C sont justes", "ac"),
    ("La bonne réponse est B.", "b"),
    ("Les réponses A et D sont justes.", "ad"),
    ("La réponse est la B, car la A est fausse.", "ab"),
    ("a) et c)", "ac"),
    ("a) L'aspirine", "a"),
    ("- A\n- C", "ac"),
    ("A\nC\nE", "ace"),
    ("B\n\nExplication : la réponse A est fausse.", "b"),
    ("B\nLa réponse A est fausse.", "b"),
    ("Voici ma réponse.\nB", "b"),
    ("Je ne sais pas.\nA ou C", "ac"),
    # What follows a sentence that names letters is not read, even a letter alone
    ("La bonne réponse est B.\nA", "b"),
    ("B. Parce que.\nC", "b"),
])
def test_letters_of_the_answers_are_read(answer, letters):
    assert multiple_choice.read(QUESTION, answer, questions.LETTERS) == letters


@pytest.mark.parametrize("answer", [
    "", "   \n ", "Je ne sais pas.", "Aucune de ces réponses", "F", "Z et F", "le patient a une fièvre", "de toute façon", "1", "la réponse est b",
    "Réponse : aucune", "abcf",
])
def test_answer_that_names_no_letter_is_not_read(answer):
    assert multiple_choice.read(QUESTION, answer, questions.LETTERS) is None


def test_letters_are_the_ones_of_the_task():
    """A task whose answers have other letters is read with them: a letter of another task is none."""
    three = questions.Task(dataset="Some/Dataset", build_text=None, inputs={"question": "text"}, labels=["a", "b", "c"], letters=["A", "B", "C"])
    assert multiple_choice.read(three, "A, B", three.labels) == "ab"
    assert multiple_choice.read(three, "D", three.labels) is None and multiple_choice.read(three, "A, D", three.labels) == "a"
    assert multiple_choice.read(three, "La réponse D est fausse, la B est juste.", three.labels) == "b"


CLASSES = ["negation_speculation", "negation", "neutral", "speculation"]
CHAPTERS = ["A00-B99  Certain infectious and parasitic diseases", "C00-D49  Neoplasms", "G00-G99  Diseases of the nervous system"]
SPECIALTIES = ["CHIR ORTHO ET TRAUMATO", "CHIR.CARDIO-VASC.", "CHIRURGIE VISCERALE", "MEDECINE GERIATRIQUE", "MEDECINE INTERNE", "GYNECOLOGIE"]
SENTENCE = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})


@pytest.mark.parametrize("answer, labels, name", [
    ("negation", CLASSES, "negation"),
    ("Negation", CLASSES, "negation"),
    (" NEGATION.\n", CLASSES, "negation"),
    ("`negation`", CLASSES, "negation"),
    ("**neutral**", CLASSES, "neutral"),
    ("« speculation »", CLASSES, "speculation"),
    ("negation_speculation", CLASSES, "negation_speculation"),
    ("Classe : negation_speculation", CLASSES, "negation_speculation"),
    ("La phrase est une négation : negation.", CLASSES, "negation"),
    ("Réponse : neutral", CLASSES, "neutral"),
    ("neutral\n\nLa phrase n'a ni negation ni speculation.", CLASSES, "neutral"),
    ("La classe est :\nspeculation", CLASSES, "speculation"),
    ("2", ["1", "2", "3"], "2"),
    ("2.", ["1", "2", "3"], "2"),
    ("Phrase 3", ["1", "2", "3"], "3"),
    ("12", [str(number) for number in range(39)], "12"),
    ("Le candidat 12.", [str(number) for number in range(39)], "12"),
    ("A00-B99  Certain infectious and parasitic diseases", CHAPTERS, CHAPTERS[0]),
    ("a00-b99 certain infectious and parasitic diseases", CHAPTERS, CHAPTERS[0]),
    ("A00-B99", CHAPTERS, CHAPTERS[0]),
    ("A00", CHAPTERS, CHAPTERS[0]),
    ("C00-D49.", CHAPTERS, CHAPTERS[1]),
    ("G00-G99 Diseases", CHAPTERS, CHAPTERS[2]),
    ("Neoplasms", ["Neoplasms", "Diseases of the eye"], "Neoplasms"),
    ("CHIR.CARDIO-VASC.", SPECIALTIES, "CHIR.CARDIO-VASC."),
    ("chir.cardio-vasc", SPECIALTIES, "CHIR.CARDIO-VASC."),
    ("Médecine gériatrique", SPECIALTIES, "MEDECINE GERIATRIQUE"),
    ("Spécialité : gynécologie.", SPECIALTIES, "GYNECOLOGIE"),
    ("MEDECINE  INTERNE", SPECIALTIES, "MEDECINE INTERNE"),
    ("CHIRURGIE", SPECIALTIES, "CHIRURGIE VISCERALE"),
])
def test_name_of_a_class_is_read(answer, labels, name):
    assert sequence_classification.read(SENTENCE, answer, labels) == name


@pytest.mark.parametrize("answer, labels", [
    ("", CLASSES),
    ("  \n", CLASSES),
    ("Je ne sais pas.", CLASSES),
    ("négatif", CLASSES),
    # Several classes
    ("negation, speculation", CLASSES),
    ("negation ou neutral", CLASSES),
    ("Ni negation ni speculation.", CLASSES),
    ("1 ou 2", ["1", "2", "3"]),
    # Inside a word, or a number
    ("12", ["1", "2", "3"]),
    ("neutralité", CLASSES),
    # The beginning of the names of several classes, or what is not the end of a word
    ("MEDECINE", SPECIALTIES),
    ("CHIR", SPECIALTIES),
    ("C", CHAPTERS),
    ("A0", CHAPTERS),
])
def test_answer_that_names_no_class_or_several_is_not_read(answer, labels):
    assert sequence_classification.read(SENTENCE, answer, labels) is None


def test_class_that_is_named_in_the_name_of_another_one_is_not_this_one():
    """`chirurgie` in `chirurgie vasculaire` is not a second class: the longest name that is written is the class."""
    labels = ["chirurgie", "chirurgie vasculaire", "médecine"]
    assert sequence_classification.read(SENTENCE, "La spécialité est chirurgie vasculaire.", labels) == "chirurgie vasculaire"
    assert sequence_classification.read(SENTENCE, "chirurgie", labels) == "chirurgie"
    assert sequence_classification.read(SENTENCE, "chirurgie vasculaire, puis chirurgie", labels) is None


def test_classes_that_have_the_same_name_without_their_case_are_not_read():
    """Two classes that only their case or their accents tell apart: an answer does not say which one it names."""
    assert sequence_classification.read(SENTENCE, "Aigu", ["aigu", "AIGU", "chronique"]) is None
    assert sequence_classification.read(SENTENCE, "chronique", ["aigu", "AIGU", "chronique"]) == "chronique"


SPECIALITIES = ["microbiology", "etiology", "virology", "physiology"]
ABSTRACT = several_classes.Task(dataset="Some/Dataset", text_column="abstract")


@pytest.mark.parametrize("answer, labels, names", [
    ("virology", SPECIALITIES, ["virology"]),
    ("virology, microbiology", SPECIALITIES, ["virology", "microbiology"]),
    ("Virology et Microbiology.", SPECIALITIES, ["virology", "microbiology"]),
    ("- virology\n- etiology", SPECIALITIES, ["virology", "etiology"]),
    ("Spécialités : physiology, virology", SPECIALITIES, ["physiology", "virology"]),
    ("microbiology, virology, microbiology", SPECIALITIES, ["microbiology", "virology"]),
    # What follows an empty line is an explanation
    ("virology, physiology\n\nCe n'est pas de la microbiology.", SPECIALITIES, ["virology", "physiology"]),
    ("Les spécialités sont :\n\nvirology", SPECIALITIES, ["virology"]),
    ("génétique, IMMUNITAIRE", ["immunitaire", "genetique", "peau"], ["genetique", "immunitaire"]),
    ("chirurgie vasculaire", ["chirurgie", "chirurgie vasculaire"], ["chirurgie vasculaire"]),
    ("chirurgie vasculaire, chirurgie", ["chirurgie", "chirurgie vasculaire"], ["chirurgie vasculaire", "chirurgie"]),
])
def test_names_of_several_classes_are_read(answer, labels, names):
    assert multi_label_classification.read(ABSTRACT, answer, labels) == names


@pytest.mark.parametrize("answer", ["", "  \n", "aucune", "Je ne sais pas.", "virologie", "microbiologyst"])
def test_answer_that_names_no_class_of_several_is_not_read(answer):
    assert multi_label_classification.read(ABSTRACT, answer, SPECIALITIES) is None


def test_classes_of_an_example_are_written_as_a_run_of_an_encoder_writes_them():
    """In the results of a run: 0 or 1 for each class of the task. An example that has no prediction has none."""
    assert decoders.in_results(ABSTRACT, ["virology", "microbiology"], SPECIALITIES) == [1.0, 0.0, 1.0, 0.0]
    assert decoders.in_results(ABSTRACT, [], SPECIALITIES) == [0.0] * 4 and decoders.in_results(ABSTRACT, None, SPECIALITIES) is None
    # The other kinds write what a person reads: letters, the name of a class, a score, the labels of words
    assert decoders.in_results(QUESTION, "ab", questions.LETTERS) == "ab" and decoders.in_results(SENTENCE, "neutral", CLASSES) == "neutral"
    assert decoders.in_results(PAIR, 3.5, None) == 3.5 and decoders.in_results(WORDS, ["O", "B-DISO"], TAGS) == ["O", "B-DISO"]
    assert decoders.in_results(PAIR, None, None) is None


PAIR = similarity.Task(dataset="Some/Dataset", text_columns=("text_1", "text_2"), label_column="label")


@pytest.mark.parametrize("answer, score", [
    ("3", 3.0),
    (" 3 \n", 3.0),
    ("3.5", 3.5),
    ("3,5", 3.5),
    ("0", 0.0),
    ("5", 5.0),
    ("1.25", 1.25),
    ("Note : 4", 4.0),
    ("**4**", 4.0),
    ("4/5", 4.0),
    ("3,5 / 5", 3.5),
    ("4 sur 5", 4.0),
    ("La note est 2.", 2.0),
    ("Je ne sais pas.\n3", 3.0),
    ("3\n\nLa phrase 1 parle d'un calcul, la phrase 2 aussi.", 3.0),
])
def test_score_is_read(answer, score):
    assert regression.read(PAIR, answer, None) == score


@pytest.mark.parametrize("answer", [
    "", "aucune idée", "élevée", "6", "-1", "10/10", "5.5", "v2",
    # Several numbers on the line: which one is the score?
    "entre 2 et 3", "Phrase 1 et phrase 2 : 4", "3 ou 4",
])
def test_answer_that_gives_no_score_is_not_read(answer):
    assert regression.read(PAIR, answer, None) is None


def test_score_of_an_example_is_written_with_a_few_digits_and_read_as_its_score(recipe):
    """The scores of a corpus have 32 bits: 3.6 is the score that is written 3.5999999046325684, and the model is shown `3.6`."""
    prompt = prompts.find(recipe)
    template = prompts.compiled(prompt, "reference", regression.REFERENCE)
    for reference, written in ((3.0, "3"), (0.0, "0"), (1.25, "1.25"), (3.5999999046325684, "3.6"), (2.4000000953674316, "2.4"), (5.0, "5")):
        answer = prompts.rendered(prompt, template, {"reference": reference})
        assert answer == written
        assert decoders.same(PAIR, regression.read(PAIR, answer, None), reference)
    assert not decoders.same(PAIR, 3.5, 3.0) and not decoders.same(PAIR, None, 3.0)
    # The other kinds: a prediction is what should be predicted, or it is not
    assert decoders.same(SENTENCE, "neutral", "neutral") and not decoders.same(SENTENCE, None, "neutral") and not decoders.same(QUESTION, "a", "ab")


WORDS = word_labels.Task(dataset="Some/Dataset")
TAGS = ["O", "B-DISO", "I-DISO", "B-DET:ART", "B_scope_neg"]
SENTENCE_OF_WORDS = {"id": "1", "tokens": ["Le", "patient", "présente", "une", "douleur", "thoracique", "."]}
EXPECTED = ["O", "O", "O", "O", "B-DISO", "I-DISO", "O"]


@pytest.mark.parametrize("answer", [
    "Le O\npatient O\nprésente O\nune O\ndouleur B-DISO\nthoracique I-DISO\n. O",
    "Le\tO\npatient\tO\nprésente\tO\nune\tO\ndouleur\tB-DISO\nthoracique\tI-DISO\n.\tO\n",
    "Le | O\npatient | O\nprésente | O\nune | O\ndouleur | B-DISO\nthoracique | I-DISO\n. | O",
    "Le : O\npatient : O\nprésente : O\nune : O\ndouleur : B-DISO\nthoracique : I-DISO\n. : O",
    "Le/O\npatient/O\nprésente/O\nune/O\ndouleur/B-DISO\nthoracique/I-DISO\n./O",
    "Le -> O\npatient -> O\nprésente -> O\nune -> O\ndouleur -> B-DISO\nthoracique -> I-DISO\n. -> O",
    "le o\npatient o\nprésente o\nune o\ndouleur b-diso\nthoracique i-diso\n. o",
    # What is not a word with its label is not a line of the answer
    "Voici les étiquettes :\n\nLe O\npatient O\nprésente O\nune O\ndouleur B-DISO\nthoracique I-DISO\n. O\n\nJ'espère que cela convient.",
    "```\nLe O\npatient O\nprésente O\nune O\ndouleur B-DISO\nthoracique I-DISO\n. O\n```",
    # Lines that are numbered, or the items of a list, and words without their accents or in another case
    "1. Le O\n2. patient O\n3. presente O\n4. une O\n5. douleur B-DISO\n6. thoracique I-DISO\n7. . O",
    "- LE O\n- PATIENT O\n- PRÉSENTE O\n- UNE O\n- DOULEUR B-DISO\n- THORACIQUE I-DISO\n- . O",
    # Fewer lines: the words that the answer has are the ones of the sentence, in their order
    "douleur B-DISO\nthoracique I-DISO",
    "Le O\npatient O\ndouleur B-DISO\nthoracique I-DISO\n. O",
    # A label that is none of the task: the word is outside of everything
    "Le DET\npatient O\nprésente VERBE\nune O\ndouleur B-DISO\nthoracique I-DISO\n. O",
])
def test_labels_of_the_words_are_read(answer):
    assert token_classification.read(WORDS, answer, TAGS, SENTENCE_OF_WORDS) == EXPECTED


def test_labels_are_the_ones_of_the_words_that_the_answer_has():
    """A word that the model repeats, or adds, does not shift the labels of the other ones: the words of the answer are matched with the ones of the sentence."""
    answer = "Le O\npatient O\npatient O\nprésente O\nune B-DET:ART\ndouleur B-DISO\nthoracique I-DISO\naiguë I-DISO\n. O"
    assert token_classification.read(WORDS, answer, TAGS, SENTENCE_OF_WORDS) == ["O", "O", "O", "B-DET:ART", "B-DISO", "I-DISO", "O"]
    # A line that has two words of the sentence is the line of none of them: the labels of the next words are still their own
    merged = "Le patient O\nprésente O\nune O\ndouleur B-DISO\nthoracique I-DISO\n. O\nfin O"
    assert len(merged.splitlines()) == len(SENTENCE_OF_WORDS["tokens"])
    assert token_classification.read(WORDS, merged, TAGS, SENTENCE_OF_WORDS) == EXPECTED
    assert token_classification.read(WORDS, "Le patient B-DISO\nprésente I-DISO\n. O", TAGS, {"tokens": ["Le", "patient", "présente"]}) == ["O", "O", "I-DISO"]
    # A word of the sentence that is a number or a dash keeps its line
    assert token_classification.read(WORDS, "- O\n1. B-DISO\n2 I-DISO", TAGS, {"tokens": ["-", "1.", "2"]}) == ["O", "B-DISO", "I-DISO"]
    # A label that has a colon, or an underscore, is read whole
    assert token_classification.read(WORDS, "une B-DET:ART\ndouleur B_scope_neg", TAGS, SENTENCE_OF_WORDS) == ["O", "O", "O", "B-DET:ART", "B_scope_neg", "O", "O"]
    assert token_classification.lines_of("une : B-DET:ART\ndouleur/B-DISO\nmg/ml/O\nrien\nA B C O", TAGS) == [("une", "B-DET:ART"), ("douleur", "B-DISO"), ("mg/ml", "O"), ("A B C", "O")]


@pytest.mark.parametrize("answer", ["", "aucune entité", "Le patient présente une douleur thoracique .", "fièvre B-DISO\ntoux B-DISO", "douleur B-XXX"])
def test_answer_that_labels_no_word_of_the_sentence_is_not_read(answer):
    assert token_classification.read(WORDS, answer, TAGS, SENTENCE_OF_WORDS) is None


def test_words_of_an_example_are_written_with_their_labels(recipe):
    """One word on each line, then its label: what the model is asked to write. The answer of a sentence may have many tokens, and the model is given them."""
    prompt = prompts.find(recipe)
    template = prompts.compiled(prompt, "reference", token_classification.REFERENCE)
    given = decoders.values(WORDS, SENTENCE_OF_WORDS, EXPECTED)
    assert given == {"words": list(zip(SENTENCE_OF_WORDS["tokens"], EXPECTED))}
    answer = prompts.rendered(prompt, template, {"reference": EXPECTED, **given})
    assert answer == "Le O\npatient O\nprésente O\nune O\ndouleur B-DISO\nthoracique I-DISO\n. O"
    assert token_classification.read(WORDS, answer, TAGS, SENTENCE_OF_WORDS) == EXPECTED
    # The other kinds give nothing more to the template of an answer, and their answers have the number of tokens of the prompt
    assert decoders.values(SENTENCE, {"text": "Pas de fièvre."}, "negation") == {} and decoders.values(QUESTION, {"question": "?"}, "ab") == {}
    assert decoders.max_new_tokens(WORDS, prompt, SENTENCE_OF_WORDS) == 12 * 7 and token_classification.TOKENS_OF_A_WORD == 12
    assert decoders.max_new_tokens(WORDS, prompt, {"tokens": ["Bonjour", "."]}) == 32 == prompt.max_new_tokens
    assert decoders.max_new_tokens(SENTENCE, prompt, {"text": "Pas de fièvre."}) == 32 and decoders.max_new_tokens(PAIR, prompts.find(recipe, "second"), {}) == 4


# ---------------------------------------------------------------------------------------------
# What a model is given, and what is kept of what it writes
# ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def generation():
    """The module that loads a decoder: it loads the libraries that train."""
    from drbenchmark.model.decoders import generation

    return generation


@pytest.fixture(scope="module")
def tokenizers(tmp_path_factory):
    """The tokenizers of three small decoders: with a chat template, with one that knows no first message, and without one."""
    import conftest
    from transformers import AutoTokenizer

    loaded = {}
    for name, template in (("chat", conftest.CHAT_TEMPLATE), ("without_system", conftest.CHAT_TEMPLATE_WITHOUT_SYSTEM), ("text", None)):
        path = tmp_path_factory.mktemp(name)
        conftest.build_tiny_decoder(path, chat_template=template)
        loaded[name] = AutoTokenizer.from_pretrained(path)
    return loaded


def test_text_of_a_model_that_has_a_chat_template(generation, tokenizers):
    """The template of the tokenizer writes what the model reads, and begins the text: the tokenizer adds nothing more."""
    assert generation.text_of(tokenizers["chat"], "Une question ?", "Tu es un assistant.", "Réponse :") == (
        "<s><|system|>\nTu es un assistant.\n<|user|>\nUne question ?\n<|assistant|>\n", False)
    assert generation.text_of(tokenizers["chat"], "Une question ?", None, "Réponse :") == ("<s><|user|>\nUne question ?\n<|assistant|>\n", False)


def test_text_of_a_model_whose_template_knows_no_first_message(generation, tokenizers):
    """What the model is told first is then written before what it is asked."""
    assert generation.text_of(tokenizers["without_system"], "Une question ?", "Tu es un assistant.", "Réponse :") == (
        "<s><|user|>\nTu es un assistant.\n\nUne question ?\n<|assistant|>\n", False)
    assert generation.text_of(tokenizers["without_system"], "Une question ?") == ("<s><|user|>\nUne question ?\n<|assistant|>\n", False)


SHOWN = [("Première question ?", "A"), ("Deuxième question ?", "B, C")]


def test_examples_are_earlier_turns_of_a_conversation(generation, tokenizers):
    """A model that has a chat template reads each example as what it was asked, then what it answered, before what it is asked."""
    assert generation.text_of(tokenizers["chat"], "Une question ?", "Tu es un assistant.", "Réponse :", SHOWN) == (
        "<s><|system|>\nTu es un assistant.\n<|user|>\nPremière question ?\n<|assistant|>\nA\n<|user|>\nDeuxième question ?\n<|assistant|>\nB, C\n"
        "<|user|>\nUne question ?\n<|assistant|>\n", False)
    assert generation.text_of(tokenizers["chat"], "Une question ?", None, "", SHOWN[:1]) == (
        "<s><|user|>\nPremière question ?\n<|assistant|>\nA\n<|user|>\nUne question ?\n<|assistant|>\n", False)
    # A template that knows no first message: what the model is told first is written before the first example
    assert generation.text_of(tokenizers["without_system"], "Une question ?", "Tu es un assistant.", "Réponse :", SHOWN) == (
        "<s><|user|>\nTu es un assistant.\n\nPremière question ?\n<|assistant|>\nA\n<|user|>\nDeuxième question ?\n<|assistant|>\nB, C\n"
        "<|user|>\nUne question ?\n<|assistant|>\n", False)


def test_examples_are_written_with_their_answers_in_a_text(generation, tokenizers):
    """A model that continues a text reads each example with its answer after what begins an answer, then what it is asked, which ends with what begins an answer."""
    assert generation.text_of(tokenizers["text"], "Une question ?", "Tu es un assistant.", "Réponse :", SHOWN) == (
        "Tu es un assistant.\n\nPremière question ?\nRéponse : A\n\nDeuxième question ?\nRéponse : B, C\n\nUne question ?\nRéponse :", True)
    assert generation.text_of(tokenizers["text"], "Une question ?", None, "Réponse :", SHOWN[:1]) == ("Première question ?\nRéponse : A\n\nUne question ?\nRéponse :", True)
    # A prompt that begins an answer with nothing: the answer of an example is on the next line
    assert generation.text_of(tokenizers["text"], "Une question ?", None, "", SHOWN[:1]) == ("Première question ?\nA\n\nUne question ?", True)


def test_text_of_a_model_that_continues_a_text(generation, tokenizers):
    """Without a chat template, the text ends with what begins an answer, and the tokenizer begins it."""
    assert generation.text_of(tokenizers["text"], "Une question ?", "Tu es un assistant.", "Réponse :") == ("Tu es un assistant.\n\nUne question ?\nRéponse :", True)
    assert generation.text_of(tokenizers["text"], "Une question ?", None, "Réponse :") == ("Une question ?\nRéponse :", True)
    assert generation.text_of(tokenizers["text"], "Une question ?", None, "") == ("Une question ?", True)
    encoded = tokenizers["text"]("Une question ?", add_special_tokens=True)["input_ids"]
    assert encoded[0] == tokenizers["text"].bos_token_id and tokenizers["text"].eos_token_id not in encoded


@pytest.mark.parametrize("answer, kept", [
    ("B", "B"),
    ("  B \n", "B"),
    ("<think>\nLa réponse A est fausse.\n</think>\n\nB", "B"),
    ("<think>La A ?</think>B<think>ou la C</think>", "B"),
    ("<think>\nLa réponse A est", ""),
])
def test_thoughts_of_a_model_are_not_its_answer(generation, answer, kept):
    assert generation.without_thoughts(answer) == kept


class Writer:
    """What stands for a model: it keeps what it is given, and generates the tokens that it is created with after it."""

    def __init__(self, written, **config):
        from types import SimpleNamespace

        self.written, self.device, self.config, self.given = list(written), "cpu", SimpleNamespace(**config), []

    def generate(self, input_ids, **options):
        import torch

        self.given.append((input_ids[0].tolist(), options))
        return torch.cat([input_ids, torch.tensor([self.written])], dim=1)


def test_answer_of_a_model_is_what_it_generates_after_the_text(generation, tokenizers):
    """The model is given the text once, as the tokenizer splits it, and its answer is what it wrote after it: without the text, and without the token that ends it."""
    tokenizer = tokenizers["chat"]
    letter, end = tokenizer.convert_tokens_to_ids("B"), tokenizer.eos_token_id
    space, mark = (tokenizer.convert_tokens_to_ids(token) for token in ("Ġ", "?"))
    model = Writer([letter, space, mark, end], n_positions=1024)
    text, begins = generation.text_of(tokenizer, "Une question ?", "Tu es un assistant.")
    # As the model wrote it, with the space that is before a punctuation mark
    assert generation.answer_to(model, tokenizer, text, begins, 8) == "B ?"
    [(read, options)] = model.given
    # What begins a text is written once: by the template, or by the tokenizer for a model that continues a text
    assert read.count(tokenizer.bos_token_id) == 1 and read[0] == tokenizer.bos_token_id and tokenizer.decode(read, clean_up_tokenization_spaces=False) == text
    # The token of the highest score at each step, and nothing that a model says of how its tokens are drawn
    assert {name: options[name] for name in ("max_new_tokens", "do_sample", "num_beams", "temperature", "top_p", "top_k", "pad_token_id")} == {
        "max_new_tokens": 8, "do_sample": False, "num_beams": 1, "temperature": None, "top_p": None, "top_k": None, "pad_token_id": tokenizer.pad_token_id}
    assert set(options) - {"max_new_tokens", "do_sample", "num_beams", "temperature", "top_p", "top_k", "pad_token_id"} == {"attention_mask"}

    text, begins = generation.text_of(tokenizers["text"], "Une question ?", None, "Réponse :")
    assert generation.answer_to(model, tokenizers["text"], text, begins, 8) == "B ?"
    read = model.given[-1][0]
    assert read.count(tokenizer.bos_token_id) == 1 and read[0] == tokenizer.bos_token_id
    assert tokenizers["text"].decode(read, skip_special_tokens=True, clean_up_tokenization_spaces=False) == text


# A chat template that knows whether its model may think, as the one of Qwen3: a model that is asked for its answer alone reads thoughts that are already ended
ENDS_THE_THOUGHTS = "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}"
# And one that begins the thoughts of its model itself, when the model may think
BEGINS_THE_THOUGHTS = "{% if enable_thinking %}<think>\n{% endif %}"


def with_template(tokenizers, more):
    """The tokenizer of the small decoder, with what a chat template adds after what begins an answer."""
    import copy

    import conftest

    tokenizer = copy.deepcopy(tokenizers["chat"])
    tokenizer.chat_template = conftest.CHAT_TEMPLATE + more
    return tokenizer


class Thinker:
    """What stands for a model that writes its tokens one after the other, as the library generates them.

    The tokens of its thoughts, then the ones of its answer, then the token that ends a text. It stops
    at the number of tokens that it is given, and when it is told to. Once the thoughts of what it reads
    are ended, by itself or for it, it writes its answer.
    """

    def __init__(self, tokenizer, thoughts, answer, **config):
        from types import SimpleNamespace

        self.tokenizer, self.device, self.config, self.given, self.read = tokenizer, "cpu", SimpleNamespace(**config), [], None
        self.thoughts = tokenizer(thoughts, add_special_tokens=False)["input_ids"]
        self.answer = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    def generate(self, input_ids, max_new_tokens, stopping_criteria=None, **options):
        import torch

        if self.read is None:
            self.read = input_ids.shape[1]
        self.given.append((input_ids.shape[1], max_new_tokens, stopping_criteria is not None, options))
        # Every token that the model reads is one that it is told to read: the ones of its thoughts and of what ends them too
        assert options["attention_mask"].shape == input_ids.shape and bool(options["attention_mask"].all())
        ended = "</think>" in self.tokenizer.decode(input_ids[0, self.read:], skip_special_tokens=False)
        for step in range(max_new_tokens):
            position = input_ids.shape[1] - self.read
            written = self.answer[step:] if ended else (self.thoughts + self.answer)[position:]
            token = written[0] if written else self.tokenizer.eos_token_id
            input_ids = torch.cat([input_ids, torch.tensor([[token]])], dim=1)
            if token == self.tokenizer.eos_token_id or (stopping_criteria is not None and bool(stopping_criteria(input_ids, None).any())):
                break
        return input_ids


GREEDY = {"do_sample": False, "num_beams": 1, "temperature": None, "top_p": None, "top_k": None}


def test_template_is_told_whether_the_model_may_think(generation, tokenizers):
    """A model is asked for its answer alone, unless the run gives it tokens to think with: its chat template is told which, and one that knows nothing of thoughts writes the same text."""
    knows = with_template(tokenizers, ENDS_THE_THOUGHTS)
    asked = "<s><|user|>\nUne question ?\n<|assistant|>\n"
    assert generation.text_of(knows, "Une question ?") == generation.text_of(knows, "Une question ?", thinking=False) == (asked + "<think>\n\n</think>\n\n", False)
    assert generation.text_of(knows, "Une question ?", thinking=True) == (asked, False)
    assert generation.text_of(with_template(tokenizers, BEGINS_THE_THOUGHTS), "Une question ?", thinking=True) == (asked + "<think>\n", False)
    assert generation.text_of(with_template(tokenizers, BEGINS_THE_THOUGHTS), "Une question ?") == (asked, False)
    for name in ("chat", "without_system", "text"):
        assert generation.text_of(tokenizers[name], "Une question ?", "Tu es un assistant.", "Réponse :", SHOWN, thinking=True) == generation.text_of(
            tokenizers[name], "Une question ?", "Tu es un assistant.", "Réponse :", SHOWN)
    # The examples that are shown, and what the model is told first, are written as for a model that does not think
    assert generation.text_of(knows, "Une question ?", "Tu es un assistant.", "", SHOWN[:1], thinking=True) == (
        "<s><|system|>\nTu es un assistant.\n<|user|>\nPremière question ?\n<|assistant|>\nA\n<|user|>\nUne question ?\n<|assistant|>\n", False)
    # What a model is taught to write is its answer, without thoughts: the text that it continues is the one of a model that is not asked to think
    assert generation.conversation(knows, [{"role": "user", "content": "Une question ?"}]) == asked + "<think>\n\n</think>\n\n"
    assert generation.conversation(knows, [{"role": "user", "content": "Une question ?"}], thinking=512) == asked
    # The thoughts that a text begins and does not end are the ones that its model continues
    assert generation.opens_thoughts(asked + "<think>\n") and not generation.opens_thoughts(asked + "<think>\n\n</think>\n\n") and not generation.opens_thoughts(asked)
    assert generation.opens_thoughts("<think>a</think>b<think>") and (generation.OPENED, generation.CLOSED) == ("<think>", "</think>")
    # The mark is the end of the text: one that is in what the model is asked begins no thought
    assert generation.opens_thoughts(asked + "<think>") and not generation.opens_thoughts("<s><|user|>\nQue veut dire <think> ?\n<|assistant|>\n")
    assert not generation.opens_thoughts("<s><|user|>\n<think>\n<|assistant|>\n") and not generation.opens_thoughts("")


def test_model_that_may_think_writes_its_thoughts_then_its_answer(generation, tokenizers):
    """`--thinking`: the model writes at most its number of tokens, until the mark that ends its thoughts, then its answer, which has its own number of tokens."""
    tokenizer = tokenizers["chat"]
    text, begins = generation.text_of(tokenizer, "Une question ?", "Tu es un assistant.", thinking=True)
    length = len(tokenizer(text, add_special_tokens=begins)["input_ids"])
    thoughts = "<think>La A ?</think>"
    model = Thinker(tokenizer, thoughts, "B ?", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 40) == ("B ?", thoughts, False)
    # It is stopped as soon as it has ended its thoughts, and goes on from what it wrote: the token of the highest score at each step
    written = len(tokenizer(thoughts, add_special_tokens=False)["input_ids"])
    assert [given[:3] for given in model.given] == [(length, 40, True), (length + written, 8, False)]
    for _, _, _, options in model.given:
        assert {name: options[name] for name in GREEDY} == GREEDY and options["pad_token_id"] == tokenizer.pad_token_id and options["attention_mask"].shape[1] in (length, length + written)
    # What a model writes before the mark that ends its thoughts is its thoughts, also when nothing began them
    model = Thinker(tokenizer, "La A ?</think>", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 40) == ("B", "La A ?</think>", False)
    assert [given[:3] for given in model.given] == [(length, 40, True), (length + len("La A ?</think>"), 8, False)]
    # The thoughts that end with the last of their tokens are ended by the model
    model = Thinker(tokenizer, thoughts, "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, written) == ("B", thoughts, False) and len(model.given) == 2

    # Thoughts that the model does not end within its tokens are ended for it: it answers after the mark that ends them
    model = Thinker(tokenizer, "<think>La reponse A est fausse, la C aussi.</think>", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 12) == ("B", "<think>La re", True)
    ending = tokenizer(generation.ENDED_FOR_THE_MODEL, add_special_tokens=False)["input_ids"]
    # It may write the tokens of a mark at least, 16, before it is known whether it thinks
    assert generation.ENDED_FOR_THE_MODEL == "\n</think>\n\n" and [given[:3] for given in model.given] == [(length, 16, True), (length + 12 + len(ending), 8, False)]
    # A model whose thoughts are given fewer tokens than their mark has is stopped once it has begun them: it is not taken for a model that does not think
    model = Thinker(tokenizer, "<think>La reponse A est fausse, la C aussi.</think>", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 3) == ("B", "<think>", True)
    assert [given[:3] for given in model.given] == [(length, 16, True), (length + len("<think>") + len(ending), 8, False)]
    # Also when an answer has fewer tokens than the mark: a tokenizer may write the mark with several of them
    model = Thinker(tokenizer, thoughts, "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 4, 40) == ("B", thoughts, False)
    assert [given[:3] for given in model.given] == [(length, 40, True), (length + written, 4, False)]
    model = Thinker(tokenizer, thoughts, "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 4, 9) == ("B", thoughts[:9], True) and model.given[0][:2] == (length, 16)

    # A model that stops in the middle of its thoughts has no answer: also when it stops with the last token that it was given
    model = Thinker(tokenizer, "<think>La reponse", "", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 40) == ("", "<think>La reponse", False) and len(model.given) == 1
    model = Thinker(tokenizer, "<think>La", "", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 10) == ("", "<think>La", False) and len(model.given) == 1
    # The tokens that end what a model writes are the ones that its configuration names, when it names some: a model may have several
    from types import SimpleNamespace as Configured

    mark = tokenizer.convert_tokens_to_ids("?")
    assert generation.ends_a_text(Configured(), tokenizer) == generation.ends_a_text(Configured(generation_config=Configured(eos_token_id=None)), tokenizer) == {tokenizer.eos_token_id}
    assert generation.ends_a_text(Configured(generation_config=Configured(eos_token_id=[mark, 9])), tokenizer) == {mark, 9}
    assert generation.ends_a_text(Configured(generation_config=Configured(eos_token_id=mark)), tokenizer) == {mark}
    model = Thinker(tokenizer, "<think>La ?", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 11) == ("B", "<think>La ?", True)
    model = Thinker(tokenizer, "<think>La ?", "B", n_positions=1024)
    model.generation_config = Configured(eos_token_id=[tokenizer.eos_token_id, mark])
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 11) == ("", "<think>La ?", False) and len(model.given) == 1


def test_thoughts_that_the_template_begins_are_the_ones_of_the_model(generation, tokenizers):
    """A chat template may begin the thoughts of its model itself: what the model writes first is its thoughts, without the mark that begins them."""
    tokenizer = with_template(tokenizers, BEGINS_THE_THOUGHTS)
    text, begins = generation.text_of(tokenizer, "Une question ?", thinking=True)
    assert text.endswith("<|assistant|>\n<think>\n")
    model = Thinker(tokenizer, "La A ?</think>", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 40) == ("B", "La A ?</think>", False)
    # They are ended for a model that does not end them, which wrote no mark at all
    model = Thinker(tokenizer, "La reponse A est fausse, la C aussi.</think>", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 5) == ("B", "La re", True) and len(model.given) == 2
    # The same model, asked for its answer alone, reads no thought to continue: its first tokens are its answer
    text, begins = generation.text_of(tokenizer, "Une question ?")
    model = Thinker(tokenizer, "", "B", n_positions=1024)
    assert generation.answer_to(model, tokenizer, text, begins, 8) == "B"


def test_model_that_writes_no_thought_answers_as_without_tokens_to_think_with(generation, tokenizers):
    """A model that begins no thought does not think: its answer is its first tokens, as many as the prompt gives to an answer, whatever the number that its thoughts are given."""
    tokenizer = tokenizers["chat"]
    text, begins = generation.text_of(tokenizer, "Une question ?", thinking=True)
    length = len(tokenizer(text, add_special_tokens=begins)["input_ids"])
    model = Thinker(tokenizer, "", "B ?", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 40) == ("B ?", None, False)
    assert [given[:3] for given in model.given] == [(length, 40, True)]

    # An answer that does not end: the tokens of an answer, with more tokens to think with than an answer has, and with fewer
    endless = "A B C D E F G H I J K L M N O P"
    asked_alone = generation.answer_to(Thinker(tokenizer, "", endless, n_positions=1024), tokenizer, text, begins, 8)
    assert asked_alone == "A B C D "
    # It is asked once, as the model that is not given tokens to think with, whatever the tokens of its thoughts: its answer is the first tokens that it
    # wrote, the ones of an answer
    for budget, allowed in ((40, 40), (17, 17), (16, 16), (8, 16), (5, 16), (1, 16)):
        model = Thinker(tokenizer, "", endless, n_positions=1024)
        assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, budget) == (asked_alone, None, False), budget
        assert [given[:3] for given in model.given] == [(length, allowed, True)], budget
    # It is followed for the tokens of an answer when they are more than the ones of a mark, and stopped then: the tokens of its thoughts are not written for nothing
    model = Thinker(tokenizer, "", endless * 3, n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 20, 40) == ((endless * 3)[:20], None, False) and [given[:2] for given in model.given] == [(length, 40)]
    # An answer that ends before it has its tokens is one that the model ended, whatever the tokens of its thoughts
    for budget in (40, 4, 3, 2):
        model = Thinker(tokenizer, "", "B ?", n_positions=1024)
        assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, budget) == ("B ?", None, False) and len(model.given) == 1, budget


def test_thoughts_have_the_tokens_that_a_long_text_leaves_them(generation, tokenizers):
    """A model reads a number of tokens, with the ones that it writes: a text that it reads with its answer has one, and its thoughts have what is left once what ends them and the answer are counted."""
    tokenizer = tokenizers["chat"]
    text, begins = generation.text_of(tokenizer, "Une question ?", thinking=True)
    length = len(tokenizer(text, add_special_tokens=begins)["input_ids"])
    ending = len(tokenizer(generation.ENDED_FOR_THE_MODEL, add_special_tokens=False)["input_ids"])
    long, short = "<think>La reponse A est fausse, la C aussi.</think>", "<think>La A ?</think>"

    def asked(context, thoughts, answer="B", budget=30, tokens=4, text=text, tokenizer=tokenizer):
        """What a model that reads `context` tokens answers, and how it was asked: (answer, thoughts, ended for it), [(tokens that it read, tokens that it may write)]."""
        model = Thinker(tokenizer, thoughts, answer, **context)
        return generation.answer_after_thoughts(model, tokenizer, text, begins, tokens, budget), [given[:2] for given in model.given]

    # The tokens that the run gives, when the text leaves them: the thoughts are ended for the model after 30 tokens, and after 29 when the model reads one token less
    assert asked({"n_positions": length + 30 + ending + 4}, long) == (("B", long[:30], True), [(length, 30), (length + 30 + ending, 4)])
    assert asked({"n_positions": length + 29 + ending + 4}, long) == (("B", long[:29], True), [(length, 29), (length + 29 + ending, 4)])
    # A model that does not say how many tokens it reads has the ones of the run
    assert asked({"hidden_size": 32}, long) == (("B", long[:30], True), [(length, 30), (length + 30 + ending, 4)])
    # Thoughts that the model ends within what is left are its own, also with the last of these tokens: one token less, and they are ended for it
    assert asked({"n_positions": length + len(short) + ending + 4}, short) == (("B", short, False), [(length, len(short)), (length + len(short), 4)])
    assert asked({"n_positions": length + len(short) - 1 + ending + 4}, short)[0] == ("B", short[:-1], True)

    # A text that the model reads with its answer and nothing more. A model that writes no thought answers it as without tokens to think with
    endless = "A B C D E F"
    assert asked({"n_positions": length + 8}, "", endless, tokens=8) == (("A B C D ", None, False), [(length, 8)])
    assert generation.answer_to(Thinker(tokenizer, "", endless, n_positions=length + 8), tokenizer, text, begins, 8) == "A B C D "
    # A model that thinks has no token to think with: no answer, once it has begun its thoughts, and none either when what is left is less than the mark
    # that begins them, which it wrote within the tokens of an answer
    for left, allowed in ((-ending, 8), (-ending + 1, 9), (0, 16), (1, 16), (len("<think>") - 1, 16)):
        assert asked({"n_positions": length + left + ending + 8}, long, tokens=8) == ((None, None, False), [(length, allowed)]), left
    assert asked({"n_positions": length + len("<think>") + ending + 8}, long, tokens=8) == (("B", "<think>", True), [(length, 16), (length + len("<think>") + ending, 8)])
    # Thoughts that the template began are known before the model writes: it is stopped at its first token
    begun = with_template(tokenizers, BEGINS_THE_THOUGHTS)
    of_the_template, _ = generation.text_of(begun, "Une question ?", thinking=True)
    longer = len(begun(of_the_template, add_special_tokens=begins)["input_ids"])
    assert asked({"n_positions": longer + ending + 8}, "La A ?</think>", tokens=8, text=of_the_template, tokenizer=begun) == ((None, None, False), [(longer, 16)])
    assert asked({"n_positions": longer + 2 + ending + 8}, "La A ?</think>", tokens=8, text=of_the_template, tokenizer=begun) == (
        ("B", "La", True), [(longer, 16), (longer + 2 + ending, 8)])

    # A text that the model cannot read with its answer has none, as without thoughts: the model is not asked
    assert asked({"n_positions": length + 3}, short) == ((None, None, False), []) and asked({"n_positions": length + 4}, "", "B") == (("B", None, False), [(length, 4)])


def test_model_is_followed_while_it_writes(generation, tokenizers):
    """What stops a model that may think: the mark that ends its thoughts, the tokens of its thoughts once it has begun them, and the ones of an answer when it has not."""
    import torch

    tokenizer = tokenizers["chat"]
    # The marks of what the model read are not ones that it wrote
    read = tokenizer("Une question <think> </think> ?", add_special_tokens=False, return_tensors="pt")["input_ids"]

    def stopped(written, budget, watched=8, **known):
        """The number of tokens after which a model that writes a text is stopped, None when it is not, with what is then known of its thoughts: (number, begun, ended)."""
        follows = generation.Thoughts(tokenizer, read.shape[1], budget, watched, **known)
        ids = tokenizer(written, add_special_tokens=False, return_tensors="pt")["input_ids"]
        for number in range(1, ids.shape[1] + 1):
            said = follows(torch.cat([read, ids[:, :number]], dim=1), None)
            assert said.shape == (1,) and said.dtype == torch.bool
            if bool(said[0]):
                return number, follows.begun, follows.ended
        return None, follows.begun, follows.ended

    # A model that writes no thought: the tokens that it is followed for, whatever the ones of the thoughts
    assert stopped("La A", 40) == (None, False, False) and stopped("La A ? Non.", 40) == stopped("La A ? Non.", 2) == (8, False, False)
    # A model that thinks: the mark that ends its thoughts, or their tokens
    assert stopped("<think>La A ?</think>B", 40) == (len("<think>La A ?</think>"), True, True)
    assert stopped("<think>La reponse A est fausse", 12) == (12, True, False) and stopped("<think>La reponse A est fausse", 40) == (None, True, False)
    # Fewer tokens for its thoughts than their mark has, and none: it is stopped once it has begun them
    assert stopped("<think>La", 3) == stopped("<think>La", 0) == stopped("<think>La", -4) == (len("<think>"), True, False)
    # Thoughts that the text began
    assert stopped("La reponse A", 5, begun=True) == (5, True, False) and stopped("La</think>B", 40, begun=True) == (len("La</think>"), True, True)
    assert stopped("La", 0, begun=True) == (1, True, False)
    # A mark that ends thoughts which nothing began, within these tokens
    assert stopped("La</think>B", 40, watched=16) == (len("La</think>"), False, True) and stopped("La</think>B", 40) == (8, False, False)

    def asked_once(written):
        """What is known of the thoughts of a model that is only followed once it has written a whole text: (stopped, begun, ended)."""
        follows = generation.Thoughts(tokenizer, read.shape[1], 40, 40)
        said = follows(torch.cat([read, tokenizer(written, add_special_tokens=False, return_tensors="pt")["input_ids"]], dim=1), None)
        return bool(said[0]), follows.begun, follows.ended

    # Asked at each token, a mark is found as soon as it is written: it is looked for in the last tokens, and not in what was written long before
    assert generation.TOKENS_OF_A_MARK == 16 >= len(tokenizer("</think>", add_special_tokens=False)["input_ids"])
    assert asked_once("</think>" + "a" * 8) == (True, False, True) and asked_once("</think>" + "a" * 9) == (False, False, False)
    assert asked_once("<think>" + "a" * 9) == (False, True, False) and asked_once("<think>" + "a" * 10) == (False, False, False)
    assert asked_once("a") == (False, False, False)
    # What is known of the thoughts of a model stays known, when what follows it is asked again after a mark left the last tokens
    follows = generation.Thoughts(tokenizer, read.shape[1], 40, 40)
    for written in ("<think></think>", "<think></think>" + "a" * 20):
        said = follows(torch.cat([read, tokenizer(written, add_special_tokens=False, return_tensors="pt")["input_ids"]], dim=1), None)
        assert (bool(said[0]), follows.begun, follows.ended) == (True, True, True), written


def test_marks_that_are_special_tokens_of_a_tokenizer_are_seen(generation, tokenizers):
    """The marks of the thoughts are special tokens for some tokenizers: they are looked for in what the model wrote with its special tokens, and the thoughts are given as the answers are, without them."""
    import copy

    tokenizer = copy.deepcopy(tokenizers["chat"])
    tokenizer.add_special_tokens({"additional_special_tokens": ["<think>", "</think>"]})
    marked = tokenizer("<think>La</think>", add_special_tokens=False)["input_ids"]
    assert len(marked) == 4 and tokenizer.decode(marked, skip_special_tokens=True) == "La" and tokenizer.decode(marked, skip_special_tokens=False) == "<think>La</think>"
    text, begins = generation.text_of(tokenizer, "Une question ?", thinking=True)
    length = len(tokenizer(text, add_special_tokens=begins)["input_ids"])
    model = Thinker(tokenizer, "<think>La A ?</think>", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 40) == ("B", "La A ?", False)
    assert [given[:2] for given in model.given] == [(length, 40), (length + len("La A ?") + 2, 8)]
    # Thoughts that are ended for the model: the mark that ends them is the token of the tokenizer, and the one that begins them is one token of the thoughts
    model = Thinker(tokenizer, "<think>La reponse A est fausse, la C aussi.</think>", "B", n_positions=1024)
    assert generation.answer_after_thoughts(model, tokenizer, text, begins, 8, 6) == ("B", "La re", True)
    assert [given[:2] for given in model.given] == [(length, 16), (length + 6 + len(tokenizer(generation.ENDED_FOR_THE_MODEL, add_special_tokens=False)["input_ids"]), 8)]


def test_model_is_asked_after_its_thoughts_for_each_example(generation, tokenizers, recipe):
    """A run that gives its model tokens to think with: the answer of an example is what follows its thoughts, which the run keeps apart."""
    from drbenchmark.model.decoders import in_context

    task, labels = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text", "tokens": "words"}), ["negation", "neutral"]
    examples = [{"id": "1", "text": "Le patient tousse.", "tokens": ["Le", "patient", "tousse", "."], "label": 1}]
    tokenizer, prompt = with_template(tokenizers, ENDS_THE_THOUGHTS), prompts.find(recipe)
    asked = "<s><|system|>\nTu es un assistant.\n<|user|>\nLe patient tousse.\nRéponds par une classe : negation, neutral.\n<|assistant|>\n"

    def read_by(model):
        return len(tokenizer(asked, add_special_tokens=False)["input_ids"]), model.given[0][0]

    model, thoughts = Thinker(tokenizer, "<think>Une toux ?</think>", "neutral", n_positions=4096), []
    assert in_context.answers_of(model, tokenizer, prompt, task, examples, labels, thinking=40, thoughts=thoughts) == ["neutral"]
    assert thoughts == [("<think>Une toux ?</think>", False)]
    # The model was asked to think: what it read does not end its thoughts before it wrote any, and its answer has the tokens of the prompt
    assert read_by(model)[0] == read_by(model)[1] and [given[1] for given in model.given] == [40, 32]
    # Thoughts that are ended for the model are said to be
    model, thoughts = Thinker(tokenizer, "<think>Une toux ?</think>", "neutral", n_positions=4096), []
    assert in_context.answers_of(model, tokenizer, prompt, task, examples, labels, thinking=12, thoughts=thoughts) == ["neutral"]
    assert thoughts == [("<think>Une t", True)]
    # A model that writes no thought, and an example that it cannot read whole with its thoughts
    model, thoughts = Thinker(tokenizer, "", "negation", n_positions=4096), []
    assert in_context.answers_of(model, tokenizer, prompt, task, examples, labels, thinking=12, thoughts=thoughts) == ["negation"] and thoughts == [(None, False)]
    model, thoughts = Thinker(tokenizer, "", "negation", n_positions=64), []
    assert in_context.answers_of(model, tokenizer, prompt, task, examples, labels, thinking=12, thoughts=thoughts) == [None] and thoughts == [(None, False)]
    # A prompt that its model reads with its answer and nothing more: a model that writes no thought answers it, whatever the tokens of its thoughts
    length = len(tokenizer(asked, add_special_tokens=False)["input_ids"])
    model, thoughts = Thinker(tokenizer, "", "negation", n_positions=length + 32), []
    assert in_context.answers_of(model, tokenizer, prompt, task, examples, labels, thinking=12, thoughts=thoughts) == ["negation"] and thoughts == [(None, False)]
    assert in_context.answers_of(Thinker(tokenizer, "", "negation", n_positions=length + 31), tokenizer, prompt, task, examples, labels, thinking=12) == [None]
    # The thoughts are kept when the run asks for them, and the answers are the same without
    model = Thinker(tokenizer, "<think>Une toux ?</think>", "neutral", n_positions=4096)
    assert in_context.answers_of(model, tokenizer, prompt, task, examples, labels, thinking=40) == ["neutral"]

    # Without tokens to think with, the model is asked for its answer alone: its template ends its thoughts before it writes, and nothing is kept of thoughts
    model, thoughts = Thinker(tokenizer, "", "neutral", n_positions=4096), []
    assert in_context.answers_of(model, tokenizer, prompt, task, examples, labels, thoughts=thoughts) == ["neutral"] and thoughts == []
    ended = len(tokenizer("<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"])
    assert read_by(model)[1] == read_by(model)[0] + ended and [given[1:3] for given in model.given] == [(32, False)]
    assert in_context.answers_of(Thinker(tokenizer, "", "neutral", n_positions=4096), tokenizer, prompt, task, examples, labels, thinking=None, thoughts=thoughts) == ["neutral"]
    assert in_context.answers_of(Thinker(tokenizer, "", "neutral", n_positions=4096), tokenizer, prompt, task, examples, labels, thinking=0, thoughts=thoughts) == ["neutral"]
    assert thoughts == []


def test_text_that_a_model_cannot_read_whole_is_not_given_to_it(generation, tokenizers):
    """A model reads a number of tokens, with the ones that it generates: a longer text has no answer, and a model that does not say this number is given every text."""
    tokenizer = tokenizers["chat"]
    text, begins = generation.text_of(tokenizer, "Une question ?")
    length = len(tokenizer(text, add_special_tokens=begins)["input_ids"])
    letter = tokenizer.convert_tokens_to_ids("B")
    fits, too_long, unknown = Writer([letter], n_positions=length + 4), Writer([letter], n_positions=length + 3), Writer([letter], hidden_size=32)
    assert generation.answer_to(fits, tokenizer, text, begins, 4) == "B" and len(fits.given) == 1
    assert generation.answer_to(too_long, tokenizer, text, begins, 4) is None and too_long.given == []
    assert generation.answer_to(unknown, tokenizer, text, begins, 4) == "B"


def test_model_is_asked_the_prompt_of_the_run_for_each_example(generation, tokenizers, recipe):
    """What the prompt tells the model first, then what it asks for the example, and the model generates the number of tokens that the prompt allows."""
    from drbenchmark.model.decoders import in_context

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text", "tokens": "words"})
    examples = [{"id": "1", "text": "Le patient tousse.", "tokens": ["Le", "patient", "tousse", "."], "label": 1},
                {"id": "2", "text": "Pas de fièvre.", "tokens": ["Pas", "de", "fièvre", "."], "label": 0}]
    tokenizer = tokenizers["chat"]
    model = Writer([tokenizer.convert_tokens_to_ids("B")], n_positions=4096)
    assert in_context.answers_of(model, tokenizer, prompts.find(recipe), task, examples, ["negation", "neutral"]) == ["B", "B"]
    assert [tokenizer.decode(read, clean_up_tokenization_spaces=False) for read, _ in model.given] == [
        "<s><|system|>\nTu es un assistant.\n<|user|>\nLe patient tousse.\nRéponds par une classe : negation, neutral.\n<|assistant|>\n",
        "<s><|system|>\nTu es un assistant.\n<|user|>\nPas de fièvre.\nRéponds par une classe : negation, neutral.\n<|assistant|>\n",
    ]
    assert [options["max_new_tokens"] for _, options in model.given] == [32, 32]

    # A model that continues a text is given what begins an answer, as the prompt says it
    tokenizer, model = tokenizers["text"], Writer([tokenizer.convert_tokens_to_ids("B")], n_positions=4096)
    assert in_context.answers_of(model, tokenizer, prompts.find(recipe, "second"), task, examples, ["negation", "neutral"]) == ["B", "B"]
    assert [tokenizer.decode(read, skip_special_tokens=True, clean_up_tokenization_spaces=False) for read, _ in model.given] == [
        "Phrase : Le patient tousse .\nClasse :", "Phrase : Pas de fièvre .\nClasse :"]
    assert [options["max_new_tokens"] for _, options in model.given] == [4, 4]
    # A model that cannot read the prompt whole, with its answer, is not given it: the example has no answer
    lengths = [len(read) for read, _ in model.given]
    assert lengths[0] > lengths[1]
    short = Writer([tokenizer.convert_tokens_to_ids("B")], n_positions=lengths[1] + 4)
    assert in_context.answers_of(short, tokenizer, prompts.find(recipe, "second"), task, examples, ["negation", "neutral"]) == [None, "B"]
    assert len(short.given) == 1


def training_set(examples, **features):
    """A training set, as a corpus has it."""
    from datasets import Dataset, Features

    return Dataset.from_list(examples, features=Features(features))


def test_examples_that_a_run_shows_are_chosen_with_its_seed():
    """The same examples for the same seed, whatever the machine: the ones of a run that shows fewer are the first ones of a run that shows more."""
    from datasets import Value

    from drbenchmark.model.decoders import in_context

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})
    train = training_set([{"id": f"example-{number}", "text": f"Phrase {number}."} for number in range(40)], id=Value("string"), text=Value("string"))
    five = in_context.shown_examples(task, train, 5, 0)
    # What the identifiers and the seed give, and nothing else: these numbers do not change with a version of Python or of a library
    assert five == [26, 29, 5, 33, 36]
    assert in_context.shown_examples(task, train, 5, 0) == five and len(set(five)) == 5
    assert in_context.shown_examples(task, train, 1, 0) == five[:1] and in_context.shown_examples(task, train, 8, 0)[:5] == five
    assert in_context.shown_examples(task, train, 0, 0) == [] and sorted(in_context.shown_examples(task, train, 40, 0)) == list(range(40))
    # Another seed shows other examples
    others = [in_context.shown_examples(task, train, 5, seed) for seed in (1, 2, 3)]
    assert all(other != five for other in others) and len({tuple(other) for other in others}) == 3
    # The examples are chosen by their identifiers, not by where they are in the training set
    reversed_train = training_set([train[number] for number in reversed(range(40))], id=Value("string"), text=Value("string"))
    assert [reversed_train[number]["id"] for number in in_context.shown_examples(task, reversed_train, 5, 0)] == [train[number]["id"] for number in five]


def test_examples_are_shown_with_their_answers_as_the_prompt_writes_them(recipe, tmp_path):
    """What the prompt asks for each example of the training set that is shown, and its answer: as the kind of the task writes it, or as the prompt does."""
    from datasets import ClassLabel, Sequence, Value

    from drbenchmark.model.decoders import in_context

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text", "tokens": "words"})
    train = training_set(
        [{"id": str(number), "text": f"Phrase {number}.", "tokens": ["Phrase", str(number), "."], "label": number % 2} for number in range(6)],
        id=Value("string"), text=Value("string"), tokens=Sequence(Value("string")), label=ClassLabel(names=["negation", "neutral"]))
    first = prompts.find(recipe)
    chosen = in_context.shown_examples(task, train, 2, 0)
    assert in_context.shown_to_the_model(task, first, train, 2, 0, ["negation", "neutral"]) == [
        {"identifier": str(number), "asked": f"Phrase {number}.\nRéponds par une classe : negation, neutral.", "answer": ["negation", "neutral"][number % 2]}
        for number in chosen]
    # The prompt says how an answer is written
    other = tmp_path / "other.yaml"
    other.write_text("mine:\n  user: '{{ text }}'\n  reference: 'Classe : {{ reference | upper }}.'\n", encoding="utf-8")
    mine = prompts.find(recipe, str(other))
    assert [example["answer"] for example in in_context.shown_to_the_model(task, mine, train, 2, 0, ["negation", "neutral"])] == [
        f"Classe : {['NEGATION', 'NEUTRAL'][number % 2]}." for number in chosen]
    # The letters of the answers of a question, in upper case
    question = questions.Task(dataset="Some/Dataset", build_text=None, inputs={"question": "text"}, labels=questions.LETTERS)
    asked = training_set([{"id": "q1", "question": "Une question ?", "correct_answers": [0, 2]}], id=Value("string"), question=Value("string"),
                         correct_answers=Sequence(ClassLabel(names=list(questions.LETTERS))))
    other.write_text("mine:\n  user: '{{ question }}'\n", encoding="utf-8")
    assert in_context.shown_to_the_model(question, prompts.find(recipe, str(other)), asked, 1, 0, questions.LETTERS) == [{"identifier": "q1", "asked": "Une question ?", "answer": "A, C"}]


def test_examples_of_every_kind_are_shown_with_answers_that_are_read(recipe, tmp_path):
    """A score that has more digits than it is written with, the classes of an example and the labels of its words: each is shown as the run reads it."""
    from datasets import ClassLabel, Sequence, Value

    from drbenchmark.model.decoders import in_context

    other = tmp_path / "other.yaml"
    other.write_text("mine:\n  user: 'Une question ?'\n", encoding="utf-8")
    prompt = prompts.find(recipe, str(other))
    # The scores of a corpus have 32 bits: 3.6 is not the number that Python writes for it
    pairs = training_set([{"id": "p1", "text_1": "a", "text_2": "b", "label": 3.6}, {"id": "p2", "text_1": "a", "text_2": "b", "label": 0.2}],
                         id=Value("string"), text_1=Value("string"), text_2=Value("string"), label=Value("float32"))
    assert sorted(float(pair["label"]) for pair in pairs) != [0.2, 3.6]
    assert sorted(example["answer"] for example in in_context.shown_to_the_model(PAIR, prompt, pairs, 2, 0, None)) == ["0.2", "3.6"]
    abstracts = training_set([{"id": "a1", "abstract": "Un résumé.", "specialities": [2, 0]}], id=Value("string"), abstract=Value("string"),
                             specialities=Sequence(ClassLabel(names=SPECIALITIES)))
    assert [example["answer"] for example in in_context.shown_to_the_model(ABSTRACT, prompt, abstracts, 1, 0, SPECIALITIES)] == ["virology, microbiology"]
    sentences = training_set([{"id": "s1", "tokens": ["Pas", "de", "fièvre"], "ner_tags": [0, 0, 1]}], id=Value("string"), tokens=Sequence(Value("string")),
                             ner_tags=Sequence(ClassLabel(names=TAGS)))
    assert [example["answer"] for example in in_context.shown_to_the_model(WORDS, prompt, sentences, 1, 0, TAGS)] == ["Pas O\nde O\nfièvre B-DISO"]


def test_run_stops_on_examples_that_it_cannot_show(recipe, tmp_path):
    """More examples than the training set has, an answer that the run would not read as what it is, or a template that names what it is not given."""
    from datasets import ClassLabel, Value

    from drbenchmark.model.decoders import in_context

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})
    train = training_set([{"id": str(number), "text": f"Phrase {number}.", "label": number % 2} for number in range(3)],
                         id=Value("string"), text=Value("string"), label=ClassLabel(names=["negation", "neutral"]))
    other = tmp_path / "other.yaml"
    other.write_text("mine:\n  user: '{{ text }}'\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        in_context.shown_to_the_model(task, prompts.find(recipe, str(other)), train, 4, 0, ["negation", "neutral"])
    assert str(error.value) == "`--shots 4`: the training set of the task has 3 examples."
    assert len(in_context.shown_to_the_model(task, prompts.find(recipe, str(other)), train, 3, 0, ["negation", "neutral"])) == 3

    other.write_text("mine:\n  user: '{{ text }}'\n  reference: 'negation ou neutral'\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        in_context.shown_to_the_model(task, prompts.find(recipe, str(other)), train, 1, 0, ["negation", "neutral"])
    shown = train[in_context.shown_examples(task, train, 1, 0)[0]]
    assert str(error.value) == (
        f"{other}, prompt `mine`: the answer of the example {shown['id']} of the training set is written 'negation ou neutral', which is not read as "
        f"{['negation', 'neutral'][shown['label']]!r}. `reference` is how the answer of an example is written for the model.")

    other.write_text("mine:\n  user: '{{ text }}'\n  reference: '{{ answer }}'\n", encoding="utf-8")
    with pytest.raises(prompts.PromptError) as error:
        in_context.shown_to_the_model(task, prompts.find(recipe, str(other)), train, 1, 0, ["negation", "neutral"])
    assert str(error.value).startswith(f"{other}, prompt `mine`: 'answer' is undefined. The template is given `text`, `labels`, `reference`: ")


# ---------------------------------------------------------------------------------------------
# How the examples that a run shows are chosen: with its seed, so that they balance the classes, or the closest ones for an encoder
# ---------------------------------------------------------------------------------------------

def test_examples_that_balance_the_classes_are_taken_in_the_order_of_the_seed():
    """Each class has as many examples as the other ones, as far as their number allows: the first ones of each class, in the order that the seed gives."""
    from drbenchmark.model.decoders import shots

    # Ten examples in the order of a seed: six of a class, three of another one and one of a third one. The names of the classes are not in the order they come in
    order = [7, 2, 9, 4, 0, 5, 1, 8, 3, 6]
    classes_of = {7: ["c"], 2: ["c"], 9: ["a"], 4: ["c"], 0: ["c"], 5: ["b"], 1: ["a"], 8: ["c"], 3: ["a"], 6: ["c"]}
    assert shots.balanced(order, classes_of, 3) == [7, 9, 5]
    # A fourth example is one of the class whose next example comes first: the third class has no other one
    assert shots.balanced(order, classes_of, 4) == [7, 2, 9, 5]
    assert shots.balanced(order, classes_of, 6) == [7, 2, 9, 4, 5, 1]
    # The class that has given all its examples leaves the other ones to the classes that still have some
    assert shots.balanced(order, classes_of, 9) == [7, 2, 9, 4, 0, 5, 1, 8, 3] and shots.balanced(order, classes_of, 10) == order == shots.balanced(order, classes_of, 12)
    assert shots.balanced(order, classes_of, 0) == []
    # The examples of a run that shows fewer of them are among the ones of a run that shows more
    for number in range(10):
        assert set(shots.balanced(order, classes_of, number)) < set(shots.balanced(order, classes_of, number + 1))

    # Two classes that have as many examples: the one whose next example comes first in the order, whatever their names
    assert shots.balanced([0, 1, 2, 3], [["z"], ["y"], ["z"], ["x"]], 3) == [0, 1, 3] and shots.balanced([0, 1, 2, 3], [["x"], ["z"], ["x"], ["y"]], 2) == [0, 1]
    # An example that has several classes counts for each of them
    several = [["a", "b"], ["a"], ["b"], ["c"], ["a"]]
    assert shots.balanced([0, 1, 2, 3, 4], several, 2) == [0, 3]
    assert shots.balanced([0, 1, 2, 3, 4], several, 3) == [0, 1, 3] and shots.balanced([0, 1, 2, 3, 4], several, 4) == [0, 1, 2, 3]
    # In another order, other examples: the first ones of each class
    assert shots.balanced([4, 3, 2, 1, 0], several, 3) == [4, 3, 2]


def test_classes_that_the_examples_of_a_run_are_balanced_with():
    """What an example counts for, for each kind of task: its class, its classes, the kinds of its entities, or the whole number that its score is the closest to."""
    from drbenchmark.model.decoders import shots

    one = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})
    assert shots.classes_of(one, "negation") == ["negation"]
    # The letters of the right answers of a question are one class: `ac` is not `a`
    assert shots.classes_of(QUESTION, "ac") == ["ac"] and shots.classes_of(QUESTION, "a") == ["a"]
    assert shots.classes_of(ABSTRACT, ["virology", "microbiology"]) == ["virology", "microbiology"]
    # An example that has no class has this for its class
    assert shots.classes_of(ABSTRACT, []) == [shots.NO_CLASS] and shots.NO_CLASS is None
    assert [shots.classes_of(PAIR, score) for score in (0.2, 2.4, 2.5, 3.6, 4.5, 5.0)] == [[0], [2], [3], [4], [5], [5]]
    # The kinds of the entities of a sentence, whatever begins and continues one: the words that are outside of everything count for nothing
    assert shots.classes_of(WORDS, ["O", "B-DISO", "I-DISO", "O", "B-CHEM", "B-DISO"]) == ["CHEM", "DISO"]
    assert shots.classes_of(WORDS, ["B_cue_neg", "B_scope_neg", "I_scope_neg", "O"]) == ["cue_neg", "scope_neg"]
    assert shots.classes_of(WORDS, ["B-NOM", "B-VER:pres", "B-NOM", "B-DET:ART"]) == ["DET:ART", "NOM", "VER:pres"]
    # A label that begins with these letters and is not the beginning of an entity is a kind of its own
    assert shots.classes_of(WORDS, ["BODY", "I", "B"]) == ["B", "BODY", "I"]
    # Unless the whole sentence is outside of everything
    assert shots.classes_of(WORDS, ["O", "O"]) == ["O"]
    assert token_classification.classes(["O"]) == ["O"] and regression.classes(1.49) == [1] and multi_label_classification.classes(("a", "b")) == ["a", "b"]


def test_examples_that_a_run_shows_balance_the_classes_when_it_is_asked():
    """`balanced`: the examples of the training set are taken in the order of the seed, so that each class has as many of them as the other ones."""
    from datasets import ClassLabel, Value

    from drbenchmark.model.decoders import in_context, shots

    names = ["negation", "neutral", "speculation"]

    def label(number):
        return 2 if number % 10 == 3 else 1 if number % 4 == 0 else 0

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})
    train = training_set([{"id": f"example-{number}", "text": f"Phrase {number}.", "label": label(number)} for number in range(40)],
                         id=Value("string"), text=Value("string"), label=ClassLabel(names=names))
    assert [sum(label(number) == of_class for number in range(40)) for of_class in range(3)] == [26, 10, 4]
    # The seed alone draws five sentences of the class that most examples have, and one of each other class
    drawn = in_context.shown_examples(task, train, 6, 0)
    assert drawn == [26, 29, 5, 33, 36, 0] == in_context.shown_examples(task, train, 6, 0, "random", names) == shots.ranked(task, train, 0)[:6]
    assert [label(number) for number in drawn] == [0, 0, 0, 2, 1, 1]
    # Two of each class, in the order of the seed: the first ones of each class in this order
    balanced = in_context.shown_examples(task, train, 6, 0, "balanced", names)
    assert balanced == [26, 29, 33, 36, 0, 23] and [label(number) for number in balanced] == [0, 0, 2, 1, 1, 2]
    assert in_context.shown_examples(task, train, 3, 0, "balanced", names) == [26, 33, 36]
    # A class that has four examples gives its four, and the other classes as many
    twelve = in_context.shown_examples(task, train, 12, 0, "balanced", names)
    assert sorted(label(number) for number in twelve) == [0] * 4 + [1] * 4 + [2] * 4
    fifteen = in_context.shown_examples(task, train, 15, 0, "balanced", names)
    assert sorted(label(number) for number in fifteen) == [0] * 6 + [1] * 5 + [2] * 4 and set(twelve) < set(fifteen)
    # Another seed balances with other examples
    assert in_context.shown_examples(task, train, 6, 1, "balanced", names) != balanced
    assert sorted(label(number) for number in in_context.shown_examples(task, train, 6, 1, "balanced", names)) == [0, 0, 1, 1, 2, 2]


def test_examples_of_every_kind_balance_what_their_kind_counts(recipe, tmp_path):
    """The examples that are shown with their answers are the ones that balance the classes: the labels of an abstract, the kinds of entities of a sentence, the scores of a pair."""
    from datasets import ClassLabel, Sequence, Value

    from drbenchmark.model.decoders import in_context

    other = tmp_path / "other.yaml"
    other.write_text("mine:\n  user: 'Une question ?'\n", encoding="utf-8")
    prompt = prompts.find(recipe, str(other))

    def shown(task, train, number, labels):
        return [example["identifier"] for example in in_context.shown_to_the_model(task, prompt, train, number, 0, labels, "balanced")]

    def in_the_order_of_the_seed(task, train, identifiers):
        order = [train[number]["id"] for number in in_context.shown_examples(task, train, len(train), 0)]
        return sorted(identifiers, key=order.index)

    # Eight sentences without an entity, then one of each kind: the seed alone would mostly draw sentences without any
    sentences = training_set(
        [{"id": f"s{number}", "tokens": ["Pas", "de", "fièvre"], "ner_tags": [0, 0, 0]} for number in range(8)]
        + [{"id": "disease", "tokens": ["Une", "toux", "sèche"], "ner_tags": [0, 1, 2]}, {"id": "article", "tokens": ["Le", "patient"], "ner_tags": [3, 0]}],
        id=Value("string"), tokens=Sequence(Value("string")), ner_tags=Sequence(ClassLabel(names=TAGS)))
    three = shown(WORDS, sentences, 3, TAGS)
    assert {"disease", "article"} < set(three) and len(set(three) - {"disease", "article"}) == 1 and three == in_the_order_of_the_seed(WORDS, sentences, three)
    # The pairs of each score, to the nearest whole number
    pairs = training_set([{"id": f"p{number}", "text_1": "a", "text_2": "b", "label": score} for number, score in enumerate([0.2, 0.4, 0.1, 0.3, 4.6, 0.0, 2.8, 0.45])],
                         id=Value("string"), text_1=Value("string"), text_2=Value("string"), label=Value("float32"))
    three = shown(PAIR, pairs, 3, None)
    assert {"p4", "p6"} < set(three) and three == in_the_order_of_the_seed(PAIR, pairs, three)
    # An abstract that has two labels counts for each of them
    abstracts = training_set(
        [{"id": "both", "abstract": "a", "specialities": [0, 1]}, {"id": "first", "abstract": "b", "specialities": [0]}, {"id": "second", "abstract": "c", "specialities": [1]},
         {"id": "third", "abstract": "d", "specialities": [2]}, {"id": "again", "abstract": "e", "specialities": [0]}],
        id=Value("string"), abstract=Value("string"), specialities=Sequence(ClassLabel(names=SPECIALITIES)))
    assert "third" in shown(ABSTRACT, abstracts, 2, SPECIALITIES)
    assert len(shown(ABSTRACT, abstracts, 5, SPECIALITIES)) == 5
    with pytest.raises(SystemExit) as error:
        shown(ABSTRACT, abstracts, 6, SPECIALITIES)
    assert str(error.value) == "`--shots 6`: the training set of the task has 5 examples."


def test_closest_vectors_are_given_with_the_closest_one_last():
    """For each vector, the ones that are the closest to it among others: by their numbers, from the least close to the closest."""
    import torch

    from drbenchmark.model.decoders import shots

    known = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0], [1.0, 0.2]]), dim=-1)
    asked = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -0.1]]), dim=-1)
    assert shots.closest(asked, known, 1) == [[0], [1], [3]]
    assert shots.closest(asked, known, 3) == [[2, 4, 0], [4, 2, 1], [2, 1, 3]]
    assert shots.closest(asked, known, 5)[0] == [3, 1, 2, 4, 0]
    # Two vectors that are as close as each other are given in their order, the first one closer to what is asked
    twice = torch.nn.functional.normalize(torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]), dim=-1)
    assert shots.closest(asked[:1], twice, 2) == [[2, 1]] and shots.closest(asked[:1], twice, 3) == [[3, 2, 1]]
    assert shots.closest(asked[:0], known, 2) == []
    # More vectors than are looked at together: each one has its own
    many = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]] * (shots.EXAMPLES // 2 + 3)), dim=-1)
    found = shots.closest(many, known, 1)
    assert len(found) == shots.EXAMPLES + 6 and found[:2] == [[0], [1]] and found[-2:] == [[0], [1]] and set(map(tuple, found)) == {(0,), (1,)}


def test_text_that_an_encoder_reads_of_an_example():
    """The columns that the task gives to read, each on a line: the words of a sentence with a space between them."""
    from drbenchmark.model.decoders import shots

    assert shots.text_of(WORDS, {"id": "1", "tokens": ["Pas", "de", "fièvre", "."], "ner_tags": [0, 0, 1, 0]}) == "Pas de fièvre ."
    assert shots.text_of(PAIR, {"id": "1", "text_1": "Une phrase.", "text_2": "Une autre.", "label": 3.5}) == "Une phrase.\nUne autre."
    both = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"question": "text", "tokens": "words", "answer_a": "text"})
    assert shots.text_of(both, {"question": "Quel signe ?", "tokens": ["la", "toux"], "answer_a": None, "label": 1}) == "Quel signe ?\nla toux\n"


@pytest.mark.parametrize("built", ["tiny_bert", "tiny_drbert"])
def test_vector_of_a_text_is_the_average_of_the_ones_of_its_tokens(built, request):
    """One vector of length 1 for each text, whatever the texts that it is read with: the tokens that fill a batch count for nothing, and a text that is too long is cut."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    from drbenchmark.model.decoders import shots

    directory = request.getfixturevalue(built)
    tokenizer, encoder = AutoTokenizer.from_pretrained(directory), AutoModel.from_pretrained(directory)
    encoder.eval()
    texts = ["le patient présente une douleur thoracique aiguë depuis trois jours", "sans fièvre", "le patient", "sans fièvre"]
    vectors = shots.vectors_of(texts, tokenizer, encoder)
    assert vectors.shape == (4, encoder.config.hidden_size) and torch.allclose(vectors.norm(dim=-1), torch.ones(4), atol=1e-5)
    # The same text has the same vector, alone or with longer texts, and wherever it is among them
    assert torch.allclose(vectors[1], vectors[3], atol=1e-5)
    alone = shots.vectors_of(texts[2:3], tokenizer, encoder)
    assert torch.allclose(alone[0], vectors[2], atol=1e-5) and not torch.allclose(vectors[0], vectors[1], atol=1e-3)
    # What the encoder gives to the tokens of the text, averaged: neither the vector of its first token, nor a sum
    with torch.no_grad():
        hidden = encoder(**tokenizer(texts[2], return_tensors="pt")).last_hidden_state[0]
    assert torch.allclose(vectors[2], torch.nn.functional.normalize(hidden.mean(dim=0), dim=-1), atol=1e-5)
    assert not torch.allclose(vectors[2], torch.nn.functional.normalize(hidden[0], dim=-1), atol=1e-3)
    # A text that has more tokens than the encoder reads is read up to this number
    positions = encoder.config.max_position_embeddings
    read = shots.tokens_read(tokenizer, encoder)
    assert read == {"tiny_bert": 512, "tiny_drbert": 512}[built] and (positions, read) in ((512, 512), (514, 512))
    # The positions of an encoder that was built after RoBERTa begin after the token that fills a batch: it reads two tokens fewer than it has positions
    from types import SimpleNamespace as Made

    def read_by(positions, after=None, of_the_tokenizer=10 ** 30):
        embeddings = Made() if after is None else Made(padding_idx=after)
        return shots.tokens_read(Made(model_max_length=of_the_tokenizer), Made(config=Made(max_position_embeddings=positions), embeddings=embeddings))

    assert (read_by(130), read_by(130, after=1), read_by(512, after=1), read_by(514, after=1), read_by(8192)) == (130, 128, 510, 512, 512)
    assert read_by(514, after=1, of_the_tokenizer=64) == 64 and shots.tokens_read(Made(model_max_length=10 ** 30), Made(config=Made())) == 512
    long = " ".join(["le patient présente une douleur"] * 300)
    assert len(tokenizer(long)["input_ids"]) > 1000
    cut = shots.vectors_of([long, "sans fièvre"], tokenizer, encoder)
    assert cut.shape[0] == 2 and torch.allclose(cut[1], vectors[1], atol=1e-5)
    assert shots.vectors_of([], tokenizer, encoder).shape[0] == 0


def test_closest_examples_of_the_training_set_for_an_encoder(tiny_bert, recipe, tmp_path):
    """`semantic`: each example of the test set is shown the examples of the training set that an encoder finds the closest to it, the closest one last."""
    from types import SimpleNamespace as Arguments

    from datasets import ClassLabel, Sequence, Value

    from drbenchmark.model.decoders import in_context, shots

    def sentences(texts, prefix):
        return training_set([{"id": f"{prefix}{number}", "tokens": text.split(), "label": number % 2} for number, text in enumerate(texts)],
                            id=Value("string"), tokens=Sequence(Value("string")), label=ClassLabel(names=["negation", "neutral"]))

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"tokens": "words"})
    known = ["le patient présente une douleur thoracique", "sans fièvre ni toux", "traitement par aspirine et repos", "examen clinique normal", "depuis trois jours",
             "dyspnée modérée"]
    train = sentences(known, "train-")
    # Each sentence of the test set is one of the training set: the closest one is this one, whatever the weights of the encoder
    test = sentences([known[3], known[0], known[5], known[3]], "test-")
    args = Arguments(shot_encoder=str(tiny_bert), offline=True, devices="cpu")
    closest, encoder = shots.closest_examples(task, train, test, 2, args)
    assert [of_one[-1] for of_one in closest] == [3, 0, 5, 3] and all(len(set(of_one)) == 2 for of_one in closest)
    # The same sentence is shown the same examples
    assert closest[0] == closest[3]
    assert encoder == {"name": str(tiny_bert), "revision": None}
    assert [of_one[-1] for of_one in shots.closest_examples(task, train, test, 1, args)[0]] == [3, 0, 5, 3]
    everything = shots.closest_examples(task, train, test, 6, args)[0]
    assert all(sorted(of_one) == list(range(6)) for of_one in everything) and [of_one[-2:] for of_one in everything] == [of_one for of_one in closest]

    # What the model is shown before each example: the examples with their answers, as the prompt writes them
    other = tmp_path / "other.yaml"
    other.write_text("mine:\n  user: '{{ tokens | join(\" \") }}'\n", encoding="utf-8")
    prompt = prompts.find(recipe, str(other))
    of_each, described = in_context.shown_to_each(task, prompt, train, test, 2, ["negation", "neutral"], args)
    assert described == encoder and [[example["identifier"] for example in of_one] for of_one in of_each] == [[f"train-{number}" for number in of_one] for of_one in closest]
    assert of_each[1][-1] == {"identifier": "train-0", "asked": known[0], "answer": "negation"} and of_each[2][-1]["answer"] == "neutral"
    with pytest.raises(SystemExit) as error:
        in_context.shown_to_each(task, prompt, train, test, 7, ["negation", "neutral"], args)
    assert str(error.value) == "`--shots 7`: the training set of the task has 6 examples."

    # A text that the training set has several times is shown once, by the first example that has it: the closest examples are other texts
    twice = sentences([known[1], known[3], known[0], known[3], known[2], known[3]], "train-")
    closest, _ = shots.closest_examples(task, twice, test, 2, args)
    assert [closest[number][-1] for number in (0, 1, 3)] == [1, 2, 1] and all(set(of_one) <= {0, 1, 2, 4} and len(set(of_one)) == 2 for of_one in closest)
    assert all(sorted(of_one) == [0, 1, 2, 4] for of_one in shots.closest_examples(task, twice, test, 4, args)[0])
    with pytest.raises(SystemExit) as error:
        shots.closest_examples(task, twice, test, 5, args)
    assert str(error.value) == "`--shots 5`: the training set of the task has 4 examples whose texts differ, and a `semantic` run shows a text once."


def test_encoder_that_cannot_be_read_stops_the_run(tmp_path, monkeypatch):
    """The encoder that chooses the examples is read as the model of a run is: a copy that is not saved stops the run, which says how to save it."""
    from types import SimpleNamespace as Arguments

    from drbenchmark import paths
    from drbenchmark.model.decoders import shots

    monkeypatch.setattr(paths, "PRETRAINED_DIR", str(tmp_path / "pretrained"))
    with pytest.raises(SystemExit) as error:
        shots.load(Arguments(shot_encoder="some/encoder", offline=True, devices="cpu"))
    said = str(error.value)
    assert said.startswith("The encoder that chooses the examples of the run, `shot_encoder`, cannot be read.\n\n") and "python -m drbenchmark.model.cli download some/encoder" in said


def test_each_example_is_asked_after_its_own_examples(generation, tokenizers, recipe):
    """A run that chooses the examples of each example of the test set shows each of them its own: the last one right before what it is asked."""
    from drbenchmark.model.decoders import in_context

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text", "tokens": "words"})
    examples = [{"id": "1", "text": "Le patient tousse.", "tokens": ["Le", "patient", "tousse", "."], "label": 1},
                {"id": "2", "text": "Pas de fièvre.", "tokens": ["Pas", "de", "fièvre", "."], "label": 0}]
    first = {"identifier": "7", "asked": "Phrase : Aucune douleur .", "answer": "negation"}
    second = {"identifier": "3", "asked": "Phrase : Il dort .", "answer": "neutral"}
    tokenizer = tokenizers["text"]
    model = Writer([tokenizer.convert_tokens_to_ids("B")], n_positions=4096)
    assert in_context.answers_of(model, tokenizer, prompts.find(recipe, "second"), task, examples, ["negation", "neutral"], of_each=[[first, second], [second]]) == ["B", "B"]
    assert [tokenizer.decode(read, skip_special_tokens=True, clean_up_tokenization_spaces=False) for read, _ in model.given] == [
        "Phrase : Aucune douleur .\nClasse : negation\n\nPhrase : Il dort .\nClasse : neutral\n\nPhrase : Le patient tousse .\nClasse :",
        "Phrase : Il dort .\nClasse : neutral\n\nPhrase : Pas de fièvre .\nClasse :"]
    # What is shown before every example is not shown when each example has its own
    model = Writer([tokenizer.convert_tokens_to_ids("B")], n_positions=4096)
    in_context.answers_of(model, tokenizer, prompts.find(recipe, "second"), task, examples[:1], ["negation", "neutral"], [first], of_each=[[second]])
    assert tokenizer.decode(model.given[0][0], skip_special_tokens=True, clean_up_tokenization_spaces=False) == "Phrase : Il dort .\nClasse : neutral\n\nPhrase : Le patient tousse .\nClasse :"


def test_model_reads_the_examples_before_what_it_is_asked(generation, tokenizers, recipe):
    """Each example of the test set is asked after the same examples of the training set, with their answers."""
    from drbenchmark.model.decoders import in_context

    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text", "tokens": "words"})
    examples = [{"id": "1", "text": "Le patient tousse.", "tokens": ["Le", "patient", "tousse", "."], "label": 1},
                {"id": "2", "text": "Pas de fièvre.", "tokens": ["Pas", "de", "fièvre", "."], "label": 0}]
    shown = [{"identifier": "7", "asked": "Phrase : Aucune douleur .", "answer": "negation"}, {"identifier": "3", "asked": "Phrase : Il dort .", "answer": "neutral"}]
    tokenizer = tokenizers["text"]
    model = Writer([tokenizer.convert_tokens_to_ids("B")], n_positions=4096)
    assert in_context.answers_of(model, tokenizer, prompts.find(recipe, "second"), task, examples, ["negation", "neutral"], shown) == ["B", "B"]
    before = "Phrase : Aucune douleur .\nClasse : negation\n\nPhrase : Il dort .\nClasse : neutral\n\n"
    assert [tokenizer.decode(read, skip_special_tokens=True, clean_up_tokenization_spaces=False) for read, _ in model.given] == [
        before + "Phrase : Le patient tousse .\nClasse :", before + "Phrase : Pas de fièvre .\nClasse :"]

    tokenizer, model = tokenizers["chat"], Writer([tokenizer.convert_tokens_to_ids("B")], n_positions=4096)
    in_context.answers_of(model, tokenizer, prompts.find(recipe), task, examples[:1], ["negation", "neutral"], shown[:1])
    assert [tokenizer.decode(read, clean_up_tokenization_spaces=False) for read, _ in model.given] == [
        "<s><|system|>\nTu es un assistant.\n<|user|>\nPhrase : Aucune douleur .\n<|assistant|>\nnegation\n"
        "<|user|>\nLe patient tousse.\nRéponds par une classe : negation, neutral.\n<|assistant|>\n"]


@pytest.mark.parametrize("task", WITH_PROMPTS, ids=lambda task: task.name)
def test_examples_of_a_task_are_shown_with_answers_that_are_read(task):
    """Each prompt of a task of the benchmark writes the answer of an example of its training set as the run reads it: the model is shown what it is asked to write."""
    from drbenchmark.model.decoders import in_context

    defined = task_of(task.name)
    dataset = synthetic.dataset_of(task.recipe, task.subset)
    labels = defined.label_names(dataset)
    train = dataset["train"]
    for prompt in prompts.read(prompts.file_of(task.config_path)).values():
        shown = in_context.shown_to_the_model(defined, prompt, train, len(train), 0, labels)
        annotated = {example[defined.id_column]: example for example in train}
        assert len(shown) == len(train) == len({example["identifier"] for example in shown})
        for example in shown:
            reference = defined.reference(annotated[example["identifier"]], labels, train.features)
            assert decoders.same(defined, decoders.of(defined).read(defined, example["answer"], labels, annotated[example["identifier"]]), reference)
            assert "{{" not in example["asked"] + example["answer"] and example["answer"] == example["answer"].strip() != ""
    # The chapters of DiaMED are written by their codes, as the model is asked to write them
    if task.name == "diamed-cls":
        assert {example["answer"] for example in shown} == {label.split()[0] for label in labels} and prompt.reference == "{{ reference.split()[0] }}"
    else:
        assert prompt.reference is None


def test_model_is_loaded_where_it_is_computed(generation, monkeypatch):
    """On a GPU, the weights are loaded as they are saved, then moved to the GPU; a CPU computes in single precision. The code of a model is only executed when it may be.

    The library is not asked to load the weights on the device (`device_map`): it would first reserve the memory of the whole model there.
    """
    from types import SimpleNamespace

    import torch

    loaded = []

    class Loaded:
        dtype = torch.float16

        def to(self, device):
            loaded.append(("to", device))

        def eval(self):
            loaded.append("eval")

    monkeypatch.setattr(generation.AutoTokenizer, "from_pretrained", lambda name, **options: loaded.append(("tokenizer", name, options)) or "tokenizer")
    monkeypatch.setattr(generation.MODEL_CLASS, "from_pretrained", lambda name, **options: loaded.append(("model", name, options)) or Loaded())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"GPU {index}")
    args = SimpleNamespace(devices=1, model="some/writer", model_name="some/writer", hub_model_name="some/writer")
    for device, precision in (("cuda", "auto"), ("mps", "auto"), ("cpu", torch.float32)):
        loaded.clear()
        monkeypatch.setattr(generation, "device_of", lambda args, device=device: device)
        tokenizer, model, hardware = generation.load(args)
        assert tokenizer == "tokenizer" and isinstance(model, Loaded)
        assert loaded == [
            ("tokenizer", "some/writer", {"use_fast": True, "trust_remote_code": False}),
            ("model", "some/writer", {generation.PRECISION: precision, "low_cpu_mem_usage": True, "trust_remote_code": False}),
            ("to", device),
            "eval",
        ]
        assert hardware == {"device": device, "gpus": ["GPU 0", "GPU 1"] if device == "cuda" else [], "processes": 1, "strategy": None, "dtype": "float16"}
    assert generation.MODEL_CLASS.__name__ == "AutoModelForCausalLM"


def test_predictions_are_read_in_the_answers_without_the_thoughts_of_the_model():
    """An example that has no answer, and an answer that names nothing, have no prediction: what a model thought before its answer is not its answer."""
    from drbenchmark.model.decoders import in_context

    answers = ["B", "<think>\nLa A est fausse, la C aussi.\n</think>\n\nB", None, "Je ne sais pas.", "<think>La réponse est A"]
    assert in_context.predictions_of(QUESTION, answers, questions.LETTERS) == ["b", "b", None, None, None]
    answers = ["neutral", "<think>negation ? speculation ?</think>neutral", None, "negation ou neutral"]
    assert in_context.predictions_of(SENTENCE, answers, CLASSES) == ["neutral", "neutral", None, None]


def test_context_of_a_model_is_read_in_its_configuration(generation):
    from types import SimpleNamespace as Model

    assert generation.context_of(Model(config=Model(max_position_embeddings=8192))) == 8192
    assert generation.context_of(Model(config=Model(n_positions=1024))) == 1024
    assert generation.context_of(Model(config=Model(hidden_size=32))) is None


def test_device_of_a_run(generation, monkeypatch):
    from types import SimpleNamespace as Arguments

    import torch

    assert generation.device_of(Arguments(devices="cpu")) == "cpu"
    for cuda, mps, device in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda cuda=cuda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda mps=mps: mps)
        assert generation.device_of(Arguments(devices=1)) == device
    assert generation.PRECISION in ("dtype", "torch_dtype")


def test_prompts_are_read_without_the_libraries_that_train():
    """The arguments of a run read its prompt, before the libraries are loaded: neither the prompts nor what reads an answer load them."""
    modules = ", ".join(f"drbenchmark.model.decoders.{name}" for name in ("prompts", "shots", *KINDS))
    code = f"import sys, drbenchmark.model.decoders, {modules}; print(sorted(set(sys.modules) & {{'torch', 'transformers', 'datasets', 'tqdm', 'numpy', 'jinja2'}}))"
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.strip() == "[]"


def test_task_names_no_decoder_by_default():
    assert base.Task.decoder is None and base.Task.encoder is None
