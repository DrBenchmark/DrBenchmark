"""Tests of `drbenchmark.model.decoders`: the prompts of a task, what a decoder is given for one, and how its answer is read.

No run is done here: the runs of the tasks with a small decoder are in `tests/train/test_decoders.py`.
"""

import subprocess
import sys

import pytest

import synthetic
from helpers import ALL_TASKS, REPO, Task, load_module

from drbenchmark.model import decoders
from drbenchmark.model.decoders import multiple_choice, prompts, sequence_classification
from drbenchmark.task import base
from drbenchmark.task import multiple_choice as questions
from drbenchmark.task import sequence_classification as classes

# The modules of the package that read an answer: one for each kind of task that a decoder answers
KINDS = ("multiple_choice", "sequence_classification")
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
    assert sorted(task.name for task in WITH_PROMPTS) == [
        "cas-cls", "deft2020-cls", "diamed-cls", "essai-cls", "frbmedqa-mcqa", "frenchmedmcqa-cls", "frenchmedmcqa-mcqa", "medexpqa-mcqa",
        "mediqal-mcqa_mcqm", "mediqal-mcqa_mcqu", "parhaf-cls", "pxcorpus-cls",
    ]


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
    assert module.__name__ == f"drbenchmark.model.decoders.{defined.decoder}" and callable(module.read)
    # The questions whose answers have letters are answered by their letters, and the other tasks by the name of a class
    assert (defined.decoder == "multiple_choice") == isinstance(defined, questions.Task)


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
                value = " ".join(example[column]) if kind == "words" else example[column]
                assert all(part.strip() in asked for part in value.split("|")), (prompt.name, column)
            assert "{{" not in asked and "{%" not in asked and "\n\n\n" not in asked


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
        references = {example[defined.id_column]: defined.reference(example, labels, train.features) for example in train}
        assert len(shown) == len(train) == len({example["identifier"] for example in shown})
        for example in shown:
            assert decoders.of(defined).read(defined, example["answer"], labels) == references[example["identifier"]]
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
    modules = ", ".join(f"drbenchmark.model.decoders.{name}" for name in ("prompts", *KINDS))
    code = f"import sys, drbenchmark.model.decoders, {modules}; print(sorted(set(sys.modules) & {{'torch', 'transformers', 'datasets', 'tqdm', 'numpy', 'jinja2'}}))"
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.strip() == "[]"


def test_task_names_no_decoder_by_default():
    assert base.Task.decoder is None and base.Task.encoder is None
