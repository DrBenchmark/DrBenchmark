"""Tests of what the script of a recipe states: its task.

A script creates its task in a line `TASK = ...`, with what is specific to it. What a
model reads for an example is built by the task, in one place: these tests give examples
to the tasks, without any training.
"""

import pytest

import conftest
import synthetic
from helpers import ALL_TASKS, Task, load_module


def task_ids(task):
    return task.name


def task_of(name):
    """The task that the script of a task of the benchmark creates."""
    task = Task(name)
    return load_module("drbenchmark_script_of_" + name.replace("-", "_"), task.scripts_dir / task.script).TASK


@pytest.fixture(scope="module")
def tokenizer(tiny_drbert):
    """A tokenizer whose special tokens are the ones that the scripts write in their texts: <s> and </s>."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tiny_drbert)


@pytest.fixture(scope="module")
def bert_tokenizer(tiny_bert):
    """A tokenizer that splits three words into two sub-tokens."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tiny_bert)


@pytest.fixture(scope="module")
def token_classification():
    """The module that has what an encoder does for the tasks that label words: the one that such a task names."""
    from drbenchmark.model import encoders

    return encoders.of(task_of("cas-pos"))


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_training_script_defines_its_task(task):
    """A script states its task in one line, and only trains when it is started."""
    lines = (task.scripts_dir / task.script).read_text().splitlines()
    assert sum(line.startswith("TASK = ") for line in lines) == 1
    assert lines[-2:] == ["if __name__ == '__main__':", "    TASK.train()"]


@pytest.mark.parametrize("task", ALL_TASKS, ids=task_ids)
def test_task_names_the_columns_that_its_model_reads(task):
    """They are columns of the dataset of the task: the words of a sentence, or a text."""
    defined = task_of(task.name)
    assert isinstance(defined.kind, str) and defined.kind
    assert hasattr(defined.model_class, "from_pretrained")

    example = synthetic.dataset_of(task.recipe, task.subset)["train"][0]
    assert defined.inputs
    for column, kind in defined.inputs.items():
        value = example[column]
        if kind == "words":
            assert isinstance(value, list) and all(isinstance(word, str) for word in value), column
        else:
            assert kind == "text" and isinstance(value, str), column


QUESTION = {"question": "q", "answer_a": "a", "answer_b": "b", "answer_c": "c", "answer_d": "d", "answer_e": "e"}


@pytest.mark.parametrize("task_name, example, text", [
    # The words of a sentence are joined
    ("cas-cls", {"tokens": ["pas", "de", "toux"]}, "pas de toux"),
    ("pxcorpus-cls", {"tokens": ["pas", "de", "toux"]}, "pas de toux"),
    # The stop words are removed from the text, which is put in lower case
    ("diamed-cls", {"clinical_case": "Le patient présente une toux , sans fièvre"}, "patient présente toux fièvre"),
    # Several texts are joined with the special tokens of the model
    ("deft2020-cls", {"source": "s", "cible_1": "a", "cible_2": "b", "cible_3": "c"}, "<s> s </s> (1) a </s> (2) b </s> (3) c </s>"),
    ("frenchmedmcqa-cls", QUESTION, "<s> q </s> a </s> b </s> c </s> d </s> e </s>"),
    ("frenchmedmcqa-mcqa", QUESTION, "<s> q </s> a </s> b </s> c </s> d </s> e </s>"),
    # The clinical case that a question is about is written before it, for a question that has one
    ("mediqal-mcqa_mcqu", {**QUESTION, "clinical_case": "un cas"}, "<s> un cas q </s> a </s> b </s> c </s> d </s> e </s>"),
    ("mediqal-mcqa_mcqm", {**QUESTION, "clinical_case": ""}, "<s> q </s> a </s> b </s> c </s> d </s> e </s>"),
    # A question that has four answers has an empty fifth one
    ("medexpqa-mcqa", {**QUESTION, "answer_e": ""}, "<s> q </s> a </s> b </s> c </s> d </s>  </s>"),
    # The candidates of a question come after their numbers, and the missing entity is the token of a masked word
    ("frbmedqa-mcqa", {"question": "le @placeholder et l'hypoderme", "candidates": "Peau | Derme", "passage": "Un passage."},
     "<s> le <mask> et l'hypoderme </s> 0 : Peau </s> 1 : Derme </s> Un passage. </s>"),
    # The text of a report, as the corpus has it
    ("parhaf-cls", {"text": "Monsieur X est hospitalisé."}, "Monsieur X est hospitalisé."),
    ("clister-regr", {"text_1": "une toux", "text_2": "une fièvre"}, "<s> une toux </s>  une fièvre </s>"),
    ("deft2020-regr", {"source": "une toux", "cible": "une fièvre"}, "<s> une toux </s>  une fièvre </s>"),
])
def test_text_that_a_model_reads(task_name, example, text, tokenizer):
    """Each task builds its text in its own way: `encode` is where it is done."""
    encoded = task_of(task_name).encode(example, tokenizer, 512, "some/model")
    assert encoded["text"] == text
    assert encoded["inputs"] == dict(tokenizer(text, truncation=True, max_length=512, padding="do_not_pad"))


def test_texts_are_joined_with_the_tokens_that_a_tokenizer_has(tokenizer, bert_tokenizer):
    """The tokenizer of EuroBERT has neither [CLS] nor [SEP]: its token that begins a text and the one that ends it are written, and not the word None."""
    from transformers import PreTrainedTokenizerFast

    from drbenchmark.task import base

    like_eurobert = PreTrainedTokenizerFast(
        tokenizer_object=conftest.byte_level_tokenizer().backend_tokenizer,
        bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>", pad_token="<|pad|>", mask_token="<|mask|>",
    )
    assert (like_eurobert.cls_token, like_eurobert.sep_token) == (None, None)
    assert base.tokens_of_a_text(like_eurobert) == ("<|begin_of_text|>", "<|end_of_text|>", "<|end_of_text|>")
    texts = {
        "clister-regr": ({"text_1": "une toux", "text_2": "une fièvre"}, "<|begin_of_text|> une toux <|end_of_text|>  une fièvre <|end_of_text|>"),
        "deft2020-regr": ({"source": "une toux", "cible": "une fièvre"}, "<|begin_of_text|> une toux <|end_of_text|>  une fièvre <|end_of_text|>"),
        "deft2020-cls": ({"source": "s", "cible_1": "a", "cible_2": "b", "cible_3": "c"},
                         "<|begin_of_text|> s <|end_of_text|> (1) a <|end_of_text|> (2) b <|end_of_text|> (3) c <|end_of_text|>"),
        "frenchmedmcqa-cls": (QUESTION, "<|begin_of_text|> q <|end_of_text|> a <|end_of_text|> b <|end_of_text|> c <|end_of_text|> d <|end_of_text|> e <|end_of_text|>"),
        "frenchmedmcqa-mcqa": (QUESTION, "<|begin_of_text|> q <|end_of_text|> a <|end_of_text|> b <|end_of_text|> c <|end_of_text|> d <|end_of_text|> e <|end_of_text|>"),
        "mediqal-mcqa_mcqu": ({**QUESTION, "clinical_case": "un cas"},
                              "<|begin_of_text|> un cas q <|end_of_text|> a <|end_of_text|> b <|end_of_text|> c <|end_of_text|> d <|end_of_text|> e <|end_of_text|>"),
        "frbmedqa-mcqa": ({"question": "le @placeholder", "candidates": "Peau | Derme", "passage": "Un passage."},
                          "<|begin_of_text|> le <|mask|> <|end_of_text|> 0 : Peau <|end_of_text|> 1 : Derme <|end_of_text|> Un passage. <|end_of_text|>"),
    }
    for task_name, (example, text) in texts.items():
        encoded = task_of(task_name).encode(example, like_eurobert, 512, "some/model")
        assert encoded["text"] == text and "None" not in encoded["text"], task_name
        assert encoded["inputs"] == dict(like_eurobert(text, truncation=True, max_length=512, padding="do_not_pad"))

    # The tokens of the models of the paper are written as since the first scripts: a BERT tokenizer has no token that ends a text
    assert base.tokens_of_a_text(tokenizer) == ("<s>", "</s>", "</s>")
    assert base.tokens_of_a_text(bert_tokenizer) == ("[CLS]", "[SEP]", None)
    assert task_of("clister-regr").encode(texts["clister-regr"][0], bert_tokenizer, 512, "some/model")["text"] == "[CLS] une toux [SEP]  une fièvre None"
    # A tokenizer that has a token of each kind keeps its own, whatever its other ones
    both = PreTrainedTokenizerFast(tokenizer_object=conftest.byte_level_tokenizer().backend_tokenizer, cls_token="[CLS]", sep_token="[SEP]",
                                   bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>")
    assert base.tokens_of_a_text(both) == ("[CLS]", "[SEP]", "<|end_of_text|>")


@pytest.mark.parametrize("task_name, column", [("morfitt-cls", "abstract"), ("deft2021-cls", "text")])
def test_text_of_a_dataset_is_read_as_it_is(task_name, column, tokenizer):
    encoded = task_of(task_name).encode({column: "une toux sans fièvre"}, tokenizer, 512, "some/model")
    assert encoded == {"inputs": dict(tokenizer("une toux sans fièvre", truncation=True, max_length=512, padding="do_not_pad"))}


@pytest.mark.parametrize("task_name, example", [
    ("cas-cls", {"tokens": ["le", "patient", "présente", "une", "toux"]}),
    ("morfitt-cls", {"abstract": "le patient présente une toux"}),
    ("clister-regr", {"text_1": "le patient présente", "text_2": "une toux"}),
])
def test_text_is_cut_at_the_length_that_is_given(task_name, example, tokenizer):
    task = task_of(task_name)
    whole = task.encode(example, tokenizer, 512, "some/model")["inputs"]["input_ids"]
    cut = task.encode(example, tokenizer, 4, "some/model")["inputs"]["input_ids"]
    # The last token is the one that the tokenizer adds
    assert len(whole) > 4 and cut == whole[:3] + whole[-1:]


def test_words_that_a_model_reads(bert_tokenizer, tiny_bert):
    """The words of a sentence are given to the tokenizer as they are: it says which word each sub-token comes from."""
    task = task_of("quaero-ner_emea")
    words = ["douleur", "thoracique", "aiguë"]
    encoded = task.encode({"tokens": words}, bert_tokenizer, 512, str(tiny_bert))
    assert encoded["inputs"] == {name: values[0] for name, values in bert_tokenizer([words], is_split_into_words=True).items()}
    assert (encoded["word_ids"], encoded["words"]) == ([None, 0, 1, 1, 2, None], 3)
    # A sentence that is too long loses its last words
    assert task.encode({"tokens": words}, bert_tokenizer, 4, str(tiny_bert))["word_ids"] == [None, 0, 1, None]


def test_words_are_tokenized_one_by_one_for_flaubert(token_classification, tiny_flaubert, bert_tokenizer, tiny_bert, caplog):
    """The tokenizer of FlauBERT does not say which word a sub-token comes from: the words are given to it one by one."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_flaubert)
    sentences = [["le", "patient"], ["toux"]]
    # The tiny tokenizer splits a word into its letters
    inputs, word_ids = token_classification.tokenize(tokenizer, sentences, 512, "flaubert/flaubert_base_cased")
    assert word_ids == [[None, 0, 0, 1, 1, 1, 1, 1, 1, 1, None], [None, 0, 0, 0, 0, None]]
    assert list(inputs) == ["input_ids"] and [len(ids) for ids in inputs["input_ids"]] == [11, 6]
    first, last = tokenizer("<s>")["input_ids"][1], tokenizer("</s>")["input_ids"][1]
    assert all((ids[0], ids[-1]) == (first, last) for ids in inputs["input_ids"])
    assert inputs["input_ids"][1][1:-1] == tokenizer("toux")["input_ids"][1:-1]

    # A sentence that is too long is cut, and keeps its last token
    cut, cut_word_ids = token_classification.tokenize(tokenizer, sentences, 6, "flaubert/flaubert_base_cased")
    assert cut_word_ids == [[None, 0, 0, 1, 1, None], [None, 0, 0, 0, 0, None]]
    assert cut["input_ids"][0] == inputs["input_ids"][0][:5] + [last]
    # Without a length, the one of the tokenizer
    assert token_classification.tokenize(tokenizer, sentences, None, "flaubert/flaubert_base_cased")[1] == word_ids
    # A long sentence is cut as the other ones, without a message in the log of the run: its number of sub-tokens alone said nothing
    long = [["patient"] * 100]
    with caplog.at_level("DEBUG"):
        _, long_word_ids = token_classification.tokenize(tokenizer, long, 512, "flaubert/flaubert_base_cased")
    assert len(long_word_ids[0]) == 512 and long_word_ids[0][-2] == 72 and caplog.messages == []

    # The other models have a tokenizer that says it: the words of a sentence are given together
    inputs, word_ids = token_classification.tokenize(bert_tokenizer, [["douleur", "thoracique"], ["toux"]], 512, str(tiny_bert))
    assert word_ids == [[None, 0, 1, 1, None], [None, 0, None]]
    assert set(inputs) == {"input_ids", "token_type_ids", "attention_mask"}


@pytest.mark.parametrize("after_a_split, of_roberta", [(False, False), (True, False), (False, True)], ids=["as ModernBERT", "as EuroBERT", "as RoBERTa"])
def test_words_are_split_as_in_their_sentence_by_a_byte_level_tokenizer(after_a_split, of_roberta, token_classification):
    """For such a tokenizer, `patient` after a space is the token `Ġpatient`, and `patient` alone is another thing: the words are given with their spaces."""
    tokenizer = conftest.byte_level_tokenizer(after_a_split=after_a_split, of_roberta=of_roberta)
    words = ["le", "patient", "présente", "une", "douleur", "thoracique", "."]
    assert token_classification.reads_the_space_before_a_word(tokenizer)

    inputs, word_ids = token_classification.tokenize(tokenizer, [words, ["toux"]], 512, "some/model")
    in_the_text = tokenizer(" ".join(words))
    assert inputs["input_ids"][0] == in_the_text["input_ids"] and inputs["attention_mask"][0] == in_the_text["attention_mask"]
    # A word after a space is one token. The first word of a text has none before it, and the full stop is not a word of the vocabulary
    assert tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]) == [
        "[CLS]", "l", "e", "Ġpatient", "ĠprÃ©sente", "Ġune", "Ġdouleur", "Ġthoracique", "Ġ", ".", "[SEP]"]
    assert word_ids == [[None, 0, 0, 1, 2, 3, 4, 5, 6, 6, None], [None, 0, 0, 0, 0, None]]
    if of_roberta:
        # The class of RoBERTa refuses words that are already split, since it adds no space before them: it is given them with their spaces,
        # and is as it was afterwards
        with pytest.raises(AssertionError, match="add_prefix_space=True to use it with pretokenized inputs"):
            tokenizer([words], is_split_into_words=True)
        assert tokenizer.add_prefix_space is False and type(tokenizer).__name__ == "RobertaTokenizerFast"
    else:
        # Given as they are, the words would be split into their letters: what the model seldom read
        alone = tokenizer([words], is_split_into_words=True)["input_ids"][0]
        assert len(alone) == 2 + sum(len(word.encode("utf-8")) for word in words) and alone != inputs["input_ids"][0]

    # What the command that predicts gives to the model is built in the same way, and a sentence that is too long loses its last words
    task = task_of("cas-pos")
    encoded = task.encode({"tokens": words}, tokenizer, 512, "some/model")
    assert (encoded["inputs"]["input_ids"], encoded["word_ids"], encoded["words"]) == (inputs["input_ids"][0], word_ids[0], 7)
    assert token_classification.tokenize(tokenizer, [words], 5, "some/model")[1] == [[None, 0, 0, 1, None]]
    # A word that is empty stays empty: it has no sub-token
    assert token_classification.with_their_spaces(["le", "", "patient"]) == ["le", "", " patient"]
    assert token_classification.tokenize(tokenizer, [["le", "", "patient"]], 512, "some/model")[1] == [[None, 0, 0, 2, None]]
    assert token_classification.with_their_spaces([]) == [] and token_classification.tokenize(tokenizer, [[]], 512, "some/model")[1] == [[None, None]]


def test_words_are_given_as_they_are_to_the_other_tokenizers(token_classification, bert_tokenizer, tokenizer, tiny_bert, tiny_flaubert):
    """A tokenizer that splits a word alone as in a text is given the words as they are: what a run of the models of the paper read does not change."""
    from transformers import AutoTokenizer

    words = ["le", "patient", "présente", "une", "douleur", "thoracique"]
    # WordPiece, a sentencepiece model that writes `▁` before each word, a byte-level one that adds the space itself, and one that is written in Python
    with_its_space = conftest.byte_level_tokenizer(add_prefix_space=True)
    for other in (bert_tokenizer, tokenizer, with_its_space, AutoTokenizer.from_pretrained(tiny_flaubert)):
        assert not token_classification.reads_the_space_before_a_word(other), type(other).__name__
    for other in (bert_tokenizer, tokenizer, with_its_space):
        inputs, word_ids = token_classification.tokenize(other, [words], 512, str(tiny_bert))
        given_as_they_are = other([words], truncation=True, max_length=512, padding="do_not_pad", is_split_into_words=True)
        assert dict(inputs) == dict(given_as_they_are) and word_ids == [given_as_they_are.word_ids(batch_index=0)]
    # The one that adds the space itself writes it before the first word too
    assert with_its_space.convert_ids_to_tokens(with_its_space([words], is_split_into_words=True)["input_ids"][0])[1:3] == ["Ġle", "Ġpatient"]

    class Given:
        """A tokenizer that keeps what it is given: one that says nothing of itself, or the byte-level one of a library that has no word for the space that it adds."""

        def __init__(self, backend_tokenizer=None):
            self.backend_tokenizer, self.given = backend_tokenizer, None

        def __call__(self, sentences, **options):
            self.given = (sentences, options)
            return "what it makes of them"

    # The words are given as they are, and not with spaces that the tokenizer would have to remove
    other = Given()
    assert token_classification.split_into_words(other, [words[:2], []], max_length=8) == "what it makes of them"
    assert other.given == ([["le", "patient"], []], {"is_split_into_words": True, "max_length": 8})
    # A byte-level tokenizer is given the spaces, and nothing is said to one that has no `add_prefix_space`: it is as it was afterwards
    bare = Given(conftest.byte_level_tokenizer().backend_tokenizer)
    assert token_classification.split_into_words(bare, [words[:3]]) == "what it makes of them"
    assert bare.given == ([["le", " patient", " présente"]], {"is_split_into_words": True}) and not hasattr(bare, "add_prefix_space")
    # A tokenizer without a state that can be read is one that is given the words as they are
    assert not token_classification.reads_the_space_before_a_word(object())


def test_labels_of_the_sub_tokens(token_classification):
    word_ids = [None, 0, 0, 1, 2, 2, None]
    # A word gives its label to its first sub-token
    assert token_classification.align_labels([3, 5, 7], word_ids, False) == [-100, 3, -100, 5, 7, -100, -100]
    # With FlauBERT, to all of them
    assert token_classification.align_labels([3, 5, 7], word_ids, True) == [-100, 3, 3, 5, 7, 7, -100]


def test_label_of_a_word_is_the_one_of_its_first_sub_token(token_classification):
    """What a model is scored on, and what the command that predicts shows: one label per word, whatever the number of its sub-tokens and whatever they learnt."""
    # Two tokens that the tokenizer adds, and three words: the second one has one sub-token, the other ones two
    word_ids = [None, 0, 0, 1, 2, 2, None]
    logits = [[0, 0, 9], [9, 0, 0], [0, 9, 0], [0, 9, 0], [9, 0, 0], [0, 0, 9], [0, 0, 9]]
    names = ["B-DISO", "I-DISO", "O"]
    assert token_classification.decode(None, logits, {"word_ids": word_ids, "words": 3}, names) == ["B-DISO", "I-DISO", "B-DISO"]
    # A word that the model did not read, after the place where the sentence is cut, is outside of everything
    assert token_classification.decode(None, logits[:4], {"word_ids": word_ids[:4], "words": 4}, names) == ["B-DISO", "I-DISO", "O", "O"]
    # The labels that are scored are at the same places: the first sub-token of each word, for FlauBERT as for the other models
    scored = token_classification.align_labels([0, 1, 0], word_ids, False)
    assert scored == [-100, 0, -100, 1, 0, -100, -100]
    assert [names[row.index(9)] for row, label in zip(logits, scored) if label != -100] == ["B-DISO", "I-DISO", "B-DISO"]
    # The models that are given their words one by one are named once, where nothing that trains is loaded
    from drbenchmark.model import encoders
    assert token_classification.word_by_word is encoders.word_by_word


def test_flaubert_learns_the_label_of_every_sub_token_and_is_scored_on_the_one_of_the_first(token_classification, tiny_flaubert, bert_tokenizer, tiny_bert):
    """What a model learns is not what it is scored on: each sub-token of a word learns its label with FlauBERT, as in the first scripts, and one label per word is scored."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_flaubert)
    examples = {"tokens": [["le", "patient"], ["toux"]], "ner_tags": [[3, 5], [7]]}
    learnt, scored = token_classification.labelling(tokenizer, "ner_tags", 512, "flaubert/flaubert_base_cased")
    # The tiny tokenizer splits a word into its letters
    assert learnt(examples)["labels"] == [[-100, 3, 3, 5, 5, 5, 5, 5, 5, 5, -100], [-100, 7, 7, 7, 7, -100]]
    assert scored(examples)["labels"] == [[-100, 3, -100, 5, -100, -100, -100, -100, -100, -100, -100], [-100, 7, -100, -100, -100, -100]]
    # The model reads the same sub-tokens to learn and to be scored
    assert learnt(examples)["input_ids"] == scored(examples)["input_ids"] and [len(ids) for ids in scored(examples)["input_ids"]] == [11, 6]
    # A sentence that is cut: the labels of the sub-tokens that are read
    cut_learnt, cut_scored = token_classification.labelling(tokenizer, "ner_tags", 6, "flaubert/flaubert_base_cased")
    assert cut_learnt(examples)["labels"][0] == [-100, 3, 3, 5, 5, -100] and cut_scored(examples)["labels"][0] == [-100, 3, -100, 5, -100, -100]

    # The tokenizer of another model says the word of a sub-token: a word gives its label to its first sub-token, to learn and to be scored
    learnt, scored = token_classification.labelling(bert_tokenizer, "ner_tags", 512, str(tiny_bert))
    examples = {"tokens": [["douleur", "thoracique"], ["toux"]], "ner_tags": [[3, 5], [7]]}
    assert learnt(examples)["labels"] == scored(examples)["labels"] == [[-100, 3, 5, -100, -100], [-100, 7, -100]]
    assert dict(learnt(examples)) == dict(scored(examples))


def test_class_of_a_question_is_the_set_of_its_right_answers():
    """FrenchMedMCQA: a question has several right answers among five, and the model one class for each set of answers."""
    task = task_of("frenchmedmcqa-mcqa")
    features = synthetic.dataset_of("frenchmedmcqa", None)["train"].features
    assert len(task.labels) == len(set(task.labels)) == 31
    # The answers b and a, in the order of the dataset
    assert task.labels[task.target({"correct_answers": [1, 0]}, task.labels, features)] == "ab"
    assert task.labels[task.target({"correct_answers": [4]}, task.labels, features)] == "e"

    # The scores of the task: the part of the answers that are right, and the questions that are entirely right
    assert task.metrics(["ab", "c", "a"], ["ab", "d", "ab"], task.labels) == {"hamming_score": 0.5, "exact_match": 1 / 3}
    # The classes of the task are the ones of its first runs, in their order: the outputs of the models that were kept
    assert task.labels[:6] == ["c", "a", "e", "d", "b", "be"] and task.labels[-1] == "abcde"
    assert type(task).__module__ == "drbenchmark.task.multiple_choice" and task.kind == "multiple-choice question answering"


def test_task_of_the_questions_whose_answers_are_chosen(tokenizer):
    """The task of the package: its classes are the sets of answers that it is given, and its text the question with its answers."""
    from drbenchmark.task import multiple_choice

    assert multiple_choice.sets_of_answers(("a", "b", "c")) == ["a", "b", "c", "ab", "ac", "bc", "abc"]
    assert multiple_choice.sets_of_answers(("a", "b", "c"), least=2) == ["ab", "ac", "bc", "abc"]
    assert (len(multiple_choice.sets_of_answers()), len(multiple_choice.sets_of_answers(least=2))) == (31, 26)

    question = {"question": "q", "case": "c", **{f"answer_{letter}": letter.upper() for letter in "abcde"}}
    assert multiple_choice.question_and_answers(question, tokenizer) == "<s> q </s> A </s> B </s> C </s> D </s> E </s>"
    assert multiple_choice.question_and_answers(question, tokenizer, letters="ab") == "<s> q </s> A </s> B </s>"
    # A text that comes with the question is written before it, for an example that has one
    assert multiple_choice.question_and_answers(question, tokenizer, before="case") == "<s> c q </s> A </s> B </s> C </s> D </s> E </s>"
    for missing in ("", None):
        assert multiple_choice.question_and_answers({**question, "case": missing}, tokenizer, before="case") == "<s> q </s> A </s> B </s> C </s> D </s> E </s>"

    task = multiple_choice.Task("DrBenchmark/Questions", build_text=multiple_choice.question_and_answers, inputs={"question": "text"},
                                labels=multiple_choice.sets_of_answers(least=2))
    assert task.label_names(None) == task.labels and len(task.labels) == 26 and task.label_column == "correct_answers"
    # The right answers are letters in a file, and numbers in a dataset: the letters of the task when the dataset does not name them
    assert task.reference({"correct_answers": "B, a"}, task.labels) == "ab"
    assert task.reference({"correct_answers": [4, 2]}, task.labels) == "ce"
    assert task.labels[task.target({"correct_answers": [0, 1, 2, 3, 4]}, task.labels, None)] == "abcde"
    # A set of answers that is not a class of the task
    with pytest.raises(ValueError):
        task.target({"correct_answers": [0]}, task.labels, None)
    scores, references, predictions = task.results([0, 25], [0, 1], task.labels)
    assert (references, predictions) == (["ab", "abcde"], ["ab", "ac"])
    assert scores == {"hamming_score": pytest.approx(0.7), "exact_match": 0.5}
