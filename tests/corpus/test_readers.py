"""Tests of what reads the files of several corpora: documents with their entities in annotation files, in lists and in tables, and CoNLL files.

The files are small ones, written as the ones of the corpora are: nothing is downloaded.
"""

import pytest

from distributed import classes, document, sentences, table, write

from drbenchmark.corpus import brat, conll


def test_documents_of_a_directory_are_read_with_their_entities(tmp_path):
    """The text files that have an annotation file, in the order of their names, or the ones that are named: what is missing is said."""
    directory = tmp_path / "documents"
    document(directory, "b", "Dolor torácico.\n", [("SINTOMA", "Dolor torácico"), ("OTRO", "torácico")])
    document(directory, "a", "Sin fiebre.\n", [("SINTOMA", "fiebre")], other=["#1\tAnnotatorNotes T1\tuna nota"])
    write(directory / "c.txt", "Un texto sin anotaciones.\n")
    first, second = ("a", "Sin fiebre.\n", [(4, 10, "SINTOMA")]), ("b", "Dolor torácico.\n", [(0, 14, "SINTOMA")])
    assert brat.annotated(str(directory), ("SINTOMA",)) == [first, second] == brat.documents_of(str(directory), ("SINTOMA",))
    assert brat.annotated(str(directory), ("SINTOMA", "OTRO"))[1][2] == [(0, 14, "SINTOMA"), (6, 14, "OTRO")]
    # The documents that are named, once each and in the order of their names
    assert brat.annotated(str(directory), ("SINTOMA",), ["b"]) == [second] and brat.annotated(str(directory), ("SINTOMA",), ["b", "a", "b"]) == [first, second]
    # A text file that has no annotation file is not a document: the first name that is missing is said, with the number of the other ones
    for names, said in ((["a", "c"], "c"), (["z", "a", "c"], "c, and of 1 other document"), (["z", "a", "c", "y"], "c, and of 2 other documents")):
        with pytest.raises(FileNotFoundError) as error:
            brat.annotated(str(directory), ("SINTOMA",), names)
        assert str(error.value) == f"{directory} does not have the text file and the annotation file of {said}"
    # A directory that has no document, whether documents are named or not, and one that is not there
    (tmp_path / "empty").mkdir()
    for place, names, said in ((tmp_path / "empty", None, "has no document"), (directory, [], "has no document"), (tmp_path / "missing", None, "does not exist")):
        with pytest.raises(FileNotFoundError) as error:
            brat.annotated(str(place), ("SINTOMA",), names)
        assert str(error.value) == f"{place} {said}"


def test_documents_that_a_list_names(tmp_path):
    """A corpus whose splits are lists of documents of one directory: a name is on a line, with or without the end of the name of its text file."""
    directory = tmp_path / "documents"
    for name in "abc":
        document(directory, name, f"Caso {name}.\n")
    names = write(tmp_path / "names.txt", "c\n\n a.txt \n")
    assert brat.Listed(str(directory), str(names)).documents(()) == [("a", "Caso a.\n", []), ("c", "Caso c.\n", [])] == brat.documents_of(brat.Listed(str(directory), str(names)), ())
    # A document of the list that the directory does not have, and a list that is not there
    write(names, "a\nd\n")
    with pytest.raises(FileNotFoundError) as error:
        brat.Listed(str(directory), str(names)).documents(())
    assert str(error.value) == f"{directory} does not have the text file and the annotation file of d"
    with pytest.raises(FileNotFoundError) as error:
        brat.Listed(str(directory), str(tmp_path / "missing.txt")).documents(())
    assert str(error.value) == f"{tmp_path}/missing.txt does not exist"


def test_documents_whose_entities_are_in_a_table(tmp_path):
    """Every text file of the directory is a document, with the entities of its lines of the table: the columns are found by their names."""
    texts, entities = tmp_path / "text_files", tmp_path / "entities.tsv"
    for name, text in (("a", "Dolor torácico.\n"), ("b", "Sin fiebre.\n"), ("c", "Nada.\n")):
        write(texts / f"{name}.txt", text)
    # A label that is not read, an entity that has no character, a line that is cut short, and a quotation mark, which is a character as another one
    rows = [("b.txt", "T1", "SINTOMA", 4, 10, '"fiebre'), ("a", "T1", "SINTOMA", 0, 14, "Dolor torácico"), ("a", "T2", "OTRO", 6, 14, "torácico"), ("a", "T3", "SINTOMA", 5, 5, ""), ("a", "T4")]
    expected = [("a", "Dolor torácico.\n", [(0, 14, "SINTOMA")]), ("b", "Sin fiebre.\n", [(4, 10, "SINTOMA")]), ("c", "Nada.\n", [])]
    for columns in (("filename", "mark", "label", "off0", "off1", "span"), ("filename", "ann_id", "label", "start_span", "end_span", "text")):
        table(entities, columns, rows)
        assert brat.Table(str(texts), str(entities)).documents(("SINTOMA",)) == expected == brat.documents_of(brat.Table(str(texts), str(entities)), ("SINTOMA",))
    table(entities, ("label", "off1", "filename", "off0"), [("SINTOMA", 14, "a", 0)])
    assert brat.Table(str(texts), str(entities)).documents(("SINTOMA",)) == [expected[0], ("b", "Sin fiebre.\n", []), expected[2]]
    # A line for a document that has no text file, and a first line that does not name the columns
    table(entities, ("filename", "mark", "label", "off0", "off1", "span"), [("z", "T1", "SINTOMA", 0, 4, "Algo")])
    with pytest.raises(FileNotFoundError) as error:
        brat.Table(str(texts), str(entities)).documents(("SINTOMA",))
    assert str(error.value) == f"{texts} does not have z.txt, a document that {entities} gives entities to"
    for columns, read in ((("document", "label", "start", "end"), "['document', 'label', 'start', 'end']"), ((), "[]")):
        write(entities, "\t".join(columns) + "\n" if columns else "")
        with pytest.raises(ValueError) as error:
            brat.Table(str(texts), str(entities)).documents(("SINTOMA",))
        assert str(error.value) == f"{entities} is not the table of the entities of a corpus: its first line names its columns, a document, a label and two positions, and is {read}"
    # What is not there: the directory of the texts, the table, and a text
    (tmp_path / "empty").mkdir()
    for texts_of, table_of, said in ((tmp_path / "missing", entities, f"{tmp_path}/missing does not exist"), (texts, tmp_path / "missing.tsv", f"{tmp_path}/missing.tsv does not exist"),
                                     (tmp_path / "empty", entities, f"{tmp_path}/empty has no document")):
        with pytest.raises(FileNotFoundError) as error:
            brat.Table(str(texts_of), str(table_of)).documents(("SINTOMA",))
        assert str(error.value) == said


def test_documents_of_the_splits_of_a_corpus_are_made_sentences(tmp_path):
    """The documents of a split are the ones of its place, or of its places in their order, and the sentences are numbered from one split to the next."""
    first, second = tmp_path / "first", tmp_path / "second"
    document(first, "b", "Dos. Tres.\n", [("X", "Tres")])
    document(second, "a", "Uno.\n")
    assert brat.documents_of([str(first), str(second)], ("X",)) == [("b", "Dos. Tres.\n", [(5, 9, "X")]), ("a", "Uno.\n", [])] == brat.documents_of((str(first), [str(second)]), ("X",))
    dataset = brat.corpus_of_splits({"train": [str(first), str(second)], "test": str(second)}, ("X",), "Mine", "mine.zip")
    assert list(dataset) == ["train", "test"] and classes(dataset) == ["O", "B-X", "I-X"]
    assert sentences(dataset) == {"train": [("0", "b", "Dos .", "O O"), ("1", "b", "Tres .", "B-X O"), ("2", "a", "Uno .", "O O")], "test": [("3", "a", "Uno .", "O O")]}
    assert list(dataset["train"].features) == ["id", "document_id", "tokens", "ner_tags"]
    # The splits are the ones that are given, in their order
    given = brat.corpus_of({"validation": [("a", "Uno.\nDos.", [])], "train": [("b", "Tres.", [(0, 4, "X")])]}, ("X",))
    assert sentences(given) == {"validation": [("0", "a", "Uno .", "O O"), ("1", "a", "Dos .", "O O")], "train": [("2", "b", "Tres .", "B-X O")]}
    # What is not where it is expected names the corpus, its split and its archive
    with pytest.raises(FileNotFoundError) as error:
        brat.corpus_of_splits({"train": str(first), "validation": [str(second), str(tmp_path / "missing")]}, ("X",), "Mine", "mine.zip")
    assert str(error.value) == f"{tmp_path}/missing does not exist: the directory of Mine has the documents of its validation set there, as its archive mine.zip unpacks"


def test_character_that_is_never_seen_is_no_word():
    """A byte order mark at the start of a file, a soft hyphen and a control character are no words of a corpus whose splits are given: the entities are where they were."""
    text = "\ufeffHombre de 40 años.\nInter\u00adnado por \x84 fiebre.\n\x00\nSin\ttos\u200b.\n"
    assert brat.seen(text) == " Hombre de 40 años.\nInter nado por   fiebre.\n \nSin\ttos .\n" and len(brat.seen(text)) == len(text)
    # The first entity begins with the byte order mark, and the second one has a soft hyphen: their first word is the first one that is seen
    fragments = [(0, 7, "HUMAN"), (20, 29, "X"), (text.index("fiebre"), text.index("fiebre") + 6, "X")]
    dataset = brat.corpus_of({"train": [("a", text, fragments)]}, ("HUMAN", "X"))
    assert sentences(dataset) == {"train": [("0", "a", "Hombre de 40 años .", "B-HUMAN O O O O"), ("1", "a", "Inter nado por fiebre .", "B-X I-X O B-X O"), ("2", "a", "Sin tos .", "O O O")]}
    # Without this rule, each of these characters is a word, and a line that has nothing else is a sentence: what the two corpora of the benchmark are read with
    as_they_were = [" ".join(words) for words, _ in brat.sentences_of(text, fragments)]
    assert as_they_were == ["\ufeff Hombre de 40 años .", "Inter \u00ad nado por \x84 fiebre .", "\x00", "Sin tos \u200b ."]
    assert [tags for _, tags in brat.sentences_of(text, fragments)][0] == ["B-HUMAN", "I-HUMAN", "O", "O", "O", "O"]
    # A private character, which a font may draw, is a word as a sign is, and the spaces are the ones that they were
    assert brat.seen("\uf0a7 Dolor\u00a0leve\r\n") == "\uf0a7 Dolor\u00a0leve\r\n"


def test_corpus_of_conll_files(tmp_path):
    """One file for each split, which has its sentences and one label for each word: the labels are the ones of the entities of the corpus."""
    files = {"train": str(tmp_path / "train.conll"), "test": str(tmp_path / "test.conll")}
    write(tmp_path / "train.conll", "Dolor B-Disease\nlumbar I-Disease\n\nSin\tO\nfiebre\tO\n")
    write(tmp_path / "test.conll", "HTA B-Disease\n")
    dataset = conll.corpus(files, ("Disease", "Medication"), "Mine")
    assert list(dataset) == ["train", "test"] and list(dataset["train"].features) == ["id", "tokens", "ner_tags"]
    assert classes(dataset) == ["O", "B-Disease", "I-Disease", "B-Medication", "I-Medication"]
    assert sentences(dataset) == {"train": [("0", None, "Dolor lumbar", "B-Disease I-Disease"), ("1", None, "Sin fiebre", "O O")], "test": [("2", None, "HTA", "B-Disease")]}
    # A label that is not one of the corpus, and a file that is not there
    for content, said in (("HTA B-Otro\n", "B-Otro is"), ("crónica I-Otro\nHTA B-Otro\n", "B-Otro, I-Otro are")):
        write(tmp_path / "test.conll", content)
        with pytest.raises(ValueError) as error:
            conll.corpus(files, ("Disease",), "Mine")
        assert str(error.value) == f"{tmp_path}/test.conll: {said} not among the labels of Mine, which are O, B-Disease, I-Disease"
    with pytest.raises(FileNotFoundError) as error:
        conll.corpus({"train": files["train"], "validation": str(tmp_path / "dev.conll")}, ("Disease",), "Mine")
    assert str(error.value) == f"{tmp_path}/dev.conll does not exist: the directory of Mine has the file of its validation set there"


def test_split_that_has_no_sentence_is_refused(tmp_path):
    """A split whose documents have no word, or whose file has no line, is said with its name: the library would refuse it in its own words."""
    with pytest.raises(ValueError) as error:
        brat.corpus_of({"train": [("a", "Uno.", [])], "test": [("b", "\n", [])]}, ("X",))
    assert str(error.value) == "The test set has no sentence: no document of this split has a word"
    with pytest.raises(ValueError) as error:
        brat.corpus_of({"train": [("a", "Uno.", [])], "validation": []}, ("X",))
    assert str(error.value) == "The validation set has no sentence: no document of this split has a word"
    files = {split: str(write(tmp_path / f"{split}.conll", content)) for split, content in (("train", "Uno O\n. O\n"), ("test", "\n"))}
    with pytest.raises(ValueError) as error:
        conll.corpus(files, ("X",), "Mine")
    assert str(error.value) == f"{tmp_path}/test.conll has no sentence: it is the file of the test set of Mine"
    # A corpus that is split by what its documents are named: three splits are expected of it
    document(tmp_path / "documents", "a", "Uno.\n")
    with pytest.raises(ValueError) as error:
        brat.corpus(str(tmp_path / "documents"), ("X",), lambda names: {name: "train" for name in names})
    assert str(error.value) == "The validation set has no sentence: no document of this split has a word"
