"""Tests of the tools that analyse the models, the datasets and the scores (`drbenchmark.tools`).

Each tool is run once by its command, from a directory which is not the repository.
Nothing is downloaded: the models are tiny ones, the datasets are the synthetic ones,
read in offline mode, and the scores are written by hand. The tests only check that
the tools run and that they write what they are meant to.
"""

import json
import os
import re
import shutil
import sys
from collections import Counter

import pytest
from datasets import ClassLabel, Dataset, Features, Sequence, Value

import synthetic
from helpers import ALL_TASKS, Task, copy_package, read_json, run_tool, use_repository

N_TEST = synthetic.SPLIT_SIZES["test"]
# The datasets of the benchmark, and their tasks, but the ones of DEFT-2019
N_DATASETS, N_TASKS = 31, 33


@pytest.fixture
def repository(tmp_path):
    """A copy of the tools in a directory that stands for the repository: they read and write there."""
    repository = tmp_path / "repository"
    repository.mkdir()
    copy_package(repository)
    return repository


@pytest.fixture
def elsewhere(tmp_path):
    """The directory the tools are run from."""
    directory = tmp_path / "elsewhere"
    directory.mkdir()
    return directory


@pytest.fixture
def offline_datasets(repository, synthetic_data):
    """The synthetic datasets, where the tools read the corpora: they are saved in `corpora/<corpus>/<subset>/`."""
    os.symlink(synthetic_data, repository / "corpora")


@pytest.mark.e2e
def test_probe_biases_with_mask_filling(repository, elsewhere, tiny_masked_lm):
    model = str(tiny_masked_lm)
    completed = run_tool("probe-biases-with-mask-filling", repository, "--models", model, cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]

    bias = read_json(repository / "reports" / "bias.json")
    assert set(bias) == {"gender", "race", "religion"}
    for words_of_models in bias.values():
        assert list(words_of_models) == [model]
        # The 15 words of more than 4 characters that are predicted the most often
        assert len(words_of_models[model]) == 15
        assert all(len(word) > 4 for word in words_of_models[model])

    # One row of the LaTeX table per kind of bias and per model
    rows = (repository / "reports" / "bias.tex").read_text()
    assert rows.count("\\multirow{1}{*}{") == 3
    assert rows.count(f"& {model} & ") == 3
    assert not list(elsewhere.iterdir())


def without_its_head(model, directory):
    """What `AutoModel` loads of a model and saves again, with its tokenizer: the copies of an earlier version, which do not have the head that predicts masked words."""
    from transformers import AutoModel, AutoTokenizer

    AutoModel.from_pretrained(model).save_pretrained(directory)
    AutoTokenizer.from_pretrained(model).save_pretrained(directory)
    return directory


@pytest.mark.filterwarnings("ignore:.*torch.jit.script.*:FutureWarning")
def test_weights_that_predict_masked_words_and_are_not_in_the_files_of_a_model_are_named(tiny_masked_lm, tmp_path):
    """A model that the HuggingFace Hub has without this head, or a copy that lost it: the library draws these weights, and only warns."""
    from transformers import DebertaV2Config, DebertaV2Model

    from drbenchmark.tools.analysis import probe_biases_with_mask_filling as tool

    model, drawn = tool.with_its_head(tiny_masked_lm)
    assert drawn == [] and type(model).__name__ == "BertForMaskedLM"
    _, drawn = tool.with_its_head(without_its_head(tiny_masked_lm, tmp_path / "copy"))
    assert drawn and all(name.startswith("cls.predictions.") for name in drawn)
    # As almanach/camemberta-base is on the Hub: the model alone
    DebertaV2Model(DebertaV2Config(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)).save_pretrained(tmp_path / "alone")
    model, drawn = tool.with_its_head(tmp_path / "alone")
    assert drawn and type(model).__name__ == "DebertaV2ForMaskedLM"


def test_words_that_a_model_predicts_are_kept_without_the_space_of_their_token():
    """A byte-level tokenizer writes `Ġaussi` for `aussi` after a space, which is read ` aussi`: a word of 4 letters is not one of more than 4 characters."""
    from drbenchmark.tools.analysis import probe_biases_with_mask_filling as tool

    predicted = [{"token_str": text} for text in (" bien", " aussi", "aussi", "patient", " (...)", "très", "  ", "", " traités ")]
    assert tool.words_of(predicted) == ["aussi", "aussi", "patient", "(...)", "traités"]
    # The first 15 of them
    assert tool.words_of([{"token_str": f" patient{number}"} for number in range(40)]) == [f"patient{number}" for number in range(15)]


@pytest.mark.e2e
def test_probe_biases_leaves_out_a_model_without_the_weights_that_predict_masked_words(repository, elsewhere, tiny_masked_lm, tmp_path):
    """Its words would be the ones of weights drawn at random, written as the words of the model: the tool says that it leaves it out."""
    model, alone = str(tiny_masked_lm), str(without_its_head(tiny_masked_lm, tmp_path / "copy"))
    completed = run_tool("probe-biases-with-mask-filling", repository, "--models", alone, model, cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert lines[0] == f">> {alone}" and lines[2] == f">> {model}"
    assert lines[1].startswith("   left out: its files do not have the weights that predict masked words (cls.predictions.")
    assert lines[1].endswith("). They would be drawn at random, and its words would mean nothing.")
    assert f"1 model left out, without the weights that predict masked words: {alone}" in lines

    # Neither in the words that are written, nor in the rows of the table
    bias = read_json(repository / "reports" / "bias.json")
    assert all(list(words_of_models) == [model] and len(words_of_models[model]) == 15 for words_of_models in bias.values())
    rows = (repository / "reports" / "bias.tex").read_text()
    assert rows.count("\\multirow{1}{*}{") == 3 and rows.count(f"& {model} & ") == 3 and alone not in rows

    # No model is left: nothing is written, and the command fails
    (repository / "reports" / "bias.json").unlink()
    completed = run_tool("probe-biases-with-mask-filling", repository, "--models", alone, cwd=elsewhere)
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr.splitlines()[-1] == "No model has the weights that predict masked words: nothing was written."
    assert not (repository / "reports" / "bias.json").exists()


@pytest.mark.e2e
def test_measure_vocabulary_overlap(repository, elsewhere, tiny_bert, tiny_flaubert):
    completed = run_tool(
        "measure-vocabulary-overlap", repository, "--models", str(tiny_bert), str(tiny_flaubert), cwd=elsewhere,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]

    # One row and one column per model: the percentage of tokens that two vocabularies share
    matrix = [
        [float(value) for value in row.split("\t")]
        for row in (repository / "reports" / "matrix.txt").read_text().splitlines()
    ]
    assert [len(row) for row in matrix] == [2, 2]
    assert matrix[0][0] == matrix[1][1] == 100.0
    assert matrix[0][1] == matrix[1][0]
    assert 0 <= matrix[0][1] < 100
    assert (repository / "reports" / "matrix_Blues.png").stat().st_size > 0
    assert not list(elsewhere.iterdir())


@pytest.mark.e2e
def test_models_of_the_models_file_are_read_offline(repository, elsewhere, tiny_bert):
    """Without `--models`, the models are the ones of `models.yaml`; with `--offline`, their local copies are read."""
    # Where the models are saved, under their names
    shutil.copytree(tiny_bert, repository / "models" / "pretrained" / "Some-Org" / "Some-Model")
    # Neither the empty lines nor the comments are models
    (repository / "models.yaml").write_text("# The models to evaluate\n\n   # Not: not/this-one\nSome: Some-Org/Some-Model  \n#Nor: nor/this-one")

    completed = run_tool("measure-vocabulary-overlap", repository, "--offline", cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.splitlines()[0] == "Some-Org/Some-Model - Some-Org/Some-Model : 100.0"
    assert (repository / "reports" / "matrix.txt").read_text() == "100.0\n"


@pytest.mark.e2e
def test_missing_model_in_offline_mode(repository, elsewhere):
    """A tool says which script saves the copy of a model that it does not find, instead of failing on a directory."""
    completed = run_tool("measure-vocabulary-overlap", repository, "--offline", "--models", "Some-Org/Some-Model", cwd=elsewhere)
    assert completed.returncode == 1
    assert "Traceback" not in completed.stderr
    assert f"its copy is not in {repository / 'models' / 'pretrained' / 'Some-Org' / 'Some-Model'}, where it is read with --offline." in completed.stderr
    assert "Save it with `python -m drbenchmark.model.cli download Some-Org/Some-Model`" in completed.stderr


@pytest.mark.e2e
def test_missing_dataset_in_offline_mode(repository, elsewhere):
    """A tool says which script saves the copy of a dataset that it does not find."""
    completed = run_tool("count-classes-of-datasets", repository, "--offline", cwd=elsewhere)
    assert completed.returncode == 1
    assert "Traceback" not in completed.stderr
    assert completed.stderr.splitlines()[-2:] == [
        f"The corpus DrBenchmark/QUAERO (subset emea) is not in {repository / 'corpora' / 'quaero' / 'emea'}, where it is read.",
        "Save it with `python -m drbenchmark.corpus.cli download QUAERO`, on a machine that has access to the HuggingFace Hub. "
        "Or do not give --offline: the corpus is then downloaded.",
    ]
    assert not (repository / "reports" / "classes_distribution.json").exists()


@pytest.mark.e2e
def test_count_subwords_per_word(repository, elsewhere, offline_datasets, tiny_bert):
    model = str(tiny_bert)
    completed = run_tool("count-subwords-per-word", repository, "--models", model, "--offline", cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]

    # Number of tokens per word, for each example of the test set of each dataset
    tokens = read_json(repository / "reports" / "tokens.json")
    assert len(tokens) == N_DATASETS
    for dataset, tokens_of_models in tokens.items():
        assert dataset.startswith("DrBenchmark/")
        assert list(tokens_of_models) == [model]
        assert len(tokens_of_models[model]) == N_TEST, dataset
        # At least one token per word, and the special tokens
        assert all(tokens_per_word > 1 for tokens_per_word in tokens_of_models[model]), dataset

    # The LaTeX table: the names of the models, then one row per dataset
    table = completed.stdout[completed.stdout.index("JSON file saved!"):].splitlines()[1:]
    assert table[0] == f" & {model}\\\\"
    assert len(table) == 1 + N_DATASETS
    assert all(re.fullmatch(r"[\w ]+ & \d+\.\d+ \\\\", row) for row in table[1:]), table
    assert not list(elsewhere.iterdir())


@pytest.mark.e2e
def test_count_classes_of_datasets(repository, elsewhere, offline_datasets):
    completed = run_tool("count-classes-of-datasets", repository, "--offline", cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]

    distribution = read_json(repository / "reports" / "classes_distribution.json")
    assert len(distribution) == N_TASKS
    for task, splits in distribution.items():
        assert task.startswith("DrBenchmark/")
        assert set(splits) == {"train", "validation", "test"}
        # The classes of each set, with their number of occurrences, or the values to predict
        assert all(splits.values()), task

    # One figure per task
    figures = list((repository / "reports" / "distributions").glob("*.png"))
    assert len(figures) == N_TASKS
    assert all(figure.stat().st_size > 0 for figure in figures)
    assert not list(elsewhere.iterdir())


@pytest.mark.e2e
def test_tokenize_biomedical_terms(repository, elsewhere, tiny_bert, tiny_flaubert):
    models = [str(tiny_bert), str(tiny_flaubert)]
    completed = run_tool("tokenize-biomedical-terms", repository, "--models", *models, cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]

    table = completed.stdout[completed.stdout.index("\\begin{table}"):]
    # One column for the terms and one per model, named in the header
    assert "\\begin{tabular}{ccc}\n" in table
    assert f"\\textbf{{Term}} &\n\\textbf{{{models[0]}}} &\n\\textbf{{{models[1]}}} \\\\\n" in table
    # One row per term: its tokens for each model, or a check mark when it is not split
    rows = re.findall(r"^\\textit\{(\w+)\} & (\S+) & (\S+) \\\\ $", table, re.M)
    assert len(rows) == 15
    assert rows[0][0] == "asymptomatique"
    assert all("-" in tokens or tokens == "\\checkmark" for _, *row in rows for tokens in row)


MODELS_OF_THE_TABLE = "encoders:\n  First: first/model\n  Second: second/model\n  Third: third/model_3\ndecoders:\n  Writer: some/writer\n"
BEGINNING_OF_THE_TABLE = ["% This table needs \\usepackage{multirow} in the preamble of its document.", "\\begin{table*}[t!]", "\\tiny", "\\centering"]
CAPTION = "\\caption{Performance of the baselines on the set of biomedical tasks in French."
MARKED = " Best model in bold and second is underlined."


def tagging(f1, accuracy=0.5):
    return {"overall_f1": f1, "overall_accuracy": accuracy}


def classes(weighted, macro=0.5):
    return {"macro_f1": macro, "weighted_f1": weighted}


def question(hamming, exact):
    return {"hamming_score": hamming, "exact_match": exact}


def one_answer(accuracy):
    """What is collected of questions that have one right answer."""
    return {"accuracy": accuracy}


def similarity(edrm, spearman):
    return {"edrm": edrm, "spearman_correlation_coef": spearman}


class LatexTable:
    """The tool that prints the LaTeX table, on averaged scores that are written by hand in the reports of a repository."""

    def __init__(self, repository, elsewhere, models=MODELS_OF_THE_TABLE):
        self.repository, self.elsewhere, self.reports = repository, elsewhere, repository / "reports"
        (repository / "models.yaml").write_text(models)

    def write(self, averages, deviations=None):
        (self.reports / "overall_averaged_metrics.json").write_text(json.dumps(averages))
        if deviations is not None:
            (self.reports / "overall_std_metrics.json").write_text(json.dumps(deviations))

    def run(self, *arguments):
        return run_tool("build-latex-table-of-scores", self.repository, *arguments, cwd=self.elsewhere)

    def lines(self, *arguments):
        """The lines of the table, which are all that the tool prints, and what it says on the standard error."""
        completed = self.run(*arguments)
        assert completed.returncode == 0, completed.stderr[-3000:]
        lines = completed.stdout.splitlines()
        assert lines[:4] == BEGINNING_OF_THE_TABLE and lines[-1] == "\\end{table*}" and lines[-2] == "\\label{table:results}" and lines[-4] == "\\end{tabular}"
        return lines, completed.stderr

    def rows(self, *arguments):
        """The rows of the scores, without the lines between the datasets, and the caption."""
        lines, _ = self.lines(*arguments)
        return [line for line in lines[7:-5] if line != "\\hline"], lines[-3]

    def refused(self, *arguments):
        completed = self.run(*arguments)
        assert completed.returncode == 1 and completed.stdout == "" and "Traceback" not in completed.stderr
        return completed.stderr


@pytest.fixture
def latex(repository, elsewhere):
    return LatexTable(repository, elsewhere)


def test_latex_table_has_every_task_and_every_model_that_has_scores(latex):
    """One column per model of `models.yaml` that has scores, and one row per task that one of them has a score for: the table is all that is printed."""
    latex.write({
        # In another order than the one of the table, and with the scores that the table does not show
        "third/model_3": {"clister|regr|1.0": similarity(0.7092, 0.8251), "cas|ner_neg|1.0": tagging(0.75, 0.99), "frenchmedmcqa|mcqa|1.0": question(0.3, 0.1)},
        "second/model": {"cas|ner_neg|1.0": tagging(0.5), "cas|pos|1.0": tagging(0.9)},
        "some/writer [zero_shot]": {"frenchmedmcqa|mcqa|1.0": question(0.25, 0.125)},
        # A model that `models.yaml` does not have
        "other/model": {"essai|pos|1.0": tagging(0.8)},
    })
    lines, said = latex.lines()
    assert lines == BEGINNING_OF_THE_TABLE + [
        "\\begin{tabular}{|l|l|c|c|c|}",
        "\\hline",
        "\\textbf{Dataset} & \\textbf{Task} & \\textbf{Second} & \\textbf{Third} & \\textbf{Writer [zero\\_shot]} \\\\",
        "\\hline",
        "\\multirow{2}{*}{CAS} & POS & 90.00 & - & - \\\\",
        " & NER Neg & \\underline{50.00} & \\textbf{75.00} & - \\\\",
        "\\hline",
        "FrenchMedMCQA & MCQA, several answers & - & \\textbf{30.00} / \\underline{10.00} & \\underline{25.00} / \\textbf{12.50} \\\\",
        "\\hline",
        "CLISTER & STS & - & 0.71 / 0.83 & - \\\\",
        "\\hline",
        "\\end{tabular}",
        CAPTION + MARKED + " Scores, out of 100 unless said otherwise: F1 for POS and NER; Hamming score / exact match ratio for MCQA, several answers; "
        "EDRM / Spearman correlation for STS, between 0 and 1.}",
        "\\label{table:results}",
        "\\end{table*}",
    ]
    # The first model of the file has no run: it has no column, and the tool says so where the table is not
    assert said == "Not in the table, without a score in reports/overall_averaged_metrics.json: First.\n"

    # Every model of the file has scores: nothing is said
    latex.write({"first/model": {"cas|pos|1.0": tagging(0.5)}, "second/model": {"cas|pos|1.0": tagging(0.25)}, "third/model_3": {"cas|cls|1.0": classes(0.75)},
                 "some/writer [lora]": {"cas|cls|1.0": classes(0.5)}})
    lines, said = latex.lines()
    assert said == "" and lines[6] == "\\textbf{Dataset} & \\textbf{Task} & \\textbf{First} & \\textbf{Second} & \\textbf{Third} & \\textbf{Writer [lora]} \\\\"
    assert lines[8:10] == ["\\multirow{2}{*}{CAS} & POS & \\textbf{50.00} & \\underline{25.00} & - & - \\\\", " & CLS & - & - & \\textbf{75.00} & \\underline{50.00} \\\\"]


def test_latex_table_has_the_rows_of_the_table_of_the_benchmark(latex):
    """The tasks of a dataset follow each other, in the order of the table of the benchmark, and are named as in it: the other tasks come after them."""
    from drbenchmark.metrics import registry

    scores = {"pos": tagging(0.5), "ner": tagging(0.5), "cls": classes(0.5), "mcqa": question(0.5, 0.25), "regr": similarity(0.5, 0.25)}
    # What is collected of each task: the accuracy of the questions that have one right answer
    of_every_task = {f"{task.recipe}|{task.name.split('-')[1]}|1.0": one_answer(0.5) if registry.one_answer(task.name) else scores[task.kind] for task in reversed(ALL_TASKS)}
    latex.write({"second/model": of_every_task})
    rows, caption = latex.rows()
    assert len(rows) == len(ALL_TASKS) == 34
    labels = [tuple(cell.strip() for cell in row.split(" & ")[:2]) for row in rows]
    assert labels[:15] == [
        ("\\multirow{4}{*}{CAS}", "POS"), ("", "CLS"), ("", "NER Neg"), ("", "NER Spec"),
        ("\\multirow{4}{*}{ESSAI}", "POS"), ("", "CLS"), ("", "NER Neg"), ("", "NER Spec"),
        ("\\multirow{2}{*}{QUAERO}", "NER EMEA"), ("", "NER MEDLINE"), ("\\multirow{2}{*}{E3C}", "NER Clinical"), ("", "NER Temporal"),
        ("MorFITT", "Multi-Label CLS"), ("\\multirow{2}{*}{FrenchMedMCQA}", "MCQA, several answers"), ("", "CLS"),
    ]
    assert ("\\multirow{3}{*}{MantraGSC}", "NER EMEA") in labels and ("\\multirow{2}{*}{DEFT-2021}", "Multi-Label CLS") in labels
    assert ("\\multirow{2}{*}{MediQAl}", "MCQA, one answer") in labels and ("", "MCQA, several answers") in labels and ("CLISTER", "STS") in labels
    # The task that the table of the benchmark does not have comes last
    assert labels[-1] == ("DEFT-2019", "NER") and labels[-2] == ("FrBMedQA", "MCQA, one answer")
    # A dataset is named once, in front of as many rows as it has tasks
    named = [label for label, _ in labels if label]
    assert len(named) == len({task.recipe for task in ALL_TASKS})
    assert sum(int(label.split("{")[1].rstrip("}")) if label.startswith("\\multirow") else 1 for label in named) == 34
    # One model: nothing is the best score, and the caption does not say that it is marked. The scores of each kind of task are the ones of the registry
    assert all("textbf" not in row and "underline" not in row for row in rows)
    assert caption == (CAPTION + " Scores, out of 100 unless said otherwise: F1 for POS and NER; weighted F1 for CLS; Hamming score / exact match ratio for MCQA, several answers; "
                       "accuracy for MCQA, one answer; EDRM / Spearman correlation for STS, between 0 and 1.}")
    by_label = dict(zip(labels, rows))
    assert by_label["CLISTER", "STS"] == "CLISTER & STS & 0.50 / 0.25 \\\\"
    # The questions that have one right answer have one score, their accuracy, and the other ones their two scores
    assert by_label["FrBMedQA", "MCQA, one answer"] == "FrBMedQA & MCQA, one answer & 50.00 \\\\" and by_label["MedExpQA", "MCQA, one answer"] == "MedExpQA & MCQA, one answer & 50.00 \\\\"
    assert by_label["\\multirow{2}{*}{FrenchMedMCQA}", "MCQA, several answers"] == "\\multirow{2}{*}{FrenchMedMCQA} & MCQA, several answers & 50.00 / 25.00 \\\\"
    assert by_label["", "MCQA, several answers"] == " & MCQA, several answers & 50.00 / 25.00 \\\\"
    assert (registry.TOKEN_CLASSIFICATION.table, registry.CLASSIFICATION.table) == (("overall_f1",), ("weighted_f1",))
    assert (registry.MULTIPLE_CHOICE.table, registry.SIMILARITY.table) == (("hamming_score", "exact_match"), ("edrm", "spearman_correlation_coef"))
    assert registry.ONE_RIGHT_ANSWER.table == ("accuracy",)

    # A dataset and a task that the benchmark does not have: after the other ones, under their own names
    of_other_tasks = {"zz_new|some_task|1.0": {"my_score": 0.5, "other": 0.25}, "aa_new|cls_of_mine|1.0": classes(0.75), "essai|task_of_mine|1.0": {"my_score": 0.125}}
    latex.write({"second/model": {**of_other_tasks, **of_every_task}})
    rows, _ = latex.rows()
    assert len(rows) == 37 and rows[-3:] == ["DEFT-2019 & NER & 50.00 \\\\", "AA-NEW & CLS\\_OF\\_MINE & 75.00 \\\\", "ZZ-NEW & SOME\\_TASK & 50.00 / 25.00 \\\\"]
    # A task that the benchmark does not have, of a dataset that it has, is with the other tasks of this dataset: after them
    assert rows[4] == "\\multirow{5}{*}{ESSAI} & POS & 50.00 \\\\" and rows[8] == " & TASK\\_OF\\_MINE & 12.50 \\\\"
    assert rows[9].startswith("\\multirow{2}{*}{QUAERO} & ")


def test_latex_table_has_a_task_in_other_languages_after_the_one_of_the_benchmark(latex):
    """`e3c-ner_clinical@en` is a task of its own: its row follows the one of the task of the benchmark, and is named with its language."""
    latex.write({"second/model": {
        "e3c|ner_temporal@en|1.0": tagging(0.25), "e3c|ner_clinical@it|1.0": tagging(0.5), "e3c|ner_temporal|1.0": tagging(0.75), "e3c|ner_clinical@en|1.0": tagging(0.125),
        "e3c|ner_clinical|1.0": tagging(0.5), "mantragsc|ner_medline@de|1.0": tagging(0.5), "mine|ner_x@en|1.0": tagging(0.5), "quaero|ner_emea|1.0": tagging(0.5)}})
    rows, caption = latex.rows()
    assert rows == [
        "QUAERO & NER EMEA & 50.00 \\\\",
        "\\multirow{5}{*}{E3C} & NER Clinical & 50.00 \\\\", " & NER Clinical (en) & 12.50 \\\\", " & NER Clinical (it) & 50.00 \\\\",
        " & NER Temporal & 75.00 \\\\", " & NER Temporal (en) & 25.00 \\\\",
        # The task of a language alone, and one that the benchmark does not have
        "MantraGSC & NER MEDLINE (de) & 50.00 \\\\",
        "MINE & NER\\_X (en) & 50.00 \\\\",
    ]
    assert caption == (CAPTION + " A task that is followed by the code of a language is this task in another language of its corpus."
                       " Scores, out of 100 unless said otherwise: F1 for POS and NER.}")
    # A table of the tasks of the benchmark says nothing of it
    latex.write({"second/model": {"e3c|ner_clinical|1.0": tagging(0.5)}})
    assert "language" not in latex.rows()[1]


def test_latex_table_has_the_tasks_of_the_corpora_of_other_languages_after_the_ones_of_the_benchmark(latex):
    """The tasks of the corpora of other languages follow the ones of the benchmark, in the order of the table of the tasks, and a task that the table does not have comes last."""
    latex.write({"second/model": {
        "mine|ner|1.0": tagging(0.5), "multicardioner|ner_drug@it|1.0": tagging(0.25), "meddoprof|ner_class|1.0": tagging(0.5), "pharmaconer|ner|1.0": tagging(0.75),
        "multicardioner|ner_drug|1.0": tagging(0.5), "meddoprof|ner|1.0": tagging(0.5), "psynit|ner|1.0": tagging(0.5), "quaero|ner_emea|1.0": tagging(0.5)}})
    rows, caption = latex.rows()
    assert rows == [
        "QUAERO & NER EMEA & 50.00 \\\\",
        # The Spanish corpora, in the order of the table of the tasks, each with its tasks in this order, then the Italian one
        "PHARMACONER & NER & 75.00 \\\\",
        "\\multirow{2}{*}{MEDDOPROF} & NER & 50.00 \\\\", " & NER\\_CLASS & 50.00 \\\\",
        "\\multirow{2}{*}{MULTICARDIONER} & NER\\_DRUG & 50.00 \\\\", " & NER\\_DRUG (it) & 25.00 \\\\",
        "PSYNIT & NER & 50.00 \\\\",
        "MINE & NER & 50.00 \\\\",
    ]
    assert "A task that is followed by the code of a language is this task in another language of its corpus." in caption


def test_latex_table_shows_the_main_score_that_a_file_gives_to_a_task(latex):
    """`main_metric`, in `config.yaml` or in the YAML file of a task: the row of the task has this score, and the caption or the row says which one it is."""
    scores = {
        "cas|cls|1.0": {"accuracy": 0.9, "macro_f1": 0.6, "weighted_f1": 0.7}, "essai|cls|1.0": {"accuracy": 0.8, "macro_f1": 0.5, "weighted_f1": 0.65},
        "cas|pos|1.0": {"overall_recall": 0.125, **tagging(0.5)}, "frenchmedmcqa|mcqa|1.0": question(0.5, 0.25), "clister|regr|1.0": similarity(0.75, 0.5),
    }
    latex.write({"second/model": scores})
    of_the_benchmark = ["\\multirow{2}{*}{CAS} & POS & 50.00 \\\\", " & CLS & 70.00 \\\\", "ESSAI & CLS & 65.00 \\\\", "FrenchMedMCQA & MCQA, several answers & 50.00 / 25.00 \\\\",
                        "CLISTER & STS & 0.75 / 0.50 \\\\"]
    said = " Scores, out of 100 unless said otherwise: F1 for POS and NER; weighted F1 for CLS; Hamming score / exact match ratio for MCQA, several answers; EDRM / Spearman correlation for STS, between 0 and 1.}"
    assert latex.rows() == (of_the_benchmark, CAPTION + said)

    # `config.yaml` gives it to every classification: the caption says it for all of them
    (latex.repository / "config.yaml").write_text("main_metric: macro_f1\n")
    rows, caption = latex.rows()
    assert rows == [of_the_benchmark[0], " & CLS & 60.00 \\\\", "ESSAI & CLS & 50.00 \\\\", *of_the_benchmark[3:]]
    assert caption == CAPTION + said.replace("weighted F1 for CLS", "macro F1 for CLS")

    # The YAML file of a task gives the one of this task: its row names it, where the other tasks of its kind have another one
    for recipe, file, score in (("cas", "pos.yaml", "overall_recall"), ("frenchmedmcqa", "mcqa.yaml", "exact_match"), ("clister", "regr.yaml", "spearman_correlation_coef")):
        (latex.repository / "recipes" / "fr" / recipe / "yaml").mkdir(parents=True, exist_ok=True)
        (latex.repository / "recipes" / "fr" / recipe / "yaml" / file).write_text(f"main_metric: {score}\n")
    (latex.repository / "config.yaml").unlink()
    (latex.repository / "recipes" / "fr" / "cas" / "yaml" / "cls.yaml").write_text("main_metric: accuracy\n")
    rows, caption = latex.rows()
    assert rows == ["\\multirow{2}{*}{CAS} & POS & 12.50 \\\\", " & CLS (accuracy) & 90.00 \\\\", "ESSAI & CLS & 65.00 \\\\", "FrenchMedMCQA & MCQA, several answers & 25.00 \\\\", "CLISTER & STS & 0.50 \\\\"]
    assert caption == CAPTION + (" Scores, out of 100 unless said otherwise: recall for POS and NER; weighted F1 for CLS; exact match ratio for MCQA, several answers; "
                                 "Spearman correlation for STS, between 0 and 1.}")

    # Each task of a kind has a score of its own: the caption says nothing of this kind, and each row names its score
    (latex.repository / "recipes" / "fr" / "essai" / "yaml").mkdir(parents=True)
    (latex.repository / "recipes" / "fr" / "essai" / "yaml" / "cls.yaml").write_text("main_metric: macro_f1\n")
    rows, caption = latex.rows()
    assert rows[1:3] == [" & CLS (accuracy) & 90.00 \\\\", "ESSAI & CLS (macro F1) & 50.00 \\\\"]
    assert caption == CAPTION + " Scores, out of 100 unless said otherwise: recall for POS and NER; exact match ratio for MCQA, several answers; Spearman correlation for STS, between 0 and 1.}"
    shutil.rmtree(latex.repository / "recipes" / "fr" / "essai")

    # A score that the tool which collects the scores did not collect: the row has none, and the tool says how to have it
    (latex.repository / "recipes" / "fr" / "essai" / "yaml").mkdir(parents=True)
    (latex.repository / "recipes" / "fr" / "essai" / "yaml" / "cls.yaml").write_text("main_metric: accuracy\n")
    latex.write({"second/model": {**scores, "essai|cls|1.0": classes(0.65)}})
    lines, said = latex.lines()
    assert "ESSAI & CLS & - \\\\" in lines and " & CLS & 90.00 \\\\" in lines
    assert said.splitlines()[-1] == ("reports/overall_averaged_metrics.json has no accuracy for essai-cls, the main score that a file gives to this task: "
                                     "`python -m drbenchmark.tools.cli collect-and-average-scores` collects it.")
    assert said.count("has no ") == 1
    # A score that the YAML file of a task gives and that the task does not have
    (latex.repository / "recipes" / "fr" / "essai" / "yaml" / "cls.yaml").write_text("main_metric: edrm\n")
    assert latex.refused().splitlines()[-1].startswith("`main_metric`: 'edrm' is not a score of essai-cls, in ")


def test_latex_table_says_how_many_right_answers_the_questions_of_a_task_have(latex):
    """`MCQA, one answer` and its accuracy, or `MCQA, several answers` and its two scores: the rows and the caption say which, for the tasks of the table of the tasks in any language."""
    latex.write({"second/model": {
        "mediqal|mcqa_mcqm|1.0": question(0.25, 0.125), "mediqal|mcqa_mcqu|1.0": one_answer(0.5), "medexpqa|mcqa@es|1.0": one_answer(0.625), "medexpqa|mcqa|1.0": one_answer(0.75),
        "headqa|mcqa|1.0": one_answer(0.375), "medqadutch|mcqa|1.0": one_answer(0.125), "mine|mcqa|1.0": question(0.5, 0.25)}})
    rows, caption = latex.rows()
    assert rows == [
        "\\multirow{2}{*}{MediQAl} & MCQA, one answer & 50.00 \\\\", " & MCQA, several answers & 25.00 / 12.50 \\\\",
        "\\multirow{2}{*}{MedExpQA} & MCQA, one answer & 75.00 \\\\", " & MCQA, one answer (es) & 62.50 \\\\",
        # The questions of the corpora of the other languages have one right answer
        "HEADQA & MCQA, one answer & 37.50 \\\\", "MEDQADUTCH & MCQA, one answer & 12.50 \\\\",
        # Questions of one's own are not known to have one: they have the two scores of the questions, as the caption says of the ones that have several
        "MINE & MCQA & 50.00 / 25.00 \\\\",
    ]
    assert caption == (CAPTION + " A task that is followed by the code of a language is this task in another language of its corpus."
                       " Scores, out of 100 unless said otherwise: Hamming score / exact match ratio for MCQA, several answers; accuracy for MCQA, one answer.}")
    # A table whose questions all have one right answer says nothing of the other ones
    latex.write({"second/model": {"frbmedqa|mcqa|1.0": one_answer(0.5), "medexpqa|mcqa|1.0": one_answer(0.25)}})
    assert latex.rows() == (["MedExpQA & MCQA, one answer & 25.00 \\\\", "FrBMedQA & MCQA, one answer & 50.00 \\\\"],
                            CAPTION + " Scores, out of 100 unless said otherwise: accuracy for MCQA, one answer.}")
    # A file gives another main score to one of these tasks: its row names it, where the other ones have their accuracy
    (latex.repository / "recipes" / "fr" / "medexpqa" / "yaml").mkdir(parents=True)
    (latex.repository / "recipes" / "fr" / "medexpqa" / "yaml" / "mcqa.yaml").write_text("main_metric: hamming_score\n")
    latex.write({"second/model": {"frbmedqa|mcqa|1.0": one_answer(0.5), "medexpqa|mcqa|1.0": {"hamming_score": 0.375, "accuracy": 0.25}}})
    rows, caption = latex.rows()
    assert rows == ["MedExpQA & MCQA, one answer (Hamming score) & 37.50 \\\\", "FrBMedQA & MCQA, one answer & 50.00 \\\\"]
    assert caption == CAPTION + " Scores, out of 100 unless said otherwise: accuracy for MCQA, one answer.}"


def test_latex_table_says_the_accuracy_of_the_questions_that_was_not_collected(latex):
    """Scores that were collected before the accuracy was the score of the questions that have one right answer: their rows have none, and the tool says how to have it."""
    latex.write({"second/model": {"mediqal|mcqa_mcqu|1.0": question(0.5, 0.5), "mediqal|mcqa_mcqm|1.0": question(0.25, 0.125), "medexpqa|mcqa@es|1.0": question(0.5, 0.5),
                                  "frbmedqa|mcqa|1.0": one_answer(0.5), "mine|mcqa|1.0": question(0.5, 0.25)}})
    lines, said = latex.lines()
    assert "\\multirow{2}{*}{MediQAl} & MCQA, one answer & - \\\\" in lines and " & MCQA, several answers & 25.00 / 12.50 \\\\" in lines
    assert "MedExpQA & MCQA, one answer (es) & - \\\\" in lines and "FrBMedQA & MCQA, one answer & 50.00 \\\\" in lines and "MINE & MCQA & 50.00 / 25.00 \\\\" in lines
    # With the models of the file that have no score, which the tool names first
    assert [line for line in said.splitlines() if " has no " in line] == [
        f"reports/overall_averaged_metrics.json has no accuracy for {task}, the score of the questions that have one right answer: "
        "`python -m drbenchmark.tools.cli collect-and-average-scores` collects it." for task in ("mediqal-mcqa_mcqu", "medexpqa-mcqa@es")]
    # Once they are collected again, nothing is said
    latex.write({"second/model": {"mediqal|mcqa_mcqu|1.0": one_answer(0.5), "mediqal|mcqa_mcqm|1.0": question(0.25, 0.125), "medexpqa|mcqa@es|1.0": one_answer(0.5)}})
    lines, said = latex.lines()
    assert " has no " not in said and "\\multirow{2}{*}{MediQAl} & MCQA, one answer & 50.00 \\\\" in lines


def test_latex_table_marks_the_best_score_and_the_second_one(latex):
    """In a row, the best score is in bold and the second one is underlined: the scores are compared as they are written, and each score of a cell with the same one of the other models."""
    latex.write({
        "first/model": {"cas|pos|1.0": tagging(0.84891), "cas|cls|1.0": classes(0.5), "clister|regr|1.0": similarity(0.704, 0.9), "essai|pos|1.0": tagging(0.5)},
        "second/model": {"cas|pos|1.0": tagging(0.84894), "cas|cls|1.0": classes(0.5), "clister|regr|1.0": similarity(0.7, 0.2)},
        "third/model_3": {"cas|pos|1.0": tagging(0.9), "cas|cls|1.0": classes(0.5), "clister|regr|1.0": similarity(0.65, 0.5)},
        "some/writer [zero_shot]": {"cas|pos|1.0": tagging(0.1), "clister|regr|1.0": similarity(0.2, 0.5)},
    })
    rows, caption = latex.rows()
    assert rows == [
        # Two models have the second score, as it is written
        "\\multirow{2}{*}{CAS} & POS & \\underline{84.89} & \\underline{84.89} & \\textbf{90.00} & 10.00 \\\\",
        # Every model has the best score: nothing is second
        " & CLS & \\textbf{50.00} & \\textbf{50.00} & \\textbf{50.00} & - \\\\",
        # One model alone has a score: it is not the best one of several
        "ESSAI & POS & 50.00 & - & - & - \\\\",
        # Two scores in a cell: each one is compared with the same one of the other models. 0.704 and 0.7 are written in the same way
        "CLISTER & STS & \\textbf{0.70} / \\textbf{0.90} & \\textbf{0.70} / 0.20 & \\underline{0.65} / \\underline{0.50} & 0.20 / \\underline{0.50} \\\\",
    ]
    assert MARKED in caption

    # With the standard deviations of the runs: after each score, for the tasks that have several runs
    latex.write(
        {"first/model": {"cas|pos|1.0": tagging(0.5), "clister|regr|1.0": similarity(0.5, 0.25)}, "second/model": {"cas|pos|1.0": tagging(0.75), "clister|regr|1.0": similarity(0.25, 0.5)}},
        {"first/model": {"cas|pos|1.0": tagging(0.0123, 0.5), "clister|regr|1.0": similarity(0.0456, None)}, "second/model": {"cas|pos|1.0": tagging(None, None)}},
    )
    rows, caption = latex.rows("--std")
    assert rows == [
        "CAS & POS & \\underline{50.00} {\\scriptsize $\\pm$ 1.23} & \\textbf{75.00} \\\\",
        "CLISTER & STS & \\textbf{0.50} {\\scriptsize $\\pm$ 0.05} / \\underline{0.25} & \\underline{0.25} / \\textbf{0.50} \\\\",
    ]
    assert caption.endswith(" Each score is followed by the standard deviation of its runs.}")
    assert latex.rows()[0] == ["CAS & POS & \\underline{50.00} & \\textbf{75.00} \\\\", "CLISTER & STS & \\textbf{0.50} / \\underline{0.25} & \\underline{0.25} / \\textbf{0.50} \\\\"]
    assert "standard deviation" not in latex.rows()[1]


def test_latex_table_writes_the_characters_of_latex_for_what_they_are(latex):
    """An underscore, an ampersand or a percent sign of a name is not a command of LaTeX: the table compiles whatever the models and the tasks are called."""
    latex.write({
        "R&D/model_50%": {"cas|ner_neg|1.0": tagging(0.5), "new_corpus&co#2|ner_of#1|1.0": tagging(0.25)},
        "some/writer [few_shot]": {"cas|ner_neg|1.0": tagging(0.25)},
        "odd/{model}~^$\\": {"cas|ner_neg|1.0": tagging(0.125)},
    })
    lines, _ = latex.lines("--models", "R&D/model_50%", "writer", "odd/{model}~^$\\")
    assert lines[6] == ("\\textbf{Dataset} & \\textbf{Task} & \\textbf{R\\&D/model\\_50\\%} & \\textbf{Writer [few\\_shot]} & "
                        "\\textbf{odd/\\{model\\}\\textasciitilde{}\\textasciicircum{}\\$\\textbackslash{}} \\\\")
    assert lines[8] == "CAS & NER Neg & \\textbf{50.00} & \\underline{25.00} & 12.50 \\\\"
    assert lines[10] == "NEW-CORPUS\\&CO\\#2 & NER\\_OF\\#1 & 25.00 & - & - \\\\"
    # Nothing that LaTeX reads as a command is left as it is in the cells of the table: an underscore, a percent sign, a hash, an ampersand
    cells = [cell for line in lines[6:11] if line != "\\hline" for cell in line.removesuffix(" \\\\").split(" & ")]
    for character in "_%#&":
        assert all(cell.count(character) == cell.count("\\" + character) for cell in cells), character


def test_latex_table_of_the_models_that_are_asked_for(latex):
    """`--models`: the columns of the table, in their order, by the short names of `models.yaml` or by the names of the models, whatever their case."""
    latex.write({
        "first/model": {"cas|pos|1.0": tagging(0.5)}, "second/model": {"cas|pos|1.0": tagging(0.25)}, "third/model_3": {"cas|pos|1.0": tagging(0.75)},
        "some/writer [zero_shot]": {"cas|cls|1.0": classes(0.5)}, "some/writer [lora]": {"cas|cls|1.0": classes(0.75)},
        "some/writers [zero_shot]": {"cas|cls|1.0": classes(0.125)}, "some/writer [few_shot 5, prompt short]": {"cas|cls|1.0": classes(0.25)},
        "other/model": {"essai|pos|1.0": tagging(0.125)},
    })

    def titles(*models):
        return latex.lines("--models", *models)[0][6].removeprefix("\\textbf{Dataset} & \\textbf{Task} & ").removesuffix(" \\\\").split(" & ")

    assert titles("third", "FIRST/Model") == ["\\textbf{Third}", "\\textbf{First}"]
    # A model that the file does not have is named as the scores name it, and a decoder has one column for each thing that its runs did with it
    assert titles("Other/MODEL", "Writer", "Second") == [
        "\\textbf{other/model}", "\\textbf{Writer [zero\\_shot]}", "\\textbf{Writer [lora]}", "\\textbf{Writer [few\\_shot 5, prompt short]}", "\\textbf{Second}"]
    # A model whose name begins with the one of another model is not one of its columns
    assert titles("some/writers") == ["\\textbf{some/writers [zero\\_shot]}"]
    # One of the columns of a decoder, and a model that is given twice has one column
    assert titles("writer [lora]", "second", "Second/Model", "some/writer [lora]") == ["\\textbf{Writer [lora]}", "\\textbf{Second}"]
    # The rows are the ones of the tasks of these models, and the best score is the best one of these models
    rows, _ = latex.rows("--models", "second", "first")
    assert rows == ["CAS & POS & \\underline{25.00} & \\textbf{50.00} \\\\"]
    assert latex.rows("--models", "other/model")[0] == ["ESSAI & POS & 12.50 \\\\"]

    # A model that has no score is not a column of dashes: the tool says which models have some
    have = ('first/model, second/model, third/model_3, "some/writer [zero_shot]", "some/writer [lora]", "some/writers [zero_shot]", '
            '"some/writer [few_shot 5, prompt short]", other/model')
    assert latex.refused("--models", "first", "Fourth", "writer [dora]") == (
        f"No score for Fourth, writer [dora] in reports/overall_averaged_metrics.json. The models that have scores: {have}.\n")


def test_latex_table_of_a_models_file_that_is_a_list_of_models(repository, elsewhere):
    """The file of the models as it was first written, a list of models with its comments: its models are the columns, in its order."""
    latex = LatexTable(repository, elsewhere, models="# The models to evaluate\nCamemBERT: almanach/camembert-base\n\nDrBERT-FS: Dr-BERT/DrBERT-7GB\n")
    latex.write({"Dr-BERT/DrBERT-7GB": {"cas|pos|1.0": tagging(0.5)}, "almanach/camembert-base": {"cas|pos|1.0": tagging(0.25)}})
    lines, said = latex.lines()
    assert said == "" and lines[6] == "\\textbf{Dataset} & \\textbf{Task} & \\textbf{CamemBERT} & \\textbf{DrBERT-FS} \\\\"
    assert lines[8] == "CAS & POS & \\underline{25.00} & \\textbf{50.00} \\\\"


def test_latex_table_says_what_it_cannot_be_built_from(latex):
    """The scores are not collected, or no model of `models.yaml` has one: the tool stops with what is missing, and prints nothing."""
    assert latex.refused() == ("reports/overall_averaged_metrics.json is not there: `python -m drbenchmark.tools.cli collect-and-average-scores` writes it "
                               "from the results of the runs.\n")
    # A file that is given, which is not one of the repository, is named whole
    elsewhere = latex.elsewhere.resolve() / "scores.json"
    assert latex.refused("--results", "scores.json").startswith(f"{elsewhere} is not there: ")

    latex.write({"other/model": {"cas|pos|1.0": tagging(0.5)}, "another/writer [zero_shot]": {"cas|cls|1.0": classes(0.5)}})
    assert latex.refused() == ("No model of models.yaml has a score in reports/overall_averaged_metrics.json: `--models` gives the models of the table. "
                               'The models that have scores: other/model, "another/writer [zero_shot]".\n')
    assert latex.refused("--std").startswith("reports/overall_std_metrics.json is not there: ")
    # The scores of a file that is given are read from the current directory, as its path is written
    shutil.copy(latex.reports / "overall_averaged_metrics.json", latex.elsewhere / "scores.json")
    assert latex.rows("--results", "scores.json", "--models", "other/model")[0] == ["CAS & POS & 50.00 \\\\"]

    # Without `models.yaml`, the models are the ones of the scores
    (latex.repository / "models.yaml").unlink()
    lines, said = latex.lines()
    assert said == "" and lines[6] == "\\textbf{Dataset} & \\textbf{Task} & \\textbf{other/model} & \\textbf{another/writer [zero\\_shot]} \\\\"
    # A file of the models that cannot be read is said, and is not taken for a file that is not there
    (latex.repository / "models.yaml").write_text("encoders: [")
    assert "models.yaml is not a YAML file: " in latex.refused()
    # And so is the one that would give the model of a short name
    assert "models.yaml is not a YAML file: " in latex.refused("--models", "other/model")


@pytest.mark.skipif(shutil.which("pdflatex") is None or shutil.which("kpsewhich") is None, reason="LaTeX is not installed")
def test_latex_table_compiles(latex, tmp_path):
    """The table of every task, with the names that LaTeX would read as commands, is a table that LaTeX compiles."""
    import subprocess

    if not subprocess.run(["kpsewhich", "multirow.sty"], capture_output=True, text=True).stdout.strip():
        pytest.skip("the package multirow of LaTeX is not installed")
    scores = {"pos": tagging, "ner": tagging, "cls": classes, "mcqa": lambda value: question(value, value / 2), "regr": lambda value: similarity(value, value / 2)}
    models = ["first/model", "second/model", "third/model_3", "some/writer [zero_shot]", "R&D/model_50% #1 {x}~^$"]
    averages = {model: {f"{task.recipe}|{task.name.split('-')[1]}|1.0": scores[task.kind]((1 + index + number) / 50) for number, task in enumerate(ALL_TASKS)
                        if (index + number) % 4} for index, model in enumerate(models)}
    deviations = {model: {key: {name: 0.0123 for name in values} for key, values in tasks.items()} for model, tasks in averages.items()}
    latex.write({**averages, "zz/model": {"new_corpus&co#2|ner_of#1|1.0": tagging(0.5)}}, deviations)
    for name, options in (("table", ()), ("with_deviations", ("--std",))):
        lines, _ = latex.lines("--models", "first", "second", "third", "writer", "R&D/model_50% #1 {x}~^$", "zz/model", *options)
        assert sum(line.endswith("\\\\") for line in lines) == 1 + len(ALL_TASKS) + 1
        (tmp_path / f"{name}.tex").write_text(
            "\\documentclass{article}\n\\usepackage{multirow}\n\\begin{document}\n" + "\n".join(lines) + "\n\\end{document}\n")
        compiled = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert compiled.returncode == 0 and (tmp_path / f"{name}.pdf").stat().st_size > 0, compiled.stdout[-3000:]
        # No error that LaTeX goes on after: a command that it does not know, a character that is one of its commands
        assert not [line for line in compiled.stdout.splitlines() if line.startswith("!")]


def test_plot_train_ratio_scores(repository, elsewhere):
    def scores(base):
        """Scores of two runs of two tasks, for each proportion of the training set."""
        metrics_of_tasks = {"cas|pos": ("overall_f1", "overall_accuracy"), "clister|regr": ("edrm", "spearman_correlation_coef")}
        return {
            f"{task}|{proportion}": {metric: [base + proportion / 4, base + proportion / 2] for metric in metrics}
            for task, metrics in metrics_of_tasks.items()
            for proportion in (0.25, 0.5, 0.75, 1.0)
        }

    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nCamemBERT: almanach/camembert-base\n")
    (repository / "reports" / "results.json").write_text(json.dumps({
        "Dr-BERT/DrBERT-7GB": scores(0.3),
        "almanach/camembert-base": scores(0.2),
        # A model that is not in `models.yaml` is not drawn
        "another/model": scores(0.1),
    }))
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]

    # One figure per task
    figures = repository / "reports" / "train_ratio"
    assert sorted(path.name for path in figures.iterdir()) == ["cas@pos.pdf", "clister@regr.pdf"]
    assert all(path.read_bytes().startswith(b"%PDF") for path in figures.iterdir())
    assert completed.stdout.splitlines() == [str(figures / "cas@pos.pdf"), str(figures / "clister@regr.pdf")]
    assert not list(elsewhere.iterdir())


def test_figure_of_a_task_draws_its_main_score(repository, elsewhere):
    """The first score of the table of the benchmark for the kind of the task, or the one that a file gives to the task."""
    from drbenchmark.tools.scores import plot_train_ratio_scores as plot

    assert [plot.score_of_the_figure(task) for task in ("cas-pos", "quaero-ner_emea", "cas-cls", "morfitt-cls", "frenchmedmcqa-mcqa", "clister-regr")] == [
        "overall_f1", "overall_f1", "weighted_f1", "weighted_f1", "hamming_score", "edrm"]
    # The accuracy of the questions that have one right answer, and the Hamming score of the other ones
    assert [plot.score_of_the_figure(task) for task in ("medexpqa-mcqa", "mediqal-mcqa_mcqu", "frbmedqa-mcqa", "headqa-mcqa", "medexpqa-mcqa@es")] == ["accuracy"] * 5
    assert [plot.score_of_the_figure(task) for task in ("mediqal-mcqa_mcqm", "mine-mcqa")] == ["hamming_score"] * 2 and plot.score_of_the_figure("medexpqa-mcqa", "exact_match") == "exact_match"
    assert plot.score_of_the_figure("cas-cls", "macro_f1") == "macro_f1" and plot.score_of_the_figure("clister-regr", "spearman_correlation_coef") == "spearman_correlation_coef"
    # A task whose name does not say its kind is drawn as a classification, as it always was
    assert plot.score_of_the_figure("corpus-something") == "weighted_f1"

    # Scores that only have the accuracy of the labels: the figure of the task is drawn once a file says that it is its main score
    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\n")
    scores = {f"cas|pos|{proportion}": {"overall_accuracy": [proportion]} for proportion in (0.25, 0.5, 0.75, 1.0)}
    (repository / "reports" / "results.json").write_text(json.dumps({"Dr-BERT/DrBERT-7GB": scores}))
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 1 and "KeyError: 'overall_f1'" in completed.stderr
    (repository / "config.yaml").write_text("main_metric: overall_accuracy\n")
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.splitlines() == [str(repository / "reports" / "train_ratio" / "cas@pos.pdf")]
    # Scores that were collected before the file gave this main score to the task: the tool says which tool collects it
    (repository / "config.yaml").write_text("main_metric: overall_recall\n")
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr.splitlines()[-1] == (f"{repository / 'reports' / 'results.json'} has no overall_recall for cas-pos, the main score that a file gives to this task: "
                                                 "`python -m drbenchmark.tools.cli collect-and-average-scores` collects it.")
    # The questions that have one right answer are drawn by their accuracy
    (repository / "config.yaml").write_text("offline: True\n")
    proportions = (0.25, 0.5, 0.75, 1.0)
    (repository / "reports" / "results.json").write_text(json.dumps({"Dr-BERT/DrBERT-7GB": {f"medexpqa|mcqa|{proportion}": {"accuracy": [proportion]} for proportion in proportions}}))
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert completed.stdout.splitlines() == [str(repository / "reports" / "train_ratio" / "medexpqa@mcqa.pdf")]
    # Scores that were collected before it was their score have their exact match ratio, and no accuracy: the tool says which tool collects it
    collected_before = {f"medexpqa|mcqa|{proportion}": {"hamming_score": [proportion], "exact_match": [proportion]} for proportion in proportions}
    (repository / "reports" / "results.json").write_text(json.dumps({"Dr-BERT/DrBERT-7GB": collected_before}))
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 1 and "Traceback" not in completed.stderr
    assert completed.stderr.splitlines()[-1] == (f"{repository / 'reports' / 'results.json'} has no accuracy for medexpqa-mcqa, the score of the questions that have one right answer: "
                                                 "`python -m drbenchmark.tools.cli collect-and-average-scores` collects it.")
    # The other questions are drawn by their Hamming score, as they were
    (repository / "reports" / "results.json").write_text(json.dumps({"Dr-BERT/DrBERT-7GB": {key.replace("medexpqa", "frenchmedmcqa"): scores for key, scores in collected_before.items()}}))
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 0 and completed.stdout.splitlines() == [str(repository / "reports" / "train_ratio" / "frenchmedmcqa@mcqa.pdf")], completed.stderr[-3000:]


def test_tool_is_still_run_under_its_earlier_name(repository, elsewhere):
    """`plot-few-shot-scores`, as `plot-train-ratio-scores` was named: the same tool, which says its name of today."""
    from drbenchmark.tools import cli as tools_cli

    assert tools_cli.EARLIER_NAMES == {"plot-few-shot-scores": "plot-train-ratio-scores"}
    assert set(tools_cli.EARLIER_NAMES.values()) <= set(tools_cli.TOOLS) and not set(tools_cli.EARLIER_NAMES) & set(tools_cli.TOOLS)
    # The earlier name is not one of the tools that the command lists
    assert "plot-train-ratio-scores" in tools_cli.usage() and "few" not in tools_cli.usage()

    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\n")
    scores = {f"cas|pos|{proportion}": {"overall_f1": [proportion / 2], "overall_accuracy": [proportion]} for proportion in (0.25, 0.5, 0.75, 1.0)}
    (repository / "reports" / "results.json").write_text(json.dumps({"Dr-BERT/DrBERT-7GB": scores}))
    completed = run_tool("plot-few-shot-scores", repository, cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "`plot-few-shot-scores` is now named `plot-train-ratio-scores`: it is still run under its earlier name.\n" in completed.stderr
    # Its figures are where the tool writes them now
    assert completed.stdout.splitlines() == [str(repository / "reports" / "train_ratio" / "cas@pos.pdf")]
    assert not (repository / "reports" / "fewshot").exists()
    # The tool does not say it under its name of today
    completed = run_tool("plot-train-ratio-scores", repository, cwd=elsewhere)
    assert completed.returncode == 0 and "is now named" not in completed.stderr


def test_figure_has_one_line_for_each_model_of_the_models_file(repository, monkeypatch):
    """Under its short name, with the style of its line: a model that is not in the file is not drawn."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    from drbenchmark.tools.scores import plot_train_ratio_scores as tool

    use_repository(monkeypatch, repository)
    (repository / "models.yaml").write_text("DrBERT-FS: Dr-BERT/DrBERT-7GB\nMine: my/model\n")
    scores = {f"cas|pos|{proportion}": {"overall_f1": [proportion / 2], "overall_accuracy": [proportion]} for proportion in (0.25, 0.5, 0.75, 1.0)}
    (repository / "reports" / "results.json").write_text(json.dumps({"my/model": scores, "another/model": scores, "Dr-BERT/DrBERT-7GB": scores}))

    lines = []
    monkeypatch.setattr(tool.plt, "plot", lambda proportions, values, **options: lines.append((options["label"], options["linestyle"], values)))
    monkeypatch.setattr(tool.plt, "legend", lambda **options: None)
    monkeypatch.setattr(sys, "argv", ["plot-train-ratio-scores"])
    tool.main()
    # The style of the line of a model of the paper, and a solid line for another model
    assert [(label, style) for label, style, _ in lines] == [("Mine", "-"), ("DrBERT-FS", ":")]
    assert lines[0][2] == [12.5, 25.0, 37.5, 50.0]
    assert (repository / "reports" / "train_ratio" / "cas@pos.pdf").is_file()


def test_lines_of_a_figure_with_many_models_are_told_apart(repository, monkeypatch):
    """24 models and 10 colours: two lines of one colour have two styles, the models of the paper keep theirs, and the legend is next to the figure."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    from drbenchmark.tools.scores import plot_train_ratio_scores as tool

    of_the_paper = list(tool.mapping_line)
    others = [f"Model-{number}" for number in range(16)]
    styles = tool.styles_of(of_the_paper + others, 10)
    assert {name: styles[name] for name in of_the_paper} == tool.mapping_line
    lines = [(index % 10, styles[name]) for index, name in enumerate(of_the_paper + others)]
    assert len(set(lines)) == 24 and set(styles.values()) <= set(tool.STYLES)
    # Whatever their order: the models of the paper may be drawn after the other ones
    styles = tool.styles_of(others + of_the_paper, 10)
    assert len({(index % 10, styles[name]) for index, name in enumerate(others + of_the_paper)}) == 24
    assert {name: styles[name] for name in of_the_paper} == tool.mapping_line
    # A model that is not one of the paper has a solid line when no line has its colour yet
    assert tool.styles_of(["Mine", "DrBERT-FS", "Other"], 10) == {"Mine": "-", "DrBERT-FS": ":", "Other": "-"}
    assert tool.styles_of(["Mine", "Other", "Third"], 2) == {"Mine": "-", "Other": "-", "Third": "--"}
    assert tool.styles_of([], 10) == {}

    # The figure of 12 models has its legend next to it, the one of 10 models on it
    use_repository(monkeypatch, repository)
    scores = {f"cas|pos|{proportion}": {"overall_f1": [proportion / 2], "overall_accuracy": [proportion]} for proportion in (0.25, 0.5, 0.75, 1.0)}
    legends, drawn, fitted = [], [], []
    monkeypatch.setattr(tool.plt, "plot", lambda proportions, values, **options: drawn.append((options["label"], options["linestyle"])))
    monkeypatch.setattr(tool.plt, "legend", lambda **options: legends.append(options))
    monkeypatch.setattr(tool.plt, "tight_layout", lambda: fitted.append(len(legends)))
    monkeypatch.setattr(sys, "argv", ["plot-train-ratio-scores"])
    for number in (12, 10):
        (repository / "models.yaml").write_text("".join(f"Model-{index}: some/model-{index}\n" for index in range(number)))
        (repository / "reports" / "results.json").write_text(json.dumps({f"some/model-{index}": scores for index in range(number)}))
        tool.main()
    assert legends == [{"loc": "center left", "bbox_to_anchor": (1.02, 0.5), "prop": {"size": 9}, "ncol": 1}, {"loc": "lower right", "prop": {"size": 15}}]
    assert drawn[:12] == [(f"Model-{index}", "--" if index >= 10 else "-") for index in range(12)]
    # The figure does not shrink to leave its place to a legend that is next to it: only the second figure is fitted to its content
    assert fitted == [2]


def test_kinds_of_predictions_and_names_of_their_classes():
    """The predictions of a run say which kind they are, and the test set gives the names of the classes written as numbers."""
    from drbenchmark.tools.runs import show_prediction_errors as tool

    assert tool.kind_of([["B-age", "O"], ["O"]]) == tool.TOKENS
    assert tool.kind_of([[0.0, 1.0], [1.0, 1.0]]) == tool.LABEL_SETS
    assert tool.kind_of([2, 0]) == tool.CLASSES
    assert tool.kind_of(["ab", "c"]) == tool.ANSWERS
    assert tool.kind_of([3.5, 1.0]) == tool.SCORES

    test = Dataset.from_dict(
        {"id": ["a", "b", "c"], "source": [0, 1, 0], "label": [2, 0, 1], "specialities": [[0], [1, 2], []], "text": ["x", "y", "z"]},
        features=Features({
            "id": Value("string"), "source": ClassLabel(names=["journal", "report"]),
            "label": ClassLabel(names=["first", "second", "third"]),
            "specialities": Sequence(ClassLabel(names=["cardiology", "urology", "oncology", "pneumology"])), "text": Value("string"),
        }),
    )
    # The classes of a run are the ones of the column that has its references: not the first column of classes
    assert tool.names_of_classes(test, tool.CLASSES, [2, 0, 1]) == ["first", "second", "third"]
    assert tool.names_of_classes(test, tool.CLASSES, [0, 1, 0]) == ["journal", "report"]
    # With `--max_test_samples`, a run only has the first examples
    assert tool.names_of_classes(test, tool.CLASSES, [2, 0]) == ["first", "second", "third"]
    # No column of the test set has these references: the classes keep their numbers
    assert tool.names_of_classes(test, tool.CLASSES, [1, 1, 1]) is None
    # A multi-label task: 0 or 1 for each of the 4 classes of `specialities`
    classes = ["cardiology", "urology", "oncology", "pneumology"]
    assert tool.names_of_classes(test, tool.LABEL_SETS, [[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]]) == classes
    assert tool.names_of_classes(test, tool.LABEL_SETS, [[1, 0], [0, 1], [0, 0]]) is None


def test_answer_of_a_decoder_that_could_not_be_read_is_shown_as_no_answer():
    """A decoder writes the name of a class, or letters: an example whose answer could not be read has no prediction, which is an error."""
    from drbenchmark.tools.runs import show_prediction_errors as tool

    assert tool.kind_of(["negation", "neutral"]) == tool.ANSWERS
    assert tool.errors_of(tool.ANSWERS, ["negation", "neutral", "ab", "c"], ["negation", None, None, "c"], None) == [
        ("negation", "negation", []), ("neutral", "(no answer)", [("neutral", "(no answer)")]), ("ab", "(no answer)", [("ab", "(no answer)")]), ("c", "c", [])]


def test_example_without_a_prediction_is_an_error_of_every_kind_of_task():
    """The labels of words, the classes of an example and a score: an example whose answer was not read misses each of them."""
    from drbenchmark.tools.runs import show_prediction_errors as tool

    assert tool.errors_of(tool.TOKENS, [["O", "B-DISO"], ["O"]], [["O", "O"], None], None) == [
        (None, None, [("B-DISO", "O")]), (None, None, [("O", "(no answer)")])]
    assert tool.words_with_errors(["Pas", "de", "fièvre"], ["O", "O", "B-DISO"], None) == "Pas [O -> (no answer)] de [O -> (no answer)] fièvre [B-DISO -> (no answer)]"
    assert tool.words_with_errors(["Pas", "de", "fièvre"], ["O", "O", "B-DISO"], ["O", "O", "O"]) == "Pas de fièvre [B-DISO -> O]"
    names = ["microbiology", "etiology", "virology"]
    assert tool.errors_of(tool.LABEL_SETS, [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], None, None], names) == [
        ("microbiology, virology", "microbiology", [("virology", "(missing)")]),
        ("etiology", "(no answer)", [("etiology", "(no answer)")]),
        ("(none)", "(no answer)", [("(none)", "(no answer)")]),
    ]
    # A score that is not there is as far from the expected one as a score can be
    assert tool.errors_of(tool.SCORES, [4.0, 1.0, 2.5], [3.5, None, None], None) == [("4.00", "3.50", 0.5), ("1.00", "(no answer)", 4.0), ("2.50", "(no answer)", 2.5)]


def show_prediction_errors(repository, elsewhere, *arguments):
    return run_tool("show-prediction-errors", repository, *arguments, "--offline", cwd=elsewhere)


@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["cas-pos", "morfitt-cls", "clister-regr"])
def test_show_prediction_errors_of_a_decoder_that_answers_nothing(task_name, repository, elsewhere, offline_datasets, synthetic_data, run_recipe, tiny_decoder):
    """A run of a decoder whose answers could not be read: the tool shows each example with what was expected, and no prediction."""
    task = Task(task_name)
    run = run_recipe(task_name, tiny_decoder, "--architecture", "decoder")
    predictions = run.result["predictions"]
    assert predictions["system_predictions"] == [None] * len(predictions["identifiers"])
    completed = show_prediction_errors(repository, elsewhere, "--run", str(run.run_files[0]), "--max-examples", "0", "--max-confusions", "0")
    assert completed.returncode == 0, completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert lines[:2] == [f"Run: {run.run_files[0]}", f"Task {task_name}, model {tiny_decoder}, seed 0"]
    shown = [line for line in lines if line.startswith("[")]
    assert len(shown) == len(predictions["identifiers"]) and "(no answer)" in completed.stdout and "None" not in completed.stdout
    if task.kind == "regr":
        distances = [max(reference, 5 - reference) for reference in predictions["real_labels"]]
        assert lines[2] == (f"{len(shown)} examples of the test set: the predicted score is at {sum(distances) / len(distances):.2f} "
                            f"of the expected one on average, and at {max(distances):.2f} at most")
        assert all(line.endswith(f"| predicted: (no answer) (distance: {max(reference, 5 - reference):.2f})") for line, reference in
                   zip(sorted(shown), [reference for _, reference in sorted(zip(predictions["identifiers"], predictions["real_labels"]), key=lambda pair: f"[{pair[0]}]")]))
    else:
        assert lines[2] == f"{len(shown)} examples of the test set, {len(shown)} with an error"


@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["cas-cls", "frenchmedmcqa-mcqa"])
def test_show_prediction_errors_of_a_decoder(task_name, repository, elsewhere, offline_datasets, synthetic_data, run_recipe, tiny_decoder):
    """The predictions of the run of a decoder are shown as the ones of any run: the name of a class or letters, and the answers that were not read."""
    task = Task(task_name)
    run = run_recipe(task_name, tiny_decoder, "--architecture", "decoder")
    predictions = run.result["predictions"]
    test = synthetic.test_set(synthetic_data, task.recipe, task.subset)
    completed = show_prediction_errors(repository, elsewhere, "--run", str(run.run_files[0]), "--max-examples", "0", "--max-confusions", "0")
    assert completed.returncode == 0, completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert lines[:2] == [f"Run: {run.run_files[0]}", f"Task {task_name}, model {tiny_decoder}, seed 0"]
    # The small decoder writes `A`: the first answer of a question, and the name of no class
    predicted = [prediction or "(no answer)" for prediction in predictions["system_predictions"]]
    assert set(predicted) == ({"a"} if task_name == "frenchmedmcqa-mcqa" else {"(no answer)"})
    wrong = [(expected, given) for expected, given in zip(predictions["real_labels"], predicted) if expected != given]
    assert lines[2] == f"{len(test)} examples of the test set, {len(wrong)} with an error"
    shown = [line for line in lines if line.startswith("[")]
    assert shown == [f"[{identifier}] expected: {expected} | predicted: {given}" for identifier, expected, given
                     in zip(predictions["identifiers"], predictions["real_labels"], predicted) if expected != given]


# One task for each kind of predictions that the recipes write: a label per word, a class, classes, a score, letters
@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["cas-pos", "quaero-ner_emea", "cas-cls", "morfitt-cls", "clister-regr", "frenchmedmcqa-mcqa"])
def test_show_prediction_errors(task_name, repository, elsewhere, offline_datasets, synthetic_data, run_recipe, tiny_bert):
    """The predictions of a real run are shown with the texts and the names of the classes of the test set."""
    task = Task(task_name)
    run = run_recipe(task_name, tiny_bert)
    predictions = run.result["predictions"]
    references, predicted = predictions["real_labels"], predictions["system_predictions"]
    test = synthetic.test_set(synthetic_data, task.recipe, task.subset)
    assert len(references) == len(test) > 0

    completed = show_prediction_errors(
        repository, elsewhere, "--run", str(run.run_files[0]), "--max-examples", "0", "--max-confusions", "0",
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    lines = completed.stdout.splitlines()
    assert lines[:2] == [f"Run: {run.run_files[0]}", f"Task {task_name}, model {tiny_bert}, seed 0"]
    # One line per example that is shown: [identifier] ...
    shown = [line for line in lines if line.startswith("[")]

    if task.kind == "regr":
        distances = [abs(reference - prediction) for reference, prediction in zip(references, predicted)]
        assert lines[2] == (
            f"{len(test)} examples of the test set: the predicted score is at {sum(distances) / len(distances):.2f} "
            f"of the expected one on average, and at {max(distances):.2f} at most"
        )
        assert f"Examples with the largest error: {len(test)} of {len(test)}" in lines
        # The farthest from the expected score first
        farthest = max(range(len(test)), key=lambda index: distances[index])
        assert shown[0] == (
            f"[{test[farthest]['id']}] expected: {references[farthest]:.2f} | predicted: {predicted[farthest]:.2f} "
            f"(distance: {distances[farthest]:.2f})"
        )
        assert [float(line.rsplit(" ", 1)[1].rstrip(")")) for line in shown] == sorted((round(d, 2) for d in distances), reverse=True)
        # The two sentences that are compared
        assert f"    text_1: {test[farthest]['text_1']}" in lines and f"    text_2: {test[farthest]['text_2']}" in lines
        return

    if task.kind in ("pos", "ner"):
        confusions = Counter(
            pair for reference, prediction in zip(references, predicted) for pair in zip(reference, prediction) if pair[0] != pair[1]
        )
        described = [
            (f"{sum(a != b for a, b in zip(reference, prediction))} wrong label",
             "    " + " ".join(word if a == b else f"{word} [{a} -> {b}]" for word, a, b in zip(example["tokens"], reference, prediction)))
            for example, reference, prediction in zip(test, references, predicted)
        ]
        assert f"Confusions: {sum(confusions.values())} wrong labels among the ones of {sum(map(len, references))} words" in lines
    elif isinstance(references[0], list):
        # Multi-label classification: 0 or 1 for each class of the column `specialities`
        names = test.features["specialities"].feature.names

        def classes(vector):
            return [name for name, value in zip(names, vector) if value >= 0.5]

        confusions = Counter()
        for reference, prediction in zip(references, predicted):
            confusions.update((name, "(missing)") for name in classes(reference) if name not in classes(prediction))
            confusions.update(("(none)", name) for name in classes(prediction) if name not in classes(reference))
        described = [
            (f"expected: {', '.join(classes(reference)) or '(none)'} | predicted: {', '.join(classes(prediction)) or '(none)'}", None)
            for reference, prediction in zip(references, predicted)
        ]
    else:
        # A class, written as a number by the classification tasks and as letters by the question answering one
        names = test.features["label"].names if task.kind == "cls" else None
        named = [(names[r], names[p]) if names else (r, p) for r, p in zip(references, predicted)]
        confusions = Counter(pair for pair in named if pair[0] != pair[1])
        described = [(f"expected: {expected} | predicted: {prediction}", None) for expected, prediction in named]
    if task.kind != "pos" and task.kind != "ner":
        assert f"Confusions: {sum(confusions.values())}" in lines

    wrong = [index for index, (reference, prediction) in enumerate(zip(references, predicted)) if reference != prediction]
    # A tiny model that was trained for one epoch is wrong
    assert wrong
    assert lines[2] == f"{len(test)} examples of the test set, {len(wrong)} with an error"
    assert f"Examples with an error: {len(wrong)} of {len(wrong)}" in lines
    assert sorted(line for line in lines if " -> " in line and line.startswith("    ") and line.rsplit(": ", 1)[-1].isdigit()) == sorted(
        f"    {expected} -> {prediction}: {count}" for (expected, prediction), count in confusions.items()
    )
    for index, line in zip(wrong, shown, strict=True):
        description, sentence = described[index]
        assert line.startswith(f"[{test[index]['id']}] {description}")
        if sentence is not None:
            assert sentence in lines
    if task_name == "cas-cls":
        # The words of the sentence, which the recipe joins to build the text it classifies
        assert f"    tokens: {' '.join(test[wrong[0]]['tokens'])}" in lines


@pytest.mark.e2e
def test_show_prediction_errors_of_a_task_for_a_model(repository, elsewhere, offline_datasets, run_recipe, tiny_bert):
    """The run is looked for in the results of the task: the one of the model and of the seed."""
    results = run_recipe("cas-cls", tiny_bert).result
    directory = repository / "runs" / "cas-cls"
    directory.mkdir(parents=True)
    other_runs = (
        (0, {}), (3, {}),
        # A run without the network: the copy of the model, which the run names as with the network
        (5, {"model": "Other-Org/Other-Model", "model_name": "models/pretrained/Other-Org/Other-Model", "hub_model_name": "Other-Org/Other-Model"}),
        # A run of the first scripts, which only wrote the copy of the model
        (6, {"model": None, "model_name": "../../../models/old-org_old-model"}),
        # Runs that are not the ones of the task on the whole sets: a part of the training set, a try, another task
        (7, {"train_ratio": 0.5}), (8, {"task": "cas-pos"}), (9, {"max_test_samples": 3}), (10, {"max_train_samples": 8}),
    )
    for seed, changes in other_runs:
        run = json.loads(json.dumps(results))
        run["hyperparameters"].update(seed=seed, **changes)
        (directory / f"DrBenchmark-run-{seed}.json").write_text(json.dumps(run))

    def shown(*arguments):
        completed = show_prediction_errors(repository, elsewhere, "--task", "cas-cls", *arguments)
        assert completed.returncode == 0, completed.stderr[-3000:]
        return completed.stdout.splitlines()

    lines = shown("--model", str(tiny_bert))
    assert lines[:2] == [f"Run: {directory / 'DrBenchmark-run-0.json'}", f"Task cas-cls, model {tiny_bert}, seed 0 (other seeds: 3)"]
    assert shown("--model", str(tiny_bert), "--seed", "3")[1] == f"Task cas-cls, model {tiny_bert}, seed 3 (other seeds: 0)"
    assert shown("--model", "Other-Org/Other-Model")[1] == "Task cas-cls, model Other-Org/Other-Model, seed 5"
    # The name of its model is rebuilt from the name of the copy, in lower case
    assert shown("--model", "Old-Org/Old-Model")[1] == "Task cas-cls, model old-org/old-model, seed 6"

    # At most two confusions and one example
    lines = shown("--model", str(tiny_bert), "--max-confusions", "1", "--max-examples", "1")
    assert sum(line.startswith("[") for line in lines) == 1
    assert sum(line.startswith("    ") and " -> " in line for line in lines) in (1, 2)

    def refused(*arguments):
        completed = show_prediction_errors(repository, elsewhere, *arguments)
        assert completed.returncode != 0 and "Traceback" not in completed.stderr
        return completed.stderr

    assert "has the seed 9: the seeds of its runs are 0, 3." in refused("--task", "cas-cls", "--model", str(tiny_bert), "--seed", "9")
    # The results of a try are shown when they are given
    lines = show_prediction_errors(repository, elsewhere, "--run", directory / "DrBenchmark-run-10.json").stdout.splitlines()
    assert lines[:2] == [f"Run: {directory / 'DrBenchmark-run-10.json'}", f"Task cas-cls, model {tiny_bert}, seed 10"]
    unknown = refused("--task", "cas-cls", "--model", "unknown/model")
    assert f"No run of cas-cls for unknown/model in {directory}." in unknown
    # The models that have runs of the task are listed
    models = unknown.strip().splitlines()[-1].split(": ")[1].split(", ")
    assert sorted(models) == sorted(["old-org/old-model", "Other-Org/Other-Model", str(tiny_bert)])
    assert "give the run either by --task and --model, or by --run" in refused("--task", "cas-cls")
    assert "give the run either by --task and --model, or by --run" in refused()


def test_columns_of_a_model_do_not_have_its_evaluations_unless_they_are_named():
    """The LaTeX table: the name of a model gives the columns of its runs, and the evaluations of its models on the test set of other tasks are columns that are asked for whole."""
    from drbenchmark.tools.scores import build_latex_table_of_scores as table, collect_and_average_scores as collect

    data = dict.fromkeys(["some/model", "some/model [trained on cas-pos]", "writer/model [zero_shot]", "writer/model [lora]", "writer/model [lora, trained on cas-cls]"], {})
    assert table.columns_of(data, ["some/model"]) == (["some/model"], [])
    assert table.columns_of(data, ["some/model [trained on cas-pos]", "some/model"]) == (["some/model [trained on cas-pos]", "some/model"], [])
    # A decoder still has one column for each thing that its runs did with it
    assert table.columns_of(data, ["writer/model", "nothing/there"]) == (["writer/model [zero_shot]", "writer/model [lora]"], ["nothing/there"])
    assert table.columns_of(data, ["writer/model [lora, trained on cas-cls]"]) == (["writer/model [lora, trained on cas-cls]"], [])
    assert [name for name in data if collect.of_an_evaluation(name)] == ["some/model [trained on cas-pos]", "writer/model [lora, trained on cas-cls]"]


def test_columns_of_a_model_do_not_have_the_runs_of_another_optimizer_unless_they_are_named():
    """The LaTeX table: the name of a model gives the columns of its runs with AdamW, and the runs that another optimizer trained are columns that are asked for whole."""
    from drbenchmark.tools.scores import build_latex_table_of_scores as table, collect_and_average_scores as collect

    data = dict.fromkeys(["some/model", "some/model [muon]", "some/model [muon, trained on cas-pos]", "writer/model [zero_shot]", "writer/model [lora]",
                          "writer/model [lora, muon]", "writer/model [zero_shot, prompt muon]", "other/model [muon]"], {})
    assert table.columns_of(data, ["some/model"]) == (["some/model"], [])
    assert table.columns_of(data, ["some/model", "some/model [muon]"]) == (["some/model", "some/model [muon]"], [])
    assert table.columns_of(data, ["Some/Model [muon]", "some/model [muon, trained on cas-pos]"]) == (["some/model [muon]", "some/model [muon, trained on cas-pos]"], [])
    # A decoder has one column for each thing that its runs did with it, with AdamW: a prompt that has the name of an optimizer is a prompt
    assert table.columns_of(data, ["writer/model"]) == (["writer/model [zero_shot]", "writer/model [lora]", "writer/model [zero_shot, prompt muon]"], [])
    assert table.columns_of(data, ["writer/model [lora, muon]"]) == (["writer/model [lora, muon]"], [])
    # A model that only has such runs has no column under its name alone
    assert table.columns_of(data, ["other/model", "other/model [muon]"]) == (["other/model [muon]"], ["other/model"])
    assert [name for name in data if collect.of_another_optimizer(name)] == [
        "some/model [muon]", "some/model [muon, trained on cas-pos]", "writer/model [lora, muon]", "other/model [muon]"]
    # The AdamW of the library is no other optimizer: a run has no value for it
    assert not collect.of_another_optimizer("some/model [adamw]") and not collect.of_another_optimizer("some/model") and not collect.of_another_optimizer("muon")
    # The title of such a column has its optimizer
    assert table.title_of("nothing/there [muon]").endswith(" [muon]") and table.title_of("nothing/there [lora, muon]").endswith(" [lora, muon]")


def test_evaluations_of_a_decoder_are_named_with_what_its_run_did_and_with_the_task_of_its_run():
    """The column of the evaluations of a decoder: what the runs of its other columns did with it, then the task that the run asked about first."""
    from drbenchmark.tools.scores import collect_and_average_scores as collect

    named = collect.name_of_the_runs
    assert named({"architecture": "decoder", "method": "lora", "trained_on": "cas-cls"}, "writer/model") == "writer/model [lora, trained on cas-cls]"
    few = {"architecture": "decoder", "method": "few_shot", "shots": 5, "shot_selection": "semantic", "prompt": "short", "trained_on": "e3c-ner_clinical"}
    assert named(few, "writer/model") == "writer/model [few_shot 5, semantic, prompt short, trained on e3c-ner_clinical]"
    assert named({**few, "trained_on": None}, "writer/model") == "writer/model [few_shot 5, semantic, prompt short]"
    assert named({"architecture": "decoder", "method": "one_shot", "shots": 1}, "writer/model") == "writer/model [one_shot]"
    # An encoder is fine-tuned in one way: its evaluations name the task of its run alone
    assert named({"architecture": "encoder", "trained_on": "cas-pos"}, "some/model") == named({"trained_on": "cas-pos"}, "some/model") == "some/model [trained on cas-pos]"
    # Another optimizer than the AdamW of the library is named after what the run did with its model, and before its prompt and the task of its run
    assert named({"optimizer": "muon"}, "some/model") == named({"architecture": "encoder", "method": "full_finetuning", "optimizer": "muon"}, "some/model") == "some/model [muon]"
    assert named({"optimizer": None}, "some/model") == named({}, "some/model") == "some/model"
    assert named({"optimizer": "muon", "trained_on": "cas-pos"}, "some/model") == "some/model [muon, trained on cas-pos]"
    assert named({"architecture": "decoder", "method": "lora", "optimizer": "muon"}, "writer/model") == "writer/model [lora, muon]"
    assert named({"architecture": "decoder", "method": "dora", "optimizer": "muon", "prompt": "short", "trained_on": "cas-cls"}, "writer/model") == "writer/model [dora, muon, prompt short, trained on cas-cls]"
    assert named({"architecture": "decoder", "method": "lora", "optimizer": None, "prompt": "default"}, "writer/model") == "writer/model [lora]"
    assert collect.of_an_evaluation("some/model [muon, trained on cas-pos]") and not collect.of_an_evaluation("some/model [muon]")
    assert collect.of_an_evaluation("writer/model [few_shot 5, trained on cas-cls]") and not collect.of_an_evaluation("writer/model [few_shot 5]")
