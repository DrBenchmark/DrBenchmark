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
from helpers import Task, copy_package, read_json, run_tool, use_repository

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


def test_build_latex_table_of_scores(repository, elsewhere):
    (repository / "reports" / "overall_averaged_metrics.json").write_text(json.dumps({
        "Dr-BERT/DrBERT-7GB": {
            "cas|pos|1.0": {"overall_f1": 0.9, "overall_accuracy": 0.95},
            "cas|cls|1.0": {"macro_f1": 0.5, "weighted_f1": 0.625},
            "clister|regr|1.0": {"edrm": 0.75, "spearman_correlation_coef": 0.8},
            "frenchmedmcqa|mcqa|1.0": {"hamming_score": 0.3, "exact_match": 0.125},
            "mediqal|mcqa_mcqm|1.0": {"hamming_score": 0.5, "exact_match": 0.25},
        },
        "another/model": {"cas|pos|1.0": {"overall_f1": 0.8, "overall_accuracy": 0.85}},
    }))
    # The short name of a model is the one of `models.yaml`, whatever the name that is given: here, the short name in lower case
    (repository / "models.yaml").write_text("CamemBERT: almanach/camembert-base\nDrBERT-FS: Dr-BERT/DrBERT-7GB\n")
    completed = run_tool(
        "build-latex-table-of-scores", repository, "--models", "Dr-BERT/DrBERT-7GB", "another/model", cwd=elsewhere,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]

    table = completed.stdout[completed.stdout.index("\\begin{table*}"):]
    # Two columns for the dataset and the task, and one per model: a model without a short name keeps its own
    assert "\\begin{tabular}{|l|l|c|c|}\n" in table
    assert "\\textbf{Dataset} & \\textbf{Task} & \\textbf{DrBERT-FS} & \\textbf{another/model} \\\\ " in table
    # One row per task of the first model, with the score of its kind of task
    assert "\\multirow{2}{*}{CAS} & POS & 90.0 & 80.0 \\\\ " in table
    assert " & CLS & 62.5 & - \\\\ " in table
    assert "\\multirow{2}{*}{CLISTER} & REGR & 0.75 / 0.8 & - \\\\ " in table
    assert "\\multirow{2}{*}{FRENCHMEDMCQA} & MCQA & 30.0 / 12.5 & - \\\\ " in table
    # The two scores of every task whose questions have answers to choose among
    assert "\\multirow{2}{*}{MEDIQAL} & MCQA_MCQM & 50.0 / 25.0 & - \\\\ " in table
    assert table.count(" \\\\ ") == 6


def test_build_latex_table_of_the_models_file(repository, elsewhere):
    """Without `--models`, the columns are the models of `models.yaml`, but its comments."""
    (repository / "models.yaml").write_text("# The models to evaluate\nCamemBERT: almanach/camembert-base\n\nDrBERT-FS: Dr-BERT/DrBERT-7GB\n")
    scores = {"cas|pos|1.0": {"overall_f1": 0.5, "overall_accuracy": 0.5}}
    (elsewhere / "averages.json").write_text(json.dumps({"almanach/camembert-base": scores, "Dr-BERT/DrBERT-7GB": scores}))

    # A path given on the command line is relative to the current directory
    completed = run_tool("build-latex-table-of-scores", repository, "--results", "averages.json", cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "\\textbf{Dataset} & \\textbf{Task} & \\textbf{CamemBERT} & \\textbf{DrBERT-FS} \\\\ " in completed.stdout
    assert "\\begin{tabular}{|l|l|c|c|}\n" in completed.stdout


def test_latex_table_has_a_column_for_each_way_a_decoder_was_asked(repository, elsewhere):
    """The runs of a decoder are gathered by what they did with it: each of them is a column, after the short name of the model."""
    (repository / "models.yaml").write_text("encoders:\n  DrBERT-FS: Dr-BERT/DrBERT-7GB\ndecoders:\n  Writer: some/writer\n  Other: other/writer\n")
    scores = {"cas|cls|1.0": {"macro_f1": 0.5, "weighted_f1": 0.5}}
    (elsewhere / "averages.json").write_text(json.dumps({
        "some/writer [zero_shot]": scores, "Dr-BERT/DrBERT-7GB": scores, "some/writer [few_shot 5]": scores,
        "some/writer [lora, prompt short]": scores, "some/writers [zero_shot]": scores}))
    completed = run_tool("build-latex-table-of-scores", repository, "--results", "averages.json", cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    # In the order of the models of the file, then in the one of the scores: a model that has no score keeps its column
    assert ("\\textbf{Dataset} & \\textbf{Task} & \\textbf{DrBERT-FS} & \\textbf{Writer [zero\\_shot]} & \\textbf{Writer [few\\_shot 5]} & "
            "\\textbf{Writer [lora, prompt short]} & \\textbf{Other} \\\\ ") in completed.stdout
    assert "\\begin{tabular}{|l|l|c|c|c|c|c|}\n" in completed.stdout and " & CLS & 50.0 & 50.0 & 50.0 & 50.0 & - \\\\ " in completed.stdout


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
