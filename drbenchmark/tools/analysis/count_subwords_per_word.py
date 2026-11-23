"""Count in how many sub-word tokens the tokenizer of each model splits the words of each dataset.

The number of tokens per word of every example of the test sets is written in
`reports/tokens.json`. Its averages are printed as the rows of a LaTeX table.

The words are split as the tasks that label words give them to the tokenizer: as in the sentence
that they make, see `drbenchmark.model.encoders.token_classification`.
"""

import os
import json
import argparse

from transformers import AutoTokenizer

from ...corpus.store import load_for_tool
from ...model.encoders.token_classification import reads_the_space_before_a_word, with_their_spaces
from ...model.store import local_model, models_to_evaluate, short_name
from ...task.base import tokens_of_a_text
from ... import paths

# The datasets: "model" is their name on the HuggingFace Hub
tasks = [
    # {"model": "DrBenchmark/DEFT2019", "subset": None},
    {"model": "DrBenchmark/DEFT2021", "subset": "cls"},
    {"model": "DrBenchmark/DEFT2021", "subset": "ner"},

    {"model": "DrBenchmark/QUAERO", "subset": "emea"},
    {"model": "DrBenchmark/QUAERO", "subset": "medline"},
    {"model": "DrBenchmark/MANTRAGSC", "subset": "fr_emea"},
    {"model": "DrBenchmark/MANTRAGSC", "subset": "fr_medline"},
    {"model": "DrBenchmark/MANTRAGSC", "subset": "fr_patents"},
    {"model": "DrBenchmark/FrenchMedMCQA", "subset": None},
    {"model": "DrBenchmark/MORFITT", "subset": None},
    {"model": "DrBenchmark/E3C", "subset": "French_clinical"},
    {"model": "DrBenchmark/E3C", "subset": "French_temporal"},
    {"model": "DrBenchmark/CLISTER", "subset": None},
    {"model": "DrBenchmark/DEFT2020", "subset": "task_1"},
    {"model": "DrBenchmark/DEFT2020", "subset": "task_2"},
    {"model": "DrBenchmark/DiaMED", "subset": None},
    {"model": "DrBenchmark/PxCorpus", "subset": None},

    {"model": "DrBenchmark/ESSAI", "subset": "pos"},
    {"model": "DrBenchmark/ESSAI", "subset": "ner_neg"},
    {"model": "DrBenchmark/ESSAI", "subset": "ner_spec"},
    {"model": "DrBenchmark/ESSAI", "subset": "cls"},

    {"model": "DrBenchmark/CAS", "subset": "pos"},
    {"model": "DrBenchmark/CAS", "subset": "ner_neg"},
    {"model": "DrBenchmark/CAS", "subset": "ner_spec"},
    {"model": "DrBenchmark/CAS", "subset": "cls"},

    # The corpora that were added since the paper: "texts" are the columns of the texts of their examples, "words" the one of the words of their sentences
    {"model": "DrBenchmark/MediQAl", "subset": "mcqu", "texts": ("clinical_case", "question", "answer_a", "answer_b", "answer_c", "answer_d", "answer_e")},
    {"model": "DrBenchmark/MediQAl", "subset": "mcqm", "texts": ("clinical_case", "question", "answer_a", "answer_b", "answer_c", "answer_d", "answer_e")},
    {"model": "DrBenchmark/MedExpQA", "subset": None, "texts": ("question", "answer_a", "answer_b", "answer_c", "answer_d", "answer_e")},
    {"model": "DrBenchmark/PARHAF", "subset": None, "texts": ("text",)},
    {"model": "DrBenchmark/FRACCO", "subset": None, "words": "tokens"},
    {"model": "DrBenchmark/FRASIMED", "subset": "distemist", "words": "tokens"},
    {"model": "DrBenchmark/FrBMedQA", "subset": None, "texts": ("question", "candidates", "passage")},
]


def sub_tokens(tokenizer, words):
    """The sub-tokens of the words of a sentence, with the tokens that the tokenizer adds: the words are split as in the sentence that they make."""
    words = list(words)
    if reads_the_space_before_a_word(tokenizer):
        words = with_their_spaces(words)
    return tokenizer(words, is_split_into_words=True)["input_ids"]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=str, nargs='+', required=False, default=None,
                        help="Name or path of the models to analyse (default: the models of models.yaml).")
    parser.add_argument("--offline", action="store_true",
                        help="Do not use the network: the models and the corpora have to be saved already "
                             "(`python -m drbenchmark.model.cli download`, `python -m drbenchmark.corpus.cli download`).")
    return parser.parse_args()


def main():
    args = arguments()
    models = args.models if args.models is not None else models_to_evaluate()

    matrix_avg_tokens_per_word = {f"{t['model']}-{t['subset']}": {m: [] for m in models} for t in tasks}
    # Test set of each dataset, read once for all the models
    test_sets = {}

    for m in models:

        print(f">> {m}")

        tokenizer = AutoTokenizer.from_pretrained(local_model(m, args.offline))
        # The tokens that the tasks write in the text of an example
        first, between, last = tokens_of_a_text(tokenizer)

        for task in tasks:

            t_key = f"{task['model']}-{task['subset']}"

            if t_key not in test_sets:
                test_sets[t_key] = load_for_tool(task['model'], task['subset'], args.offline)["test"]

            print(f">> {t_key}")

            for e in test_sets[t_key]:

                # print(e)

                if task["model"].lower().find("quaero") != -1 or task["model"].lower().find("e3c") != -1 or task["model"].lower().find("mantragsc") != -1 or task["model"].lower().find("essai") != -1 or task["model"].lower().find("cas") != -1:

                    if len(e["tokens"]) == 0:
                        nbr_tokens = 0
                    else:
                        output = sub_tokens(tokenizer, e["tokens"])
                        nbr_tokens = float(len(output) / len(e["tokens"]))
                        # print(float(len(output)))
                        # print(len(e["tokens"]))

                if task["model"].lower().find("frenchmedmcqa") != -1:
                    text = f"{e['question']} {between} " + f" {between} ".join([e[f"answer_{letter}"] for letter in ["a", "b", "c", "d", "e"]])
                    tokens = text.split(" ")
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if "words" in task:
                    tokens = e[task["words"]]
                    if len(tokens) <= 0:
                        continue
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if "texts" in task:
                    text = f" {between} ".join(e[column] for column in task["texts"] if e[column])
                    tokens = text.split(" ")
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("morfitt") != -1:
                    tokens = e['abstract'].split(" ")
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft") != -1 and task["subset"] == "task_1":
                    text = f"{first} {e['source']} {between}  {e['cible']} {last}"
                    tokens = text.split(" ")
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft") != -1 and task["subset"] == "task_2":
                    text = f"{e['source']} {between} (1) {e['cible_1']} {between} (2) {e['cible_2']} {between} (3) {e['cible_3']}"
                    tokens = text.split(" ")
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("clister") != -1:
                    text = f"{e['text_1']} {between} {e['text_2']}"
                    tokens = text.split(" ")
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("diamed") != -1:
                    text = f"{e['clinical_case']}"
                    tokens = text.split(" ")
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("pxcorpus") != -1:
                    tokens = e['tokens']
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft2019") != -1:
                    tokens = e['tokens']
                    if len(tokens) <= 0:
                        continue
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft2021") != -1 and task["subset"] == "ner":
                    tokens = e['tokens']
                    if len(tokens) <= 0:
                        continue
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft2021") != -1 and task["subset"] == "cls":
                    tokens = e['text'].split(" ")
                    if len(tokens) <= 0:
                        continue
                    output = sub_tokens(tokenizer, tokens)
                    nbr_tokens = float(len(output) / len(tokens))

                matrix_avg_tokens_per_word[t_key][m].append(nbr_tokens)
                del nbr_tokens

    with open(os.path.join(paths.REPORTS_DIR, "tokens.json"), 'w') as f:
        json.dump(matrix_avg_tokens_per_word, f, indent=4)
    print("JSON file saved!")

    # A model without a name for the table keeps its own
    first_row = " & " + " & ".join([short_name(m) for m in models]) + "\\\\"
    print(first_row)

    for t in list(matrix_avg_tokens_per_word.keys()):

        print(f"{t.replace('DrBenchmark/', '').replace('-', ' ').replace('_', ' ').replace('None', '')} & ", end="")

        values = []

        for m in matrix_avg_tokens_per_word[t]:

            v = sum(matrix_avg_tokens_per_word[t][m]) / len(matrix_avg_tokens_per_word[t][m])
            values.append(str(round(v, 2)))

        print(" & ".join(values) + " \\\\", end="")
        print()


if __name__ == '__main__':
    main()
