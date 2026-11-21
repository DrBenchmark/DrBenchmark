"""Count in how many sub-word tokens the tokenizer of each model splits the words of each dataset.

The number of tokens per word of every example of the test sets is written in
`reports/tokens.json`. Its averages are printed as the rows of a LaTeX table.
"""

import os
import json
import argparse

from transformers import AutoTokenizer

from ...corpus.store import load_benchmark_dataset
from ...model.store import local_model, models_to_evaluate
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
]

# Names of the models in the table
mapping = {
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": "PubMedBERT",
    "Dr-BERT/DrBERT-7GB": "DrBERT 7GB",
    "Dr-BERT/DrBERT-4GB-CP-PubMedBERT": "DrBERT CP PubMedBERT",
    "camembert-base": "CamemBERT",
    "almanach/camembert-base": "CamemBERT",
    "almanach/camemberta-base": "CamemBERTa",
    "almanach/camembert-bio-base": "CamemBERT-BIO",
    "flaubert/flaubert_base_uncased": "FlauBERT",
    "emilyalsentzer/Bio_ClinicalBERT": "ClinicalBERT",
    "xlm-roberta-base": "XLM-RoBERTa",
    "FacebookAI/xlm-roberta-base": "XLM-RoBERTa",
    "distilbert-base-uncased": "DistilBERT",
    "distilbert/distilbert-base-uncased": "DistilBERT",
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=str, nargs='+', required=False, default=None,
                        help="Name or path of the models to analyse (default: the models of models.txt).")
    parser.add_argument("--offline", action="store_true",
                        help="Read the models and the datasets where `python -m drbenchmark.model.cli download` and "
                             "`python -m drbenchmark.corpus.cli download` save them, instead of the HuggingFace Hub.")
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

        for task in tasks:

            t_key = f"{task['model']}-{task['subset']}"

            if t_key not in test_sets:
                test_sets[t_key] = load_benchmark_dataset(task['model'], task['subset'], args.offline, trust_remote_code=True)["test"]

            print(f">> {t_key}")

            for e in test_sets[t_key]:

                # print(e)

                if task["model"].lower().find("quaero") != -1 or task["model"].lower().find("e3c") != -1 or task["model"].lower().find("mantragsc") != -1 or task["model"].lower().find("essai") != -1 or task["model"].lower().find("cas") != -1:

                    if len(e["tokens"]) == 0:
                        nbr_tokens = 0
                    else:
                        output = tokenizer(list(e["tokens"]), is_split_into_words=True)["input_ids"]
                        nbr_tokens = float(len(output) / len(e["tokens"]))
                        # print(float(len(output)))
                        # print(len(e["tokens"]))

                if task["model"].lower().find("frenchmedmcqa") != -1:
                    text = f"{e['question']} {tokenizer.sep_token} " + f" {tokenizer.sep_token} ".join([e[f"answer_{letter}"] for letter in ["a", "b", "c", "d", "e"]])
                    tokens = text.split(" ")
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("morfitt") != -1:
                    tokens = e['abstract'].split(" ")
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft") != -1 and task["subset"] == "task_1":
                    text = f"{tokenizer.cls_token} {e['source']} {tokenizer.sep_token}  {e['cible']} {tokenizer.eos_token}"
                    tokens = text.split(" ")
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft") != -1 and task["subset"] == "task_2":
                    text = f"{e['source']} {tokenizer.sep_token} (1) {e['cible_1']} {tokenizer.sep_token} (2) {e['cible_2']} {tokenizer.sep_token} (3) {e['cible_3']}"
                    tokens = text.split(" ")
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("clister") != -1:
                    text = f"{e['text_1']} {tokenizer.sep_token} {e['text_2']}"
                    tokens = text.split(" ")
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("diamed") != -1:
                    text = f"{e['clinical_case']}"
                    tokens = text.split(" ")
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("pxcorpus") != -1:
                    tokens = e['tokens']
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft2019") != -1:
                    tokens = e['tokens']
                    if len(tokens) <= 0:
                        continue
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft2021") != -1 and task["subset"] == "ner":
                    tokens = e['tokens']
                    if len(tokens) <= 0:
                        continue
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                if task["model"].lower().find("deft2021") != -1 and task["subset"] == "cls":
                    tokens = e['text'].split(" ")
                    if len(tokens) <= 0:
                        continue
                    output = tokenizer(list(tokens), is_split_into_words=True)["input_ids"]
                    nbr_tokens = float(len(output) / len(tokens))

                matrix_avg_tokens_per_word[t_key][m].append(nbr_tokens)
                del nbr_tokens

    with open(os.path.join(paths.REPORTS_DIR, "tokens.json"), 'w') as f:
        json.dump(matrix_avg_tokens_per_word, f, indent=4)
    print("JSON file saved!")

    # A model without a name for the table keeps its own
    first_row = " & " + " & ".join([mapping.get(m, m) for m in models]) + "\\\\"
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
