"""Draw the score of the models on each task, for the proportions of the training set they were trained on.

The scores are read in `reports/results.json`, which `collect_and_average_scores.py` writes, and
averaged over the runs. One figure per task is written in `reports/fewshot/`, with one
line per model that has a name below. The proportions are 0.25, 0.5, 0.75 and 1.0.
"""

import os
import json
import argparse

import matplotlib.pyplot as plt

from ... import paths

# Names of the models in the figures: the other models are not drawn
mapping = {
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": "PubMedBERT",
    "microsoft/Biomednlp-PubmedBERT-base-uncased-abstract": "OLD-PubMedBERT",
    "Dr-BERT/DrBERT-7GB": "DrBERT-FS",
    "Dr-BERT/DrBERT-4GB-CP-PubMedBERT": "DrBERT-CP",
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

mapping_line = {
    "CamemBERTa": "-",
    "CamemBERT": "--",
    "CamemBERT-BIO": "-.",
    "DrBERT-FS": ":",
    "DrBERT-CP": "-.",
    "PubMedBERT": "-",
    "FlauBERT": "--",
    "XLM-RoBERTa": "-",
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=str, required=False, default=os.path.join(paths.REPORTS_DIR, "results.json"),
                        help="Path to the scores of the runs (default: reports/results.json).")
    return parser.parse_args()


def main():
    args = arguments()

    with open(args.results) as f:
        results = json.load(f)

    avg_results = {}

    for model in results:

        # print(model)

        if model not in avg_results:
            avg_results[model] = {}

        for task in results[model]:

            if task not in avg_results[model]:
                avg_results[model][task] = {}

            # print(task)

            for metric in results[model][task].keys():

                avg = sum(results[model][task][metric]) / len(results[model][task][metric])
                # print(">> ", metric , "-", avg)

                if metric not in avg_results[model][task]:
                    avg_results[model][task][metric] = -1

                avg_results[model][task][metric] = avg

    bottom = [0.25, 0.50, 0.75, 1.0]
    # bottom = [0.0, 0.25, 0.50, 0.75, 1.0]

    results_fewshot = {}

    for model in avg_results:

        for taskf in avg_results[model]:

            corpus, task, fewshot = taskf.split("|")
            idx_fewshot = bottom.index(float(fewshot))

            key = f"{corpus}|{task}"

            if key not in results_fewshot:
                results_fewshot[key] = {}

            if model not in results_fewshot[key]:
                results_fewshot[key][model] = [0.0] * len(bottom)
                # results_fewshot[key][model] = [0.0] * len(bottom)

            if task.find("regr") != -1 or task.find("regr") != -1:
                metric = float(f"{round(avg_results[model][taskf]['edrm'] * 100, 2)}")
                # metric = f"{round(avg_results[model][taskf]['edrm'], 2)}" + " / " + f"{round(avg_results[model][taskf]['spearman_correlation_coef'], 2)}"

            elif task.find("mcqa") != -1:
                metric = float(f"{round(avg_results[model][taskf]['hamming_score'] * 100, 2)}")
                # metric = f"{round(avg_results[model][taskf]['hamming_score'], 2)} / {round(avg_results[model][taskf]['exact_match'], 2)}"

            elif task.find("pos") != -1 or task.find("ner") != -1:
                metric = float(f"{round(avg_results[model][taskf]['overall_f1'] * 100, 2)}")
                # metric = f"{round(avg_results[model][taskf]['overall_f1'], 2)}"

            else:
                metric = float(f"{round(avg_results[model][taskf]['weighted_f1'] * 100, 2)}")
                # metric = f"{round(avg_results[model][taskf]['weighted_f1'] * 100, 2)}"

            results_fewshot[key][model][idx_fewshot] = metric

    os.makedirs(os.path.join(paths.REPORTS_DIR, "fewshot"), exist_ok=True)

    for key in results_fewshot:

        corpus, task = key.split("|")

        min_val = 100
        max_val = 0

        for model in results_fewshot[key]:
            if model not in mapping:
                continue
            values = [float(v) for v in results_fewshot[key][model]]
            model_name = mapping[model]
            # A model without a style of line is drawn with a solid one
            model_linestyle = mapping_line.get(model_name, "-")

            if min(values) < min_val:
                min_val = min(values)

            if max(values) > max_val:
                max_val = max(values)

            plt.plot(bottom, values, label=model_name, linestyle=model_linestyle)

        plt.legend(loc="lower right", prop={'size': 15})

        if max_val + 5 > 100:
            max_val = 100
        else:
            max_val = max_val + 5

        plt.ylim(min_val - 5, max_val)
        plt.xticks(bottom, [0.25, 0.50, 0.75, 1.0])

        plt.tight_layout()

        output_name = os.path.join(paths.REPORTS_DIR, "fewshot", f"{corpus}@{task}.pdf")
        print(output_name)
        plt.savefig(output_name, bbox_inches='tight', pad_inches=0)
        plt.clf()


if __name__ == '__main__':
    main()
