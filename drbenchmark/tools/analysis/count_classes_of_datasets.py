"""Count the classes of every dataset of the benchmark, and draw their distribution.

The classes of the training, validation and test sets are counted for each task and
written in `reports/classes_distribution.json`. One figure per task is written in
`reports/distributions/`: the three sets are drawn in turn in the same file, which ends
with the distribution of the test set.
"""

import os
import json
import argparse
from collections import Counter

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from ...corpus.store import class_names as label_names, load_for_tool
from ... import paths

# The tasks: "corpus" is the name of their dataset on the HuggingFace Hub
tasks = [
    {"corpus": "DrBenchmark/QUAERO", "subset": "emea", "task": None},
    {"corpus": "DrBenchmark/QUAERO", "subset": "medline", "task": None},
    {"corpus": "DrBenchmark/MANTRAGSC", "subset": "fr_emea", "task": None},
    {"corpus": "DrBenchmark/MANTRAGSC", "subset": "fr_medline", "task": None},
    {"corpus": "DrBenchmark/MANTRAGSC", "subset": "fr_patents", "task": None},
    {"corpus": "DrBenchmark/FrenchMedMCQA", "subset": None, "task": 1},
    {"corpus": "DrBenchmark/FrenchMedMCQA", "subset": None, "task": 2},
    {"corpus": "DrBenchmark/MORFITT", "subset": None, "task": None},
    {"corpus": "DrBenchmark/E3C", "subset": "French_clinical", "task": None},
    {"corpus": "DrBenchmark/E3C", "subset": "French_temporal", "task": None},
    {"corpus": "DrBenchmark/CLISTER", "subset": None, "task": None},
    {"corpus": "DrBenchmark/DEFT2020", "subset": "task_1", "task": None},
    {"corpus": "DrBenchmark/DEFT2020", "subset": "task_2", "task": None},
    {"corpus": "DrBenchmark/PxCorpus", "subset": None, "task": 1},
    {"corpus": "DrBenchmark/PxCorpus", "subset": None, "task": 2},
    {"corpus": "DrBenchmark/DiaMED", "subset": None, "task": None},
    # {"corpus": "DrBenchmark/DEFT2019", "subset": None, "task": None},
    {"corpus": "DrBenchmark/DEFT2021", "subset": "cls", "task": None},
    {"corpus": "DrBenchmark/DEFT2021", "subset": "ner", "task": None},

    {"corpus": "DrBenchmark/CAS", "subset": "pos", "task": None},
    {"corpus": "DrBenchmark/CAS", "subset": "cls", "task": None},
    {"corpus": "DrBenchmark/CAS", "subset": "ner_neg", "task": None},
    {"corpus": "DrBenchmark/CAS", "subset": "ner_spec", "task": None},

    {"corpus": "DrBenchmark/ESSAI", "subset": "pos", "task": None},
    {"corpus": "DrBenchmark/ESSAI", "subset": "cls", "task": None},
    {"corpus": "DrBenchmark/ESSAI", "subset": "ner_neg", "task": None},
    {"corpus": "DrBenchmark/ESSAI", "subset": "ner_spec", "task": None},

    # The corpora that were added since the paper: "column" is the column of the classes of their examples
    {"corpus": "DrBenchmark/MediQAl", "subset": "mcqu", "task": None, "column": "correct_answers"},
    {"corpus": "DrBenchmark/MediQAl", "subset": "mcqm", "task": None, "column": "correct_answers"},
    {"corpus": "DrBenchmark/MedExpQA", "subset": None, "task": None, "column": "correct_answers"},
    {"corpus": "DrBenchmark/PARHAF", "subset": None, "task": None, "column": "specialty"},
    {"corpus": "DrBenchmark/FRACCO", "subset": None, "task": None, "column": "ner_tags"},
    {"corpus": "DrBenchmark/FRASIMED", "subset": "distemist", "task": None, "column": "ner_tags"},
    {"corpus": "DrBenchmark/FrBMedQA", "subset": None, "task": None, "column": "answer"},
]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true",
                        help="Do not use the network: the corpora have to be saved already (`python -m drbenchmark.corpus.cli download`).")
    return parser.parse_args()


def main():
    args = arguments()

    tasks_classes = {f"{t['corpus']}-{t['subset']}-{t['task']}": {
        "train": [],
        "validation": [],
        "test": [],
    } for t in tasks}

    for subset in ["train", "validation", "test"]:

        for task in tasks:

            dataset = load_for_tool(task['corpus'], task['subset'], args.offline)[subset]

            t_key = f"{task['corpus']}-{task['subset']}-{task['task']}"
            print(f">> {t_key}")

            for e in dataset:

                # print(e)

                if task["corpus"].lower().find("quaero") != -1 or task["corpus"].lower().find("mantragsc") != -1:

                    label_list = dataset.features["ner_tags"].feature.names
                    current_classes = [label_list[n] for n in e['ner_tags']]

                if task["corpus"].lower().find("e3c") != -1:

                    label_list = dataset.features["ner_tags"].feature.names
                    current_classes = [label_list[n] for n in e['ner_tags']]

                if (task["corpus"].lower().find("essai") != -1 or task["corpus"].lower().find("cas") != -1) and task["subset"] == "pos":

                    label_list = label_names(dataset.features["pos_tags"])
                    current_classes = [label_list[n] for n in e['pos_tags']]

                if (task["corpus"].lower().find("essai") != -1 or task["corpus"].lower().find("cas") != -1) and task["subset"].find("ner_") != -1:

                    label_list = label_names(dataset.features["ner_tags"])
                    current_classes = [label_list[n] for n in e['ner_tags']]

                if (task["corpus"].lower().find("essai") != -1 or task["corpus"].lower().find("cas") != -1) and task["subset"] == "cls":

                    label_list = dataset.features["label"].names
                    current_classes = [label_list[e['label']]]

                if task["corpus"].lower().find("frenchmedmcqa") != -1 and task["task"] == 1:

                    label_list = dataset.features["correct_answers"].feature.names
                    current_classes = [label_list[n] for n in e['correct_answers']]

                if task["corpus"].lower().find("frenchmedmcqa") != -1 and task["task"] == 2:

                    label_list = dataset.features["number_correct_answers"].names
                    current_classes = [label_list[n] for n in [e['number_correct_answers']]]

                if task["corpus"].lower().find("morfitt") != -1:

                    label_list = dataset.features["specialities"].feature.names
                    current_classes = [label_list[n] for n in e['specialities']]

                if task["corpus"].lower().find("deft2021") != -1 and task["subset"] == "cls":

                    label_list = dataset.features["specialities"].feature.names
                    current_classes = [label_list[n] for n in e['specialities']]

                if task["corpus"].lower().find("deft2021") != -1 and task["subset"] == "ner":

                    label_list = dataset.features["ner_tags"].feature.names
                    current_classes = [label_list[n] for n in e['ner_tags']]

                if task["corpus"].lower().find("deft2019") != -1:

                    label_list = dataset.features["ner_tags"].feature.names
                    current_classes = [label_list[n] for n in e['ner_tags']]

                if task["corpus"].lower().find("pxcorpus") != -1 and task["task"] == 1:

                    label_list = dataset.features["ner_tags"].feature.names
                    current_classes = [label_list[n] for n in e['ner_tags']]

                if task["corpus"].lower().find("pxcorpus") != -1 and task["task"] == 2:

                    label_list = dataset.features["label"].names
                    current_classes = [label_list[n] for n in [e['label']]]

                if task["corpus"].lower().find("diamed") != -1:

                    label_list = dataset.features["icd-10"].names
                    current_classes = [label_list[n] for n in [e['icd-10']]]

                if task["corpus"].lower().find("deft2020") != -1 and task["subset"] == "task_1":
                    current_classes = [e['moy']]

                if task["corpus"].lower().find("deft2020") != -1 and task["subset"] == "task_2":

                    label_list = dataset.features["correct_cible"].names
                    current_classes = [label_list[n] for n in [e['correct_cible']]]

                if task["corpus"].lower().find("clister") != -1:
                    current_classes = [e['label']]

                if "column" in task:

                    label_list = label_names(dataset.features[task["column"]])
                    values = e[task["column"]]
                    current_classes = [label_list[n] for n in (values if isinstance(values, list) else [values])]

                tasks_classes[t_key][subset].extend(current_classes)
                del current_classes

    os.makedirs(os.path.join(paths.REPORTS_DIR, "distributions"), exist_ok=True)

    for subset in ["train", "validation", "test"]:

        print(subset)

        for task in tasks:

            t_key = f"{task['corpus']}-{task['subset']}-{task['task']}"
            print(t_key)

            if (task["corpus"].lower().find("deft2020") != -1 and task["subset"] == "task_1") or (task["corpus"].lower().find("clister") != -1):
                sns.boxplot(x=tasks_classes[t_key][subset])
                plt.title('Distribution of the values', fontsize=16)
                plt.xlabel('Frequencies')
                plt.ylabel('Classes')
                plt.savefig(os.path.join(paths.REPORTS_DIR, "distributions", f"{t_key.replace('/', '_')}.png"), bbox_inches='tight', dpi=200)
                plt.cla()
                plt.clf()

            else:
                tasks_classes[t_key][subset] = Counter(tasks_classes[t_key][subset]).most_common(9999)
                tasks_classes[t_key][subset] = sorted(tasks_classes[t_key][subset], key=lambda tup: tup[0])

                df = pd.DataFrame({
                    'classes': [s[0] for s in tasks_classes[t_key][subset] if s[0] != "O"],
                    'frequencies': [s[1] for s in tasks_classes[t_key][subset] if s[0] != "O"]
                })
                sns.barplot(x=df.frequencies, y=df.classes, orient='h')
                plt.title('Distribution of classes', fontsize=16)
                plt.xlabel('Frequencies')
                plt.ylabel('Classes')
                plt.savefig(os.path.join(paths.REPORTS_DIR, "distributions", f"{t_key.replace('/', '_')}.png"), bbox_inches='tight', dpi=200)
                plt.cla()
                plt.clf()

            print(tasks_classes[t_key][subset])

    with open(os.path.join(paths.REPORTS_DIR, "classes_distribution.json"), 'w') as f:
        json.dump(tasks_classes, f, indent=4)
    print("JSON file saved!")


if __name__ == '__main__':
    main()
