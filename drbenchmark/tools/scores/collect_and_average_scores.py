"""Collect the scores of the runs of every task, and average them.

The runs are read in `runs/<task>/`. The scores are written in
`reports/results.json`, their averages in `reports/overall_averaged_metrics.json` and their
standard deviations in `reports/overall_std_metrics.json`.

The runs of a task are averaged for each model: they have to be trained in the same
way. When they are not, nothing is written and the runs that differ are listed.

The scores of a run are the ones that are kept of its kind of task, and the main score of its
task when a file gives it another one than these: `main_metric`, in the YAML file of the task
or in `config.yaml`.

A run that was given a number of examples (`--max_train_samples`, `--max_val_samples`,
`--max_test_samples`) is a try: it is left out, which is said.

A model is named as on the HuggingFace Hub when this name is known: it is written in
the recent runs, and looked for in `models.yaml` for the other ones.

The recent runs also say which versions of the code and of the libraries computed them, and
what they were trained on: the versions and the hardware that are not the same for every run
are listed.
"""

import os
import sys
import json
import argparse
import statistics
from glob import glob
from collections import Counter, defaultdict

from ...model.encoders import word_by_word
from ...model.methods import FULL_FINETUNING, WITHOUT_TRAINING
from ...model.store import ENCODER
from ...model.store import earlier_copy_name, models_to_evaluate, name_in_results
from ...train.arguments import NotAScore, main_metric_in_the_files
from ...train.run import ADAMW, OPTIMIZERS
from ...train.runs import limits_of, train_ratio_of
from ... import paths
from ...metrics import registry

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(x, *args, **kwargs):
        return x

# Hyper-parameters that the runs of a task do not have to share to be averaged: the seed is what
# distinguishes them, and the others say where the files are, whether the model is kept, or name
# the model and the task (the runs are averaged by model, task and proportion of the training set, which the runs
# that were computed before `train_ratio` had its name wrote as `fewshot`). The prompt of a decoder is compared by
# what it has, `prompt_digest`: neither by its name nor by its file. The main score of a task changes nothing to what a
# run computes, and the score that a run is given to choose its model is compared by the epoch that the run keeps, `kept_epoch`.
# The tasks whose test set the model of a run is also evaluated on, `test`, change nothing to the run either. The task that a
# model was trained for, `trained_on`, is in the name that the results of its evaluations are gathered under: the subset of
# its corpus is compared, and the evaluations of the models of two subsets are not averaged together.
# The task that a model was trained for, in the results of its evaluation on the test set of another task: see `predict.evaluation`
TRAINED_ON = "trained_on"
NOT_COMPARED = {
    "seed", "config", "model", "model_name", "hub_model_name", "output_dir", "run_dir", "data_dir", "offline",
    "task", "subset", "dataset", "train_ratio", "fewshot", "keep_model", "prompt", "prompt_file", "main_metric", "selection_metric", "test", TRAINED_ON,
}
EFFECTIVE_BATCH_SIZE = "effective_batch_size"
UPDATES_PER_EPOCH = "updates_per_epoch"
CORPUS_FINGERPRINT = "corpus_fingerprint"
MODEL_REVISION = "model_revision"
# The epoch whose model a run keeps, among its hyper-parameters: the runs of a similarity, of a classification and of questions say it, see `earlier_similarity`
KEPT_EPOCH = "kept_epoch"
# The sub-token whose label is the one of its word: only the runs of a model that is given its words one by one say it, see `earlier_word_by_word`
LABEL_OF_A_WORD = "label_of_a_word"
# What the seed of a run draws while the run trains: the runs that train their model say it, see `earlier_seed`
SEED_DRAWS = "seed_draws"
# What updated the weights of a run, for the runs that asked for another optimizer than the AdamW of the library: they are gathered
# under a name that has it, see `name_of_the_runs`
OPTIMIZER = "optimizer"
DESCRIPTIONS = {
    EFFECTIVE_BATCH_SIZE: "batch_size x gradient_accumulation_steps",
    UPDATES_PER_EPOCH: "measured: updates of the weights during the training / epochs",
    CORPUS_FINGERPRINT: "the examples of the corpus that the run read",
    MODEL_REVISION: "the commit, on the HuggingFace Hub, of the model that the run fine-tuned",
    "prompt_digest": "what the prompt of a decoder has: its texts, and the number of tokens that the model may generate",
    KEPT_EPOCH: ("the epoch whose model a run keeps, for a similarity, a classification and questions: a run that does not say it kept the one of the highest RMSE "
                 "of the validation set for a similarity, and of the highest accuracy for the other ones"),
    "half_precision": "the fine-tuning of an encoder with numbers of 16 bits where 32 are not needed: a run that does not say it was computed in single precision",
    "shot_selection": "how the examples that a decoder is shown are chosen: a run that does not say it drew them with its seed",
    "shot_encoder": "the encoder that says which examples are the closest to an example, for the runs that show these ones",
    "thinking": "the number of tokens that a decoder is given to think with before each answer: a run that does not say it asked its model for its answer alone",
    LABEL_OF_A_WORD: "the sub-token whose label is the one of its word, for FlauBERT on a task that labels words: a run that does not say it scored one label per sub-token",
    SEED_DRAWS: ("what the seed of a run draws while the run trains, the order of its examples and what its training drops: a run that does not say it "
                 "was trained with the order and the dropout of one seed, whatever its own"),
}
# The name of the first prompt of a task, in the recipes of the benchmark: the runs that were asked it are not named with it
FIRST_PROMPT = "default"
# What a run was computed on, among its hyper-parameters. The first scripts did not write it: they gave a run every GPU of the machine
DEVICES = "devices"
# What only the recent runs say: a run that does not say it is not known to differ from the other ones
NOT_ALWAYS_KNOWN = (UPDATES_PER_EPOCH, CORPUS_FINGERPRINT, MODEL_REVISION, DEVICES)
# A version that a run did not write
UNKNOWN = "unknown"


def names_on_the_hub(all_hyperparameters):
    """{name of a model whatever its case, as the first scripts named its copy: name of the model on the HuggingFace Hub}

    The names are the ones of `models.yaml`, then the ones that are written in the runs. When
    a model is written in several ways, with other upper case letters, the most frequent wins.
    """
    try:
        names = models_to_evaluate()
    except FileNotFoundError:
        names = []
    written = Counter(
        hyperparameters["hub_model_name"] for hyperparameters in all_hyperparameters if hyperparameters.get("hub_model_name")
    )
    names += sorted(written, key=lambda name: (-written[name], name))

    hub_names = {}
    for name in names:
        hub_names.setdefault(earlier_copy_name(name), name)
    return hub_names


def name_of_model(hyperparameters, hub_names):
    """Name under which the runs of a model are gathered: its name on the HuggingFace Hub, when it is known.

    A run names its model, `model`. The first scripts did not: in offline mode, they only
    wrote the local copy of the model, whose name is in lower case,
    `../../../models/dr-bert_drbert-7gb`. The name is then looked for in `hub_names`; when it
    is not there, it is rebuilt from the name of the directory.
    """
    name = name_in_results(hyperparameters)
    return hub_names.get(earlier_copy_name(name), name)


def name_of_the_runs(hyperparameters, model):
    """The name under which runs are gathered, in the scores and in the tables: their model, and for a decoder what they did with it.

    An encoder is fine-tuned in one way: its runs have its name. A decoder is asked as it is, after
    examples, or once it is trained: `model [zero_shot]`, `model [few_shot 5]`, `model [lora]`. How
    its examples are chosen is named when they are not drawn with the seed of the run, `model
    [few_shot 5, balanced]`, the tokens that it is given to think with when it is given some,
    `model [zero_shot, thinking 512]`, and its prompt when it is not the first one of the tasks:
    `model [zero_shot, prompt short]`. Each of them is a column of the tables.

    The runs whose weights another optimizer than AdamW updated are named with it, whatever their
    model: `model [muon]` for an encoder, and `model [lora, muon]` for a decoder. They are compared
    with the runs of AdamW, and not averaged with them.

    The results of the evaluation of a model on the test set of another task than the one that it
    was trained for are gathered apart from the runs of this task, under the name of the model and
    the task of its training: `model [trained on cas-pos]`. See `of_an_evaluation`. The ones of a
    decoder name what its run did with it first: `model [few_shot 5, trained on cas-cls]` has the
    answers of the model after the examples of `cas-cls` that the run shows, and `model [lora,
    trained on cas-cls]` the ones of the model that the run trained.
    """
    trained_on, optimizer = hyperparameters.get(TRAINED_ON), hyperparameters.get(OPTIMIZER)
    of_a_decoder = hyperparameters.get("architecture", ENCODER) != ENCODER
    what = []
    if of_a_decoder:
        what.append(str(hyperparameters.get("method")))
        if hyperparameters.get("shots") not in (None, 1):
            what[0] += f" {hyperparameters['shots']}"
        if hyperparameters.get("shot_selection") is not None:
            what.append(str(hyperparameters['shot_selection']))
        if hyperparameters.get("thinking") is not None:
            what.append(f"thinking {hyperparameters['thinking']}")
    if optimizer is not None:
        what.append(str(optimizer))
    if of_a_decoder and hyperparameters.get("prompt") not in (None, FIRST_PROMPT):
        what.append(f"prompt {hyperparameters['prompt']}")
    if trained_on is not None:
        what.append(f"trained on {trained_on}")
    return f"{model} [{', '.join(what)}]" if what else model


def of_another_optimizer(name):
    """Whether a name of the scores is the one of runs whose weights another optimizer than the AdamW of the library updated: `model [muon]`, `model [lora, muon]`."""
    return any(what in OPTIMIZERS and what != ADAMW for what in name.partition(" [")[2].rstrip("]").split(", "))


def of_an_evaluation(name):
    """Whether a name that runs are gathered under is the one of the evaluations of a model on the test set of another task than its own."""
    return "trained on " in name.partition(" [")[2]


def normalise(value):
    """A value that can be compared between runs written by different versions of the scripts.

    The learning rate, for instance, was written as the string "1e-5" by the first ones.
    """
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return json.dumps(value, sort_keys=True)


def earlier_similarity(hyperparameters):
    """Whether a run fine-tuned an encoder for a similarity task before such a run said which epoch it keeps.

    The checkpoint of these tasks was chosen on the RMSE of the validation set. The library that
    trains took its highest value for the best one: these runs kept the model of the epoch whose RMSE
    is the highest, often the first one, and their scores are the ones of this model. A run that
    keeps another epoch says which one, `kept_epoch`, and has another name: the one of the lowest
    RMSE, then the one of the highest EDRM.
    """
    kind = registry.kind_of(hyperparameters.get("task") or "")
    return (kind is registry.SIMILARITY and hyperparameters.get("architecture", ENCODER) == ENCODER
            and hyperparameters.get(KEPT_EPOCH) is None)


def earlier_word_by_word(hyperparameters):
    """Whether a run fine-tuned FlauBERT for a task that labels words before such a run scored one label per word.

    FlauBERT is given the words of a sentence one by one, and each sub-token of a word learns the
    label of the word. These runs scored the label of each sub-token, where the runs of the other
    models score one label per word: their scores are not the ones of the words. A run that scores
    the label of the first sub-token of each word says so, `label_of_a_word`, and has another name.

    The model is the one that the run named to choose how it gave it the words: `model`, or where
    the model was read, `model_name`, for a run of the first scripts.
    """
    kind = registry.kind_of(hyperparameters.get("task") or "")
    model = str(hyperparameters.get("model") or hyperparameters.get("model_name") or "")
    return (kind is registry.TOKEN_CLASSIFICATION and hyperparameters.get("architecture", ENCODER) == ENCODER
            and word_by_word(model) and hyperparameters.get(LABEL_OF_A_WORD) is None)


def earlier_seed(hyperparameters):
    """Whether a run trained its model before the seed of a run drew the order of its examples and what its training drops.

    The library that trains seeds again what draws random numbers when it starts, with a seed of its
    own that the scripts did not give to it. These runs drew with their seed the weights that are
    added to their model, a head or small matrices, and were all trained with the order of the
    examples and the dropout of this one seed: the standard deviation of their scores is the one of
    these weights alone. A run that draws the three with its seed says so, `seed_draws`, and has
    another name. A run that trains nothing draws nothing of them.
    """
    return hyperparameters.get("method", FULL_FINETUNING) not in WITHOUT_TRAINING and hyperparameters.get(SEED_DRAWS) is None


def configuration(data):
    """What the runs of a task have to share to be averaged: {name: value}."""
    hyperparameters = dict(data["hyperparameters"])
    # What a run did with its model: the runs that were computed before a run had a method fine-tuned all the weights of an encoder
    hyperparameters.setdefault("method", FULL_FINETUNING)
    hyperparameters.setdefault("architecture", ENCODER)

    # 12 examples per batch, or 12 accumulated batches of 1 example, update the weights with the
    # same examples. The runs older than the option did not accumulate.
    batch_size = normalise(hyperparameters.pop("batch_size", None))
    accumulation = normalise(hyperparameters.pop("gradient_accumulation_steps", None)) or 1.0
    config = {name: normalise(value) for name, value in hyperparameters.items() if name not in NOT_COMPARED}
    config[EFFECTIVE_BATCH_SIZE] = batch_size * accumulation if isinstance(batch_size, float) else batch_size

    # What the training did, whatever the hyper-parameters say. Only the recent scripts write it.
    state = data.get("trainer_state") or {}
    if state.get("global_step") and state.get("epoch"):
        config[UPDATES_PER_EPOCH] = float(round(state["global_step"] / state["epoch"]))

    # What the run was computed from, when it says it: the same arguments do not always read the same corpus, nor the same model
    sources = data.get("sources") or {}
    if (sources.get("corpus") or {}).get("fingerprint"):
        config[CORPUS_FINGERPRINT] = sources["corpus"]["fingerprint"]
    if (sources.get("model") or {}).get("revision"):
        config[MODEL_REVISION] = sources["model"]["revision"]
    return config


def differences(runs, ignored=()):
    """Hyper-parameters on which runs disagree: {name: {value: [paths of the runs]}}.

    `runs` is a list of (path, configuration).
    """
    names = set().union(*(config for _, config in runs)) - set(ignored)
    different = {}
    for name in sorted(names):
        runs_of_values = defaultdict(list)
        for path, config in runs:
            # Not said by the old runs: unknown, which is not a difference
            if name in NOT_ALWAYS_KNOWN and name not in config:
                continue
            # A hyper-parameter that a run does not have did not exist yet: it had no value
            runs_of_values[config.get(name)].append(path)
        values = list(runs_of_values)
        if name == UPDATES_PER_EPOCH:
            # The last batches of an epoch, when they are fewer than the accumulated ones, give
            # one more update or none, depending on the version of transformers
            is_different = max(values) - min(values) > 1
        else:
            is_different = len(values) > 1
        if is_different:
            different[name] = dict(runs_of_values)
    return different


def display(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return "not set" if value is None else str(value)


def report(problems):
    """Describe the runs that cannot be averaged: {(model, corpus, task, proportion of the training set): differences}."""
    lines = []
    for (model, corpus, task, train_ratio), different in problems.items():
        lines.append(f"{model} | {corpus}-{task} | {train_ratio} of the training set")
        for name, runs_of_values in different.items():
            description = f" ({DESCRIPTIONS[name]})" if name in DESCRIPTIONS else ""
            lines.append(f"    {name}{description}")
            for value, files in sorted(runs_of_values.items(), key=lambda item: -len(item[1])):
                lines.append(f"        {display(value)}: {len(files)} run(s)")
                lines.extend(f"            {os.path.relpath(path, paths.REPO_DIR)}" for path in sorted(files))
    names = sorted({name for different in problems.values() for name in different})
    lines += [
        "",
        f"{len(problems)} set(s) of runs cannot be averaged: their runs were not trained in the same way.",
        "Nothing was written. Move the runs that should not be averaged out of the `runs/` directories,",
        f"or accept these differences with: --ignore {' '.join(names)}",
    ]
    return "\n".join(lines)


def version_of_the_code(environment):
    """Commit of the repository that computed a run, as it is displayed."""
    if not environment.get("commit"):
        return UNKNOWN
    return environment["commit"][:7] + (" with changes" if environment.get("modified") else "")


def different_versions(environments):
    """The versions of the code and of the libraries that are not the same for every run, as a text.

    `environments` is what each run wrote about them: nothing for the first runs, whose versions
    are unknown. The text is empty when every run was computed with the same versions.
    """
    versions = {"code of the repository": Counter(version_of_the_code(environment) for environment in environments)}
    for name in sorted({name for environment in environments for name in environment} - {"commit", "modified"}):
        versions[name] = Counter(environment.get(name) or UNKNOWN for environment in environments)

    lines = []
    for name, counts in versions.items():
        if len(counts) > 1:
            # The versions of the most runs first
            values = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            lines.append(f"  {name}: " + ", ".join(f"{value} ({count} run{'s' if count > 1 else ''})" for value, count in values))
    if not lines:
        return ""
    return "\n".join(["The runs were not all computed with the same versions:", *lines])


def hardware_of(data):
    """What a run was trained on, as it is displayed: the device, or its GPUs, and the processes that shared the training."""
    hardware = data.get("hardware")
    if not hardware:
        return UNKNOWN
    gpus = Counter(hardware.get("gpus") or [])
    described = ", ".join(f"{count} x {name}" for name, count in gpus.items()) if gpus else str(hardware.get("device") or UNKNOWN)
    if (hardware.get("processes") or 1) > 1:
        described += f", shared between {hardware['processes']} processes ({hardware.get('strategy')})"
    return described


def different_hardware(described):
    """What the runs were trained on, when it is not the same for every run, as a text: empty when it is."""
    counts = Counter(described)
    if len(counts) < 2:
        return ""
    values = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return "The runs were not all trained on the same hardware: " + ", ".join(f"{value} ({count} run{'s' if count > 1 else ''})" for value, count in values)


def main_metrics(tasks):
    """The main score that the files give to each task of some: {task: name}, without the tasks that are given none. The tool stops on a score that a task does not have."""
    chosen = {}
    for task in tasks:
        try:
            main = main_metric_in_the_files(task)
        except NotAScore as error:
            sys.exit(str(error))
        if main is not None:
            chosen[task] = main
    return chosen


def score_to_collect(name, main):
    """The score of a task that scores which were collected before may not have, and what it is: (score, words). (None, None) for a task that has none.

    The main score that a file gives to the task, which the tool that collects reads in this file. Or
    the accuracy of questions that have one right answer: it was collected as their exact match
    ratio, with their Hamming score, before it was their score.
    """
    if main.get(name) is not None:
        return main[name], "the main score that a file gives to this task"
    if registry.one_answer(name):
        return registry.ONE_RIGHT_ANSWER.table[0], "the score of the questions that have one right answer"
    return None, None


def scores_of(file_path, task, metrics, main=None):
    """The scores of a run that are collected: the ones that are kept of its kind of task, with the main score of its task when it has another one.

    The tool stops, and names the run, when its results do not have this score: the results of the first
    scripts do not have every score that a run of today computes.
    """
    kept = registry.scores_of(task, metrics)
    if main is None:
        return kept
    try:
        return registry.scores_of(task, metrics, main)
    except KeyError:
        sys.exit(f"{os.path.relpath(file_path, paths.REPO_DIR)}: the results of this run do not have `{main}`, the main score that a file gives to {task} "
                 f"(`main_metric`, in the YAML file of the task or in {os.path.basename(paths.CONFIG_FILE)}).")


def standard_deviation(values):
    """Standard deviation of the scores of the runs of a task: the one of a sample (n - 1), None for one run."""
    return statistics.stdev(values) if len(values) > 1 else None


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--ignore", type=str, nargs='+', default=[], metavar="NAME",
        help="Hyper-parameters on which the runs of a task may differ. Besides the arguments of the "
             "training scripts: " + ", ".join(f"{name} ({description})" for name, description in DESCRIPTIONS.items()) + ".")
    return parser.parse_args()


def main():
    args = arguments()
    path = paths.RUNS_DIR

    # results: model -> corpus-task -> metric -> list
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    # runs that are averaged together: (model, corpus, task, proportion of the training set) -> [(path, configuration)]
    runs = defaultdict(list)

    file_paths = sorted(glob(os.path.join(path, '*', '*.json')))
    print("Reading run results...")
    # The main score that a file gives to a task: {task: name}, read once for each task
    main = {}
    # What is kept of each run: (path, hyper-parameters, scores, configuration)
    read = []
    # What each run says about the versions that computed it, and about what it was trained on
    environments, hardware = [], []
    # The runs that were given a number of examples: their scores are not the ones of their task
    tries = 0
    # The runs of a similarity task that kept the epoch of their highest error: see `earlier_similarity`
    earlier = 0
    # The runs of FlauBERT that scored one label per sub-token: see `earlier_word_by_word`
    per_sub_token = 0
    # The runs that were trained with the order of the examples and the dropout of one seed: see `earlier_seed`
    one_seed = 0
    for file_path in tqdm(file_paths):

        with open(file_path) as f_json:
            data = json.load(f_json)

        hyperparameters = data['hyperparameters']
        if limits_of(hyperparameters):
            tries += 1
            continue
        # What is said of the runs that are to compute again is said of the runs: an evaluation is the one of a model that a run trained
        of_a_run = hyperparameters.get(TRAINED_ON) is None
        earlier += of_a_run and earlier_similarity(hyperparameters)
        per_sub_token += of_a_run and earlier_word_by_word(hyperparameters)
        one_seed += of_a_run and earlier_seed(hyperparameters)
        task = hyperparameters['task']
        if task not in main:
            main[task] = main_metrics([task]).get(task)
        scores = scores_of(file_path, task, data["metrics"], main[task])
        read.append((file_path, hyperparameters, scores, configuration(data)))
        environments.append(data.get("environment") or {})
        hardware.append(hardware_of(data))

    if tries:
        print(f"{tries} run{'s' if tries > 1 else ''} left out: a run that was given a number of examples (--max_train_samples, --max_val_samples "
              "or --max_test_samples) is a try, and its scores are not the ones of its task.")

    if earlier:
        print(f"{earlier} run{'s' if earlier > 1 else ''} of a similarity task {'were' if earlier > 1 else 'was'} computed before such a run said which epoch it keeps: "
              "the model of the epoch whose RMSE is the highest on the validation set was kept, and the scores are the ones of this model. "
              "Their EDRM also counts a predicted score outside of 0 to 5 as an answer that is missing. "
              "The command that trains computes these runs again, under other names.")

    if per_sub_token:
        print(f"{per_sub_token} run{'s' if per_sub_token > 1 else ''} of FlauBERT on a task that labels words {'were' if per_sub_token > 1 else 'was'} computed before such a run "
              "scored one label per word: the label of each sub-token of a word was scored, and the scores are not the ones of the words. "
              "The command that trains computes these runs again, under other names.")

    if one_seed:
        print(f"{one_seed} run{'s' if one_seed > 1 else ''} {'were' if one_seed > 1 else 'was'} trained before the seed of a run drew the order of its examples and what "
              "its training drops: these runs all have the order and the dropout of one seed, and the standard deviation of their scores is the one of the "
              "weights that are added to their model alone. The command that trains computes these runs again, under other names.")

    chosen = {task: name for task, name in main.items() if name is not None}
    if chosen:
        print("Main scores that the files give: " + ", ".join(f"{name} for {task}" for task, name in sorted(chosen.items())) + ".")

    for differences_between_the_runs in (different_versions(environments), different_hardware(hardware)):
        if differences_between_the_runs:
            print(differences_between_the_runs)

    # The name of a model may be written in other runs than the one that is read
    hub_names = names_on_the_hub(hyperparameters for _, hyperparameters, _, _ in read)
    for file_path, hyperparameters, scores, config in read:
        corpus, task = hyperparameters['task'].split('-')
        model_name = name_of_the_runs(hyperparameters, name_of_model(hyperparameters, hub_names))
        train_ratio = train_ratio_of(hyperparameters)
        key = f"{corpus}|{task}|{train_ratio}"
        runs[model_name, corpus, task, train_ratio].append((file_path, config))
        for metric, score in scores.items():
            results[model_name][key][metric].append(score)

    # The scores of runs trained in different ways must not be averaged
    problems = {}
    for group in sorted(runs, key=str):
        different = differences(runs[group], args.ignore)
        if different:
            problems[group] = different
    if problems:
        sys.exit(report(problems))

    print('Dumping to reports/results.json')
    with open(os.path.join(paths.REPORTS_DIR, "results.json"), 'w') as f:
        json.dump(results, f, indent=4)

    print("Averaging runs...")
    # avg_results = {}
    avg_results = defaultdict(lambda: defaultdict(dict))
    std_results = defaultdict(lambda: defaultdict(dict))
    for model in results:
        for task in results[model]:
            if not task.endswith("|1.0"):
                continue

            for metric, values in results[model][task].items():
                avg = sum(values) / len(values)
                avg_results[model][task][metric] = avg
                std_results[model][task][metric] = standard_deviation(values)

    print('Dumping to reports/overall_averaged_metrics.json')
    with open(os.path.join(paths.REPORTS_DIR, "overall_averaged_metrics.json"), 'w') as f:
        json.dump(avg_results, f, indent=4)

    print('Dumping to reports/overall_std_metrics.json')
    with open(os.path.join(paths.REPORTS_DIR, "overall_std_metrics.json"), 'w') as f:
        json.dump(std_results, f, indent=4)


if __name__ == '__main__':
    main()
