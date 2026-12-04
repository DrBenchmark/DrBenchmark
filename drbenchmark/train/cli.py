"""Train and evaluate models on tasks: the ones of the benchmark, and the ones of the corpora of other languages.

    python -m drbenchmark.train.cli --tasks cas-pos --models DrBERT-FS
    python -m drbenchmark.train.cli --tasks all --nb-run 4
    python -m drbenchmark.train.cli --tasks all --nb-run 4 --devices 4
    python -m drbenchmark.train.cli --tasks all --nb-run 4 --devices 2 --strategy ddp
    python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm jean-zay --submit

A run is a task, a model and a seed. The script of the task is started for each run, with
the Python that runs this command: `recipes/<language>/<recipe>/scripts/<script>`, in `recipes/fr/`
for a task of the benchmark. A run whose results exist is not computed again.

`--test` names tasks whose test set the model of each run is also evaluated on, once it is
trained: the ones of the kind of the task of the run, whose corpus is another one.

    python -m drbenchmark.train.cli --tasks quaero-ner_emea --models DrBERT-FS --test quaero-ner_medline

What the runs are computed on:
- by default, one GPU: the first one that is visible, even when the machine has several, or
  the CPU when it has none. The runs are done one after the other;
- `--devices cpu`: the CPU, whatever the machine has;
- `--devices N`: N runs at the same time, each of them on one of N GPUs. What each run prints
  is then written in a file of `logs/`;
- `--devices N --strategy ddp`: one run after the other, each of them trained on N GPUs that
  share each batch (DistributedDataParallel);
- `--slurm <profile>`: nothing is computed here. A job array for SLURM is written, with one
  job for each run that is not computed yet: it is printed, or given to `sbatch` with
  `--submit`. A profile is a file of `slurm/`, named after its cluster.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import queue
import re
import subprocess
import sys
import tempfile

from . import arguments as recipe_arguments, display, slurm
from .. import dependencies, paths
from ..metrics import registry as scores_registry
from ..model import methods
from ..model.decoders import prompts
from ..model.store import DECODER, ModelsFileError, in_repository, model_of_short_name, models_to_evaluate
from ..task.registry import TASKS, command, config_of, in_other_languages, is_task, its_tasks, of_other_corpora
from .run import ALREADY_COMPUTED, STATUS_FILE, get_run_path
from .runs import shown_scores

# Options of the recipes that are not options of the command: it sets the first four itself for each run, the
# directories of the runs are the ones of the repository, and it decides what each run is computed on
NOT_OPTIONS_OF_THE_COMMAND = ('config', 'model_name', 'subset', 'seed', 'output_dir', 'run_dir', 'data_dir', 'devices', 'strategy')


def arguments():
    """The options of the command, and the names of the ones that are given to the recipes."""
    parser = argparse.ArgumentParser(
        description='Run selected DrBenchmark\'s task on selected models.')
    parser.add_argument("--tasks", type=str, nargs='+', required=True, metavar="TASK",
                        help="Tasks to evaluate, or 'all' for the ones of the benchmark, which is in French. Choose from %(choices)s: the tasks of "
                             "the benchmark, then the ones of the corpora of the other languages, as pharmaconer-ner, which `all` does not start. A task of "
                             "a corpus that has other languages is also a task in each of them, e3c-ner_clinical@en.",
                        choices=list(TASKS.keys()) + of_other_corpora() + in_other_languages() + ['all'])
    parser.add_argument("--models", type=str, nargs='+', required=False,
                        help="Models to evaluate: their short names of models.yaml, their names on the HuggingFace Hub or the paths "
                             "of their directories (default: the models of models.yaml)", default=None)
    parser.add_argument("--nb-run", type=int, required=False,
                        help="Number of runs of each task for each model (default: 1). A run which was already "
                             "computed with its seed is not computed again.", default=1)
    parser.add_argument("--seed", type=int, required=False,
                        help="Seed of the first run of each task for each model: the next runs have the next "
                             "seeds (default: 0)", default=0)
    parser.add_argument("--devices", type=recipe_arguments.devices, required=False, metavar="{cpu,N}", default=1,
                        help="What the runs are computed on: cpu, or a number of GPUs (default: 1, the first GPU that is visible). "
                             "With several GPUs, as many runs are done at the same time, each on its GPU: their output is written in logs/.")
    parser.add_argument("--strategy", type=str, required=False, choices=["ddp"], default=None,
                        help="With --devices N, give the N GPUs to each run instead of one GPU to each of N runs: its training is "
                             "shared between them (ddp: DistributedDataParallel), and the runs are done one after the other.")
    parser.add_argument("--slurm", type=str, required=False, metavar="PROFILE", default=None,
                        help="Instead of doing the runs, write a job array for SLURM with one job for each run that is not computed "
                             f"yet, with the profile of a cluster: one of the files of slurm/ ({', '.join(slurm.profiles()) or 'none'}). "
                             "The job array is printed, or submitted with --submit.")
    parser.add_argument("--submit", action="store_true",
                        help="With --slurm: give the job array to sbatch instead of printing it.")
    parser.add_argument("--job", type=int, required=False,
                        help="Only do the run that has this number, from 0, among the runs that are asked for: they "
                             "are numbered task by task, then model by model. For a job array of your own, whose jobs "
                             "give their number: --job $SLURM_ARRAY_TASK_ID.", default=None)
    parser.add_argument("--log-level", type=str, required=False,
                        help="Level of logging (default: INFO)", default='INFO')
    recipes = parser.add_argument_group(
        'options of the recipes',
        'They are given to every run, where they take the place of the values of the YAML file of its task '
        'and of config.yaml.')
    given_to_the_recipes = recipe_arguments.add_arguments(recipes, but=NOT_OPTIONS_OF_THE_COMMAND)
    args = parser.parse_args()
    # An option of the recipes that is typed under its earlier name is given to the runs under its name of today:
    # it is said here, once, and not by each run
    try:
        args = argparse.Namespace(**recipe_arguments.renamed(vars(args)))
    except recipe_arguments.Refused as error:
        parser.error(str(error))

    # The seeds of the runs: `transformers.set_seed` accepts the ones below 2**32
    if args.seed < 0 or args.seed + args.nb_run > 2**32:
        parser.error(f'the seeds of the runs have to be between 0 and 2**32-1: --seed {args.seed} --nb-run {args.nb_run}')
    if args.job is not None and args.job < 0:
        parser.error(f'the runs are numbered from 0: --job {args.job}')
    if args.strategy is not None and args.devices in ('cpu', 1):
        parser.error(f'--strategy {args.strategy} shares each run between several GPUs: give their number, --devices 2 for instance')
    if args.submit and args.slurm is None:
        parser.error('--submit gives a job array to sbatch: it goes with --slurm')
    if args.slurm is not None and args.job is not None:
        parser.error('--slurm writes one job for each run: --job is for a job array of your own')
    if args.slurm is not None and args.devices not in ('cpu', 1) and args.strategy is None:
        parser.error(f'--slurm writes one job for each run: with --devices {args.devices}, give --strategy ddp for a job to use its GPUs')

    return args, given_to_the_recipes


def devices_of_the_runs(args):
    """The options that say to each run what it is computed on: nothing for one GPU, which a run takes by itself."""
    if args.devices == 'cpu':
        return ['--devices', 'cpu']
    if args.strategy is not None:
        return ['--devices', str(args.devices), '--strategy', args.strategy]
    return []


def visible_gpus(number):
    """The GPUs that are given to the runs that are done at the same time: one for each of them."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        gpus = [gpu.strip() for gpu in visible.split(',') if gpu.strip()]
    else:
        # The library is only loaded to count them: the command starts faster without it
        import torch

        gpus = [str(index) for index in range(torch.cuda.device_count())]
    if len(gpus) < number:
        sys.exit(f'--devices {number}: {len(gpus)} GPU(s) are visible on this machine' + (f' (CUDA_VISIBLE_DEVICES={visible})' if visible is not None else ''))
    return gpus[:number]


def tested_by(tasks, names):
    """The tasks whose test set the models of each task are also evaluated on, among the ones that `--test` names: {task: names}.

    A model is evaluated on the test set of the tasks of the kind of its own, whose corpus is
    another one: each run is given the ones of its task. A name that is the one of no task, or
    that no task of the command has a model for, stops the command.
    """
    names = list(dict.fromkeys(names or ()))
    unknown = [name for name in names if not is_task(name)]
    if unknown:
        sys.exit(f"--test: {', '.join(unknown)}: not a task of the benchmark. {its_tasks(unknown)}")
    of_each = {task: [name for name in names if name != task and scores_registry.kind_for(name) is scores_registry.kind_for(task)] for task in tasks}
    left = [name for name in names if not any(name in tested for tested in of_each.values())]
    if left:
        sys.exit(f"--test: no task of --tasks has a model to evaluate on {', '.join(left)}. A model is evaluated on the test set of another task "
                 "than its own, of the same kind.")
    return of_each


def to_test(run):
    """The tasks that the model of a computed run is still to evaluate on, among the ones that the run is asked to test it on.

    The ones that it surely cannot be evaluated on are said, and are not to compute: the run kept
    no model, or its model has no class of their corpus. See `evaluation.never_tested`.
    """
    if not run.get('test'):
        return []
    from ..predict import evaluation

    path, names = get_run_path(run), []
    for name in evaluation.missing(path, run['test']):
        why = evaluation.never_tested(path, name, run['data_dir'])
        if why is None:
            names.append(name)
        else:
            logging.warning(f"{run['task']}, seed {run['seed']}: the model of this run, which is computed, is not evaluated on {name}: {why}")
    return names


def log_of(task, model, seed):
    """The file where the output of a run is written, when several runs are done at the same time."""
    return os.path.join(paths.LOGS_DIR, f"{task}_{re.sub(r'[^A-Za-z0-9.-]+', '_', model).strip('_')}_seed{seed}.log")


def do_run(task, model, seed, options, gpu=None, log=None):
    """Start the script of a run and wait for it: its exit code, whether its results existed already, and the file of its results when it says it.

    The script is started in the current directory: a model that is given by a relative path is looked for there.
    `gpu` is the GPU that the run is given, and `log` the file that gets what it prints. `options` are
    the ones that the run is given, as its script reads them.
    """
    with tempfile.TemporaryDirectory(prefix='drbenchmark_') as directory:
        # Where the run writes what it did: see `report_status` in drbenchmark/train/run.py
        status_file = os.path.join(directory, 'status.json')
        environ = dict(os.environ, **{STATUS_FILE: status_file})
        if gpu is not None:
            environ['CUDA_VISIBLE_DEVICES'] = gpu
        run = command(task, model, ['--seed', str(seed), *options])
        if log is None:
            returncode = subprocess.call(run, env=environ)
        else:
            with open(log, 'w', encoding='utf-8') as output:
                returncode = subprocess.call(run, env=environ, stdout=output, stderr=subprocess.STDOUT)
        already_computed, results = False, None
        if returncode == 0 and os.path.exists(status_file):
            with open(status_file, encoding='utf-8') as f:
                status = json.load(f)
            already_computed, results = status['status'] == ALREADY_COMPUTED, status.get('results')
    return returncode, already_computed, results


def shown_model(model):
    """A model as the messages of the command name it: the one of `models.yaml` for a short name, and what is typed otherwise."""
    try:
        return model_of_short_name(model)
    except ModelsFileError:
        # A file that cannot be read is said by what needs it
        return model


def without_a_prompt(tasks, models, args):
    """The pairs of a task and a model that are not runs: the ones of a decoder and of a task that has no prompt for it.

    A decoder is asked something for each example: a task without a file of prompts has nothing to ask.
    The models of `models.yaml` are then evaluated on the tasks of their architecture, and not on every task.
    """
    if args.prompt is not None and os.path.isfile(args.prompt):
        # A file of prompts that is given for every run
        return []
    return [(task, model) for task in tasks if not os.path.isfile(prompts.file_of(config_of(task))) for model in decoders_among(models, args)]


def decoders_among(models, args):
    """The models of the command that are decoders: the ones of the part `decoders:` of `models.yaml`, or every model that is not in the file when `--architecture` says so."""
    decoders = []
    for model in models:
        try:
            if methods.architecture_for(shown_model(model), args.architecture) == DECODER:
                decoders.append(model)
        except (methods.NoMethod, ModelsFileError):
            # What the run of this model says, and stops on
            pass
    return decoders


def only_asks(task, model, args, options):
    """Whether the run of a task for a model only asks a decoder, `zero_shot`: it shows no example and trains nothing, and has nothing of its own to test on another task.

    From the arguments of the run as its script reads them, with what the files give to it. A run
    whose arguments cannot be read says so itself, and stops: the command line alone names its method here.
    """
    try:
        run = recipe_arguments.read_arguments(command(task, model, ['--seed', str(args.seed), *options])[2:])
        return run['architecture'] == DECODER and run['method'] == methods.ZERO_SHOT
    except (ValueError, OSError):
        try:
            method = methods.of_shots(args.shots) if args.method is None and args.shots is not None else args.method
            return methods.method_of(shown_model(model), method, args.architecture) == methods.ZERO_SHOT
        except (methods.NoMethod, ModelsFileError):
            return False


def named(runs, args):
    """What names each run in the messages: its rank among the runs that are asked for, its task, its model and its seed."""
    # The file of the models is read once for each model, and not for each run
    shown = {model: shown_model(model) for model in dict.fromkeys(model for _, model, _ in runs)}
    return [
        f'Run {rank} of {len(runs)}: {task}, {shown[model]}, seed {args.seed + iteration}'
        for rank, (task, model, iteration) in enumerate(runs, start=1)
    ]


def one_after_the_other(runs, names, args, options):
    """Do the runs in turn: [(exit code, already computed, results)]. `names` has what names each run in the messages, and `options` gives the options of the runs of a task for a model."""
    done = []
    for (task, model, iteration), name in zip(runs, names):
        # Each run has its own seed, always the same: the recipe names its results after its
        # arguments, and does not compute again a run whose results exist
        seed = args.seed + iteration
        logging.info(name)
        try:
            done.append(do_run(task, model, seed, options(task, model)))
        except KeyboardInterrupt:
            logging.info('KeyboardInterrupt Exiting...')
            sys.exit(130)
        if done[-1][0] != 0:
            logging.error(f'Evaluation of {model} on {task} (run {iteration}) failed with exit code {done[-1][0]}')
    return done


def at_the_same_time(runs, names, args, options):
    """Do the runs on the GPUs, one run on each GPU at a time: [(exit code, already computed, results)], in the order of the runs."""
    free = queue.Queue()
    for gpu in visible_gpus(args.devices):
        free.put(gpu)
    os.makedirs(paths.LOGS_DIR, exist_ok=True)

    def on_a_gpu(named_run):
        (task, model, iteration), name = named_run
        seed = args.seed + iteration
        gpu = free.get()
        try:
            log = log_of(task, model, seed)
            logging.info(f'{name}, on the GPU {gpu}: {log}')
            returncode, already_computed, results = do_run(task, model, seed, options(task, model), gpu, log)
            if returncode != 0:
                logging.error(f'Evaluation of {model} on {task} (run {iteration}) failed with exit code {returncode}: see {log}')
            else:
                logging.info(f'{name}: {"already computed" if already_computed else "computed"}')
            return returncode, already_computed, results
        finally:
            free.put(gpu)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.devices) as workers:
        try:
            return list(workers.map(on_a_gpu, zip(runs, names)))
        except KeyboardInterrupt:
            logging.info('KeyboardInterrupt Exiting...')
            workers.shutdown(wait=False, cancel_futures=True)
            sys.exit(130)


def scores_of(task, results, main=None):
    """What a run got on its test set, from the file of its results, as the cell of a table: `-` when the file is not known, or cannot be read.

    `main` is the main score of the task, which comes first when it has one.
    """
    try:
        with open(results, encoding='utf-8') as f:
            scores = shown_scores(task, json.load(f)['metrics'], main)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return '-'
    return ', '.join(f'{display.title(name)} {display.number(score)}' for name, score in scores.items()) or '-'


def recap(runs, done, args):
    """The lines of a table of the runs that the command did: what each of them did, and what it got on its test set.

    `done` has, for each run, its exit code, whether it was already computed, and the file of its results.
    """
    shown = {model: shown_model(model) for model in dict.fromkeys(model for _, model, _ in runs)}
    # The main score of each task, when a file or the command gives one: a run shows it first
    main = {task: recipe_arguments.main_metric_shown(task, getattr(args, 'main_metric', None)) for task in dict.fromkeys(task for task, _, _ in runs)}
    rows = [['task', 'model', 'seed', 'run', 'test set']]
    for (task, model, iteration), (returncode, already_computed, results) in zip(runs, done):
        did = f'failed (exit code {returncode})' if returncode != 0 else 'already computed' if already_computed else 'computed'
        rows.append([task, shown[model], str(args.seed + iteration), did, scores_of(task, results, main[task]) if returncode == 0 else '-'])
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return ['  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]


def write_job_array(runs, args, options):
    """Write the job array of the runs that are not computed yet, and submit it when it is asked."""
    jobs = []
    for task, model, iteration in runs:
        seed = args.seed + iteration
        # The arguments of the run, as its script reads them: its results are looked for where it writes them
        try:
            run = recipe_arguments.read_arguments(command(task, model, ['--seed', str(seed), *options(task, model)])[2:])
        except ValueError as error:
            sys.exit(f'{task}, {model}: {error}')
        # A run that is computed has a job when its model is still to evaluate on the test set of another task
        if os.path.exists(get_run_path(run)) and not to_test(run):
            continue
        # A job goes to the repository first: a model that is given from the current directory is given whole
        model = os.path.abspath(model) if os.path.exists(model) else model
        level = [] if args.log_level == 'INFO' else ['--log-level', args.log_level]
        jobs.append(['python', '-m', 'drbenchmark.train.cli', '--tasks', task, '--models', model, '--nb-run', '1', '--seed', str(seed), *options(task, model), *level])

    logging.info(f'{len(runs)} run(s): {len(jobs)} to compute, {len(runs) - len(jobs)} already computed')
    try:
        script = slurm.job_array(args.slurm, jobs)
        if args.submit:
            print(slurm.submit(script))
        else:
            print(script, end='')
    except slurm.SlurmError as error:
        sys.exit(str(error))


@dependencies.said
def main():
    args, given_to_the_recipes = arguments()
    if args.prompt is not None and os.path.isfile(args.prompt):
        # A file of prompts is given whole: the job of a job array goes to the repository first
        args.prompt = os.path.abspath(args.prompt)
    # The options that were typed, as the recipes read them: `--epochs 2`
    recipe_options = [
        argument
        for name in given_to_the_recipes if getattr(args, name) is not None and name != 'test'
        for argument in (f'--{name}', str(getattr(args, name)))
    ]
    recipe_options += devices_of_the_runs(args)

    # Before the first message: a message sets the default format and level up otherwise, and hides the next ones
    logging.basicConfig(
        format='%(asctime)s %(levelname)s::%(message)s',
        level=logging.getLevelName(args.log_level),
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    if args.models is None:
        try:
            args.models = models_to_evaluate()
        except FileNotFoundError:
            logging.warning('`models.yaml` not found. Please provide models in --models')
            args.models = []
        except ModelsFileError as error:
            sys.exit(str(error))

    # `all` is the tasks of the benchmark, in the order of their names: the other names that are given with it follow them
    if 'all' in args.tasks:
        args.tasks = list(dict.fromkeys(sorted(TASKS) + [task for task in args.tasks if task != 'all']))

    # The tasks that the models of each task are also tested on: a run is given the ones of the kind of its task. The model of
    # a decoder is what its run asks with, the examples that it shows or what it trained: a run that only asks it has nothing
    # of its own to test, is not given these tasks, and it is said once. The arguments of each run say whether it is one: a
    # file may make a decoder of a model that the command line does not say to be one
    tested = tested_by(args.tasks, args.test)
    not_tested = {(task, model) for model in (args.models if args.test else []) for task in args.tasks
                  if tested[task] and only_asks(task, model, args, recipe_options)}
    if not_tested:
        models = list(dict.fromkeys(model for model in args.models if any((task, model) in not_tested for task in args.tasks)))
        logging.warning(
            f'--test: the runs of {", ".join(shown_model(model) for model in models)} that only ask their model (`{methods.ZERO_SHOT}`) are not tested on '
            f'{", ".join(dict.fromkeys(args.test))}. Such a run shows no example and trains nothing: it has nothing of its own to test on another task. '
            'A decoder is tested after the examples that its run shows (`--shots`), or once it is trained (`--method`).')

    def options(task, model):
        return recipe_options + (['--test', *tested[task]] if tested[task] and (task, model) not in not_tested else [])

    # A decoder is only evaluated on the tasks that have a prompt for it
    not_runs = without_a_prompt(args.tasks, args.models, args)
    if not_runs:
        tasks, models = (list(dict.fromkeys(names)) for names in zip(*not_runs))
        # The files that are looked for: a recipe of one's own may still be where the recipes were
        files = list(dict.fromkeys(in_repository(prompts.file_of(config_of(task))) for task in tasks))
        logging.warning(
            f'{len(not_runs)} pair(s) of a task and a model are not runs: a decoder has no prompt for {", ".join(tasks)} '
            f'({", ".join(shown_model(model) for model in models)}). The prompts of a task are in a file of its recipe that has the name of its YAML file: '
            f'{", ".join(files)}.')

    # The runs that are asked for, in the order they are done: (task, model, number of the run)
    runs = [(task, model, iteration) for task in args.tasks for model in args.models if (task, model) not in not_runs for iteration in range(args.nb_run)]
    names = named(runs, args)
    if args.slurm is not None:
        write_job_array(runs, args, options)
        return
    if args.job is not None:
        # The last job of the job array of SLURM, when the command is run by one
        last_job = os.environ.get('SLURM_ARRAY_TASK_MAX', '')
        if last_job.isdigit() and int(last_job) < len(runs) - 1:
            logging.warning(
                f'The job array stops at the job {last_job}: the runs {int(last_job) + 1} to {len(runs) - 1} have no job. '
                f'There is one job per run with --array=0-{len(runs) - 1}')
        if args.job >= len(runs):
            logging.warning(f'There is no run {args.job}: {len(runs)} runs are asked for, numbered from 0')
        # The run of a job keeps its rank among the runs that are asked for
        runs, names = runs[args.job:args.job + 1], names[args.job:args.job + 1]

    # Without the libraries that train, each of the runs would fail in the same way: it is said once, before the first one
    dependencies.require(*dependencies.OF_A_RUN)

    several_at_once = args.devices not in ('cpu', 1) and args.strategy is None
    done = at_the_same_time(runs, names, args, options) if several_at_once else one_after_the_other(runs, names, args, options)

    # Runs that did not end properly: (task, model, iteration, exit code)
    failures = [(task, model, iteration, returncode) for (task, model, iteration), (returncode, *_) in zip(runs, done) if returncode != 0]
    # Runs whose results existed: the recipe did not compute them again
    already_computed = sum(already for _, already, _ in done)
    computed = len(runs) - already_computed - len(failures)
    if len(runs) > 1:
        # What each run got, in one table: with several runs, the scores of the first ones are far above
        display.write('')
        for line in recap(runs, done, args):
            display.write(line)
    logging.info(f'{len(runs)} run(s): {computed} computed, {already_computed} already computed, {len(failures)} failed')

    # A failed run does not stop the other ones, but it must not go unnoticed
    if failures:
        logging.error(f'{len(failures)} run(s) failed:')
        for task, model, iteration, returncode in failures:
            logging.error(f'  {task} | {model} | run {iteration} | exit code {returncode}')
        sys.exit(1)


if __name__ == '__main__':
    main()
