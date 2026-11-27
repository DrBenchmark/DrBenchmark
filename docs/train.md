# Training

```bash
python -m drbenchmark.train.cli --tasks cas-pos --models DrBERT-FS
python -m drbenchmark.train.cli --tasks all --nb-run 4
python -m drbenchmark.train.cli --tasks cas-pos quaero-ner_medline --models DrBERT-FS CamemBERT --nb-run 4 --epochs 5
```

The command trains and evaluates models on tasks. [tutorial.md](./tutorial.md) goes through it with one task, and shows what it prints.

## Runs

A run is a task, a model and a seed. For each run the command starts the script of the task, `recipes/<recipe>/scripts/<task>.py`, with the Python that runs it.

- `--tasks`: names of tasks, or `all`. `--help` lists them, and [recipes/README.md](../recipes/README.md) describes them.
- `--models`: short names of `models.yaml`, names of the HuggingFace Hub, or paths of directories. Without it, the models of `models.yaml`: see [model.md](./model.md).
- `--nb-run`: the number of runs of each task for each model. The first one has the seed 0, the second one the seed 1, and so on: `--seed` gives another seed to the first one.
- **The options of the recipes** are given to every run, where they take the place of the values of the YAML file of its task and of `config.yaml`: `--epochs`, `--batch_size`, `--gradient_accumulation_steps`, `--learning_rate`, `--weight_decay`, `--half_precision`, `--max_position_embeddings`, `--train_ratio`, `--architecture`, `--method`, `--shots`, `--shot_selection`, `--shot_encoder`, `--lora_r`, `--lora_alpha`, `--lora_dropout`, `--prompt`, `--max_train_samples`, `--max_val_samples`, `--max_test_samples`, `--offline`, `--keep_model`. In a YAML file, a number is written as YAML reads numbers: `1.0e-5`, neither `1e-5` nor `"2"`, which it reads as texts, and a seed, a batch size, a number of batches or a maximum length without a dot, `16` and not `16.0`. What is not written so is refused when the arguments are read: the script of the run stops with what is wrong, before it loads anything. `trust_remote_code`, in `config.yaml`, is not a value of a run: it names the models whose own code may be executed, see [model.md](./model.md).
- **The method of a run** is what it does with its model, `--method`: one of the methods of the architecture of the model, which is the one of its part of `models.yaml`. An encoder has one, `full_finetuning`, which adds a head to the model for the task and fine-tunes all its weights. A decoder is not trained: it is asked the prompt of the run (`--prompt`) for each example of the test set, and its answer is read as a prediction. `zero_shot` gives it nothing else, and `one_shot` and `few_shot` first show it examples of the training set with their answers (`--shots`), which `--shot_selection` chooses: with the seed of the run, so that they balance the classes, or the closest ones to each example for an encoder. `full_finetuning`, `lora`, `qlora` and `dora` first train it to write the answers of the training set: all its weights, or small matrices that are added to its layers. `full_finetuning`, for an encoder, and `zero_shot`, for a decoder, are the methods of a run that names none. A method that is not one of the model is refused before anything is loaded. [drbenchmark/model/methods.py](../drbenchmark/model/methods.py) is the one entry of the runs: it gives the run to what does its method, [drbenchmark/model/encoders/](../drbenchmark/model/encoders/) for an encoder and [drbenchmark/model/decoders/](../drbenchmark/model/decoders/) for a decoder. [decoders.md](./decoders.md) has the runs of a decoder: its prompts, how its answers are read, and its results.
- **A part of the corpus**: `--train_ratio` is the proportion of the training set that a run uses, above 0 and at most 1: `--train_ratio 0.25` keeps the first quarter of the training set, which is shuffled in the same way for every run. `--max_train_samples`, `--max_val_samples` and `--max_test_samples` give a maximum number of examples of a split, at least 1, to try a command quickly: a split that has fewer examples is used whole, and the run says so, so that one value suits every task. Such a run is a try: the command that predicts does not take its model, and the tools leave its scores out. A value that no corpus makes right is refused before anything is trained.

**A run whose results exist is not computed again.** The same command resumes a benchmark that was interrupted, and `--nb-run 4` after `--nb-run 2` only computes the two runs that are missing. Such a run is skipped at once, before the libraries that train are loaded: it writes the scores that it got on its test set, and where its results are. With several runs, the command ends with a table that has one line for each of them: what it did, and its scores on the test set. The last message of the command says how many runs were computed, were already computed, and failed: a run that fails does not stop the other ones, and the command then ends with an error.

## The name of a run, and its files

| What                         | Where                                                         |
|:-----------------------------|:--------------------------------------------------------------|
| The results of a run         | `runs/<task>/DrBenchmark-<task>-<hash>.json`                  |
| The model that it kept       | `models/fine_tuned/<task>/DrBenchmark-<task>-<hash>/`         |
| The corpus that it read      | `corpora/<corpus>/<subset>/`                                  |

The hash is the one of **what the run computes**: its task and its dataset, its model, its seed and its hyper-parameters. What is not part of it: where the files are (`--run_dir`, `--output_dir`, `--data_dir`, the YAML file), whether the network is used (`--offline`), what is kept (`--keep_model`), and what the run is computed on (`--devices`, `--strategy`). A run has the same name on every machine, with or without the network. A run that trains its model is also named with what its seed draws, `seed_draws`, and one that fine-tunes an encoder for a similarity, for a classification or for questions that have several right answers with the epoch that it keeps, `kept_epoch`: see below.

The results of a run have:

| Key                | What it has                                                                                                            |
|:-------------------|:-----------------------------------------------------------------------------------------------------------------------|
| `metrics`          | Its scores on the test set                                                                                             |
| `predictions`      | The identifiers of the test examples, what was expected and what the model predicts                                    |
| `hyperparameters`  | The arguments of the run. `model` names the model; the paths are written from the root of the repository               |
| `validation`       | The score of the validation set that chose the checkpoint which is kept, and its name: `null` for a corpus without a validation set |
| `model_name`       | The directory of the kept model, from the directory of the results: they can be moved together. `null` when it was not kept |
| `environment`      | The versions of Python and of the libraries, the commit of the repository, and whether its files were changed since    |
| `hardware`         | What the run was trained on: the device, its GPUs, the number of processes and how they shared the training            |
| `sources`          | The model and its revision; the corpus, its source, its revision and the fingerprint of its examples                   |
| `trainer_state`    | The state of the trainer: the loss of the training and the scores of the validation set, at each epoch                 |

A run first says where its values come from: `Configuration: recipes/cas/yaml/pos.yaml, then config.yaml, then the command line (--model_name Dr-BERT/DrBERT-7GB --seed 0)`. The YAML file of its task, then `config.yaml`, then the options of its command line: each one takes the place of the values before it. The paths are written from the current directory, and whole when the files are not in it.

A run that starts then shows every argument that it has: its value, and where it comes from. The file or the option that gives it, or `implicit` with the reason, for a value that nothing gave to the run: its method, the device that it is computed on, what it keeps, the directories of the repository, or the hyper-parameters that a decoder has from its method. The arguments that have no value are named on the last line. A run whose results exist shows its scores instead, and the processes of a shared training show nothing.

```plain
Parameters: every argument of the run, and where its value comes from
    task                         cas-pos                               recipes/cas/yaml/pos.yaml
    model                        Dr-BERT/DrBERT-7GB                    command line
    model_name                   models/pretrained/Dr-BERT/DrBERT-7GB  implicit: where the model is read
    architecture                 encoder                               models.yaml
    method                       full_finetuning                       implicit: the first method of an encoder
    seed                         0                                     command line
    epochs                       10                                    recipes/cas/yaml/pos.yaml
    gradient_accumulation_steps  1                                     implicit: the weights are updated after each batch
    max_position_embeddings      512                                   config.yaml
    seed_draws                   order and dropout                     implicit: what the seed of the run draws while the run trains
    keep_model                   true                                  implicit: a run keeps its best model
    devices                      1                                     implicit: one GPU, the first one that is visible, or the CPU
    ...
    without a value: shots, shot_selection, shot_encoder, prompt, prompt_file, prompt_digest, half_precision, lora_r, lora_alpha, lora_dropout, max_train_samples, max_val_samples, max_test_samples, strategy
```

While it trains, a run writes one line for each epoch: the loss of the training, then the loss and the scores of the validation set, under a title that names this set with its number of examples. A star marks an epoch whose model takes the place of the one that is kept: the model of a run is the one of the epoch whose score on the validation set is the best, the highest F1, weighted F1, accuracy, Hamming score or EDRM ([metrics.md](./metrics.md) has the score of each kind of task). The scores of the test set come last, with the file of the results, after the table of the scores of each class, or of each type of entity, for the tasks that have some: [tutorial.md](./tutorial.md#1-train-a-model-on-a-task) shows these lines for one run. The progress bars are only drawn on a terminal: in a file, as the log of a job, a run writes its step every 500 steps instead, between the lines of two epochs.

**A corpus that has no validation set.** A corpus may have a training set and a test set alone ([corpus.md](./corpus.md)). Nothing then chooses a model among the epochs of a run: it evaluates nothing while it trains, writes no checkpoint, and keeps the model that it has at the end of its last epoch, whatever its kind of task and for a decoder that is trained too. Each epoch is a line with the loss of its training alone, the run says that it keeps the model of the last epoch, and its results have no `validation`. The `kept_epoch` that the runs of some kinds of tasks are named with (below) still names the score that a validation set would choose on: the name of a run does not depend on the corpus that is read. `--max_val_samples` has nothing to cut. The command that predicts takes such a model by its directory, or after the models of the runs that have a score on a validation set.

**What the seed of a run draws.** The runs of a task for a model only differ by their seed, and the score of the model is their average. The seed of a run that trains its model draws three things: the weights that are added to the model, a head for an encoder or the small matrices of `lora`; the order of the examples of each epoch; and what the training drops (dropout). The run says so in its results, `seed_draws: order and dropout`. Since the first version of the benchmark, a run only drew the first of the three with its seed: the library that trains seeds everything again when its training starts, with a seed of its own, 42, which the scripts did not give to it. Every run of a task read its examples in the same order and dropped the same numbers, whatever its seed. The standard deviations of such runs, the ones of the paper, are the ones of the added weights alone: the order of the examples weighs as much as these weights in the scores of a fine-tuning (Dodge et al., 2020, *Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping*), and so these deviations, and the intervals that are drawn from such runs, are too small. The order is drawn with a digest of the seed, and not with the seed itself: the library draws the order of an epoch with a seed plus the number of the epoch, and the seeds of the runs of a task follow each other, so the second epoch of the run of seed 0 would have the order of the first epoch of the run of seed 1. The order is the one of this digest with every version of the libraries, also the ones that do not read the seed of the order that they are given. A run of today is another run than the ones of before, with another name: the command that trains computes every run that trains its model again, and leaves the results of before where they are. `collect-and-average-scores` does not average the ones with the others, and says how many runs of before it reads: see [tools.md](./tools.md). A run that trains nothing, the one of a decoder that is only asked, keeps its name: the examples that it shows are chosen by a digest of its seed, and nothing else is drawn ([decoders.md](./decoders.md)).

**The epoch that a similarity run keeps.** The checkpoint of the two similarity tasks, `clister-regr` and `deft2020-regr`, is chosen on the EDRM of the validation set, the score of these tasks: a run keeps the model of the epoch whose EDRM is the highest, and says so in its results, `kept_epoch: highest edrm`. Each epoch also shows the RMSE of the validation set, which chose the checkpoint before, and is an error: its lowest value is the best one. The library that trains takes the highest value of a score for the best one, unless the score is a loss, and the scripts did not tell it otherwise: since the first version of the benchmark, a run of these tasks kept the model of the epoch whose RMSE was the highest, which is often the first epoch. The numbers of the paper for these two tasks are the ones of such models. A run then kept the epoch of the lowest RMSE, `kept_epoch: lowest rmse`, before the EDRM chose it. The EDRM of a run of today also brings back between 0 and 5 the scores that its model predicts outside of them, which were counted as answers that are missing: see [metrics.md](./metrics.md). It is another run than the ones of before, with another name: the command that trains computes it, and leaves the results of before where they are. `collect-and-average-scores` does not average the runs that did not keep the same epoch, and says how many runs of the first version it reads: see [tools.md](./tools.md). The other tasks, and the trainings of the decoders, kept the epoch of their best score, and their runs keep their names.

**The epoch that a classification run keeps.** The checkpoint of the tasks that give one class to an example (`cas-cls`, `essai-cls`, `diamed-cls`, `frenchmedmcqa-cls`, `deft2020-cls`, `pxcorpus-cls`, `parhaf-cls`) is chosen on the weighted F1 of the validation set, the score of these tasks in the table of the benchmark: a run keeps the model of the epoch whose weighted F1 is the highest, and says so in its results, `kept_epoch: highest weighted_f1`. Each epoch also shows the accuracy of the validation set, which chose the checkpoint before: the numbers of the paper for these tasks are the ones of models that it chose. A run of today is another run than the ones of before, with another name: the command that trains computes it, leaves the results of before where they are, and `collect-and-average-scores` does not average the ones with the others. The two tasks that give several labels to an example, `morfitt-cls` and `deft2021-cls`, always kept the epoch of the highest weighted F1 of their labels: their runs keep their names.

**The epoch that a run of questions keeps.** The checkpoint of the questions whose answers are chosen (`frenchmedmcqa-mcqa`, `mediqal-mcqa_mcqu`, `mediqal-mcqa_mcqm`, `medexpqa-mcqa`, `frbmedqa-mcqa`) is chosen on the Hamming score of the validation set, the first score of these tasks in the table of the benchmark: a run keeps the model of the epoch whose Hamming score is the highest. It was chosen on the accuracy of the classes that a question is answered with, one for each set of answers, which is the exact match ratio: a question whose answers are half right counts for nothing in it, and for a half in the Hamming score. The two tasks whose questions have several right answers, `frenchmedmcqa-mcqa` and `mediqal-mcqa_mcqm`, may keep another epoch than before: their runs say `kept_epoch: highest hamming_score`, and are other runs than the ones of before, with other names, which `collect-and-average-scores` does not average with them. For a question that has one right answer, the two scores are the same number: the runs of `mediqal-mcqa_mcqu`, `medexpqa-mcqa` and `frbmedqa-mcqa` keep the epoch that they kept, and their names.

**The label that a run of FlauBERT scores for a word.** FlauBERT is given the words of a sentence one by one, and each sub-token of a word learns the label of the word ([task.md](./task.md)). In the first version of the benchmark, a run of FlauBERT on a task that labels words (`pos`, `ner`) scored the label of each sub-token: the numbers of the paper for FlauBERT on these tasks are such scores, where the ones of the other models are the scores of one label per word. Since January 2026 a run compares its predictions with the labels of all the words of a sentence, and the ones of FlauBERT, one per sub-token, were refused: the run stopped after its training, without results. A run now scores one label per word, the one of its first sub-token, as the runs of the other models and as the command that predicts: on its test set, and on its validation set, whose scores choose the epoch that it keeps. What the model learns does not change: each sub-token of a word still learns its label in the training set. The run says so in its results, `label_of_a_word: first sub-token`. It is another run than the one of before, with another name: the command that trains computes it, and leaves the results of before where they are. `collect-and-average-scores` does not average the runs of before with the ones of today, and says how many runs of before it reads: see [tools.md](./tools.md). The runs of FlauBERT on the other kinds of tasks, and the runs of the other models, keep their names.

The script of a task can also be started by hand, or by its launcher, with the same options and three more, `--run_dir`, `--output_dir` and `--data_dir`, for other directories than the ones of the repository: see [recipes/README.md](../recipes/README.md).

## What the runs are computed on

| Option                          | What it does                                                                                              |
|:--------------------------------|:----------------------------------------------------------------------------------------------------------|
| nothing                         | One run after the other, each on one GPU: the first one that is visible, even when the machine has several. Without a GPU, the one of a Mac, or the CPU |
| `--devices cpu`                 | One run after the other, on the CPU, whatever the machine has                                              |
| `--devices N`                   | N runs at the same time, each on one of N GPUs                                                             |
| `--devices N --strategy ddp`    | One run after the other, each trained on N GPUs                                                            |
| `--slurm <profile>`             | Nothing is computed: a job array for SLURM is written                                                      |

- **One GPU for a run.** A machine that has several GPUs would give all of them to a run, each reading a batch (`DataParallel`): the run would not train with the batch size of its task. A run takes the first GPU of `CUDA_VISIBLE_DEVICES`, or the GPU 0.
- **`--devices N`: one run per GPU.** The GPUs are the first N ones of `CUDA_VISIBLE_DEVICES`, or the N first GPUs of the machine. A run has its GPU until it ends, then the next run takes it. What each run prints is written in `logs/<task>_<model>_seed<seed>.log`, and the command says which run starts on which GPU, and how it ends.
- **`--devices N --strategy ddp`: N GPUs for a run.** N processes train the run together, one per GPU (`DistributedDataParallel`). Each of them reads `batch_size / N` examples of a batch: the batch is the one of the task, which has to be divisible by N, and the weights are updated as often as on one GPU. The processes evaluate on the validation set after each epoch, keep the best model, and stop. The run then evaluates this model on the test set and writes its results, alone, as a run on one GPU does. The training of a decoder is shared in the same way, when all its weights or small matrices are trained (`full_finetuning`, `lora`, `dora`): the run, which keeps no model, is left the weights that the processes trained, and answers the test set alone ([decoders.md](./decoders.md)). `DRBENCHMARK_DISTRIBUTED_ON_CPU=1`, in the environment, makes the processes share the CPU: a way to try it without GPUs.
- **`--half_precision true`: an encoder is fine-tuned with numbers of 16 bits.** A run computes with numbers of 32 bits, single precision. With this option, what does not need them is computed with numbers of 16 bits (automatic mixed precision, `fp16` for the Trainer), which a GPU of NVIDIA computes faster and in less memory. The weights stay in single precision, and so does the model that the run keeps, whose description and model card say how it was fine-tuned. The numbers of the run are slightly different, the ones of its training and the scores that it computes on its validation and test sets, with the same numbers of 16 bits: it is another run than the one in single precision, with `half_precision: true` in its hyper-parameters and another name, and [collect-and-average-scores](./tools.md) does not average the two together. A run that does not ask for it has the name that it had. `half_precision: true` in `config.yaml` asks it of every run that fine-tunes an encoder. The run is computed on a GPU: one of NVIDIA, or the one of a Mac with libraries that know how (transformers 4.57, accelerate 1.16 and torch 2.15 do; transformers 4.40 does not). Elsewhere it stops before it trains anything, and says why: on the CPU, or with libraries that do not compute so on its GPU. The GPU of a Mac gains nothing from it: with DrBERT-7GB, two epochs of QUAERO MEDLINE took 33 s instead of 26 s, and five epochs of CLISTER 63 s instead of 53 s. The command that predicts computes in single precision: with the model of such a run, its predictions on the test set are close to the ones of the run and not the same (one label in the 833 sentences of QUAERO MEDLINE, and similarity scores of CLISTER that are 0.0006 apart on average, 0.002 at most). A decoder is computed in the precision of its weights ([decoders.md](./decoders.md)): the option is refused for it.
- The results of a run say what it was trained on (`hardware`). A training does not give exactly the same numbers on every device: [collect-and-average-scores](./tools.md) says when the runs that it averages were not trained on the same hardware.

## SLURM

```bash
python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm default > jobs.sh    # look at it, then: sbatch jobs.sh
python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm jean-zay --submit
```

`--slurm <profile>` writes a job array with one job for each run that is asked for and that is not computed yet. It is printed, or given to `sbatch` with `--submit`.

- A job is the command for one run: `python -m drbenchmark.train.cli --tasks <task> --models <model> --nb-run 1 --seed <seed>`, with the options of the recipes that were given, as a step of the job (`srun`).
- A job goes to the repository first: the job array is submitted from any directory. The logs of the jobs are in `logs/`.
- Once the jobs are done, the same command only writes the jobs of the runs that failed or were not done. When every run is computed, it says so, and writes nothing.

A profile is a YAML file of [slurm/](../slurm/), named after its cluster:

```yaml
# What each job asks SLURM for: the `#SBATCH` lines. An option that is true has no value
options:
  job-name: DrBenchmark
  gpus-per-node: 1
  time: "01:30:00"
  partition: gpu
# How many jobs of the array run at the same time
max_running_jobs: 100
# What a job runs before the command
setup: |
  source ~/.profile
  conda activate DrBenchmark
```

`srun: false` starts the command without `srun`. With `--devices N --strategy ddp`, each job trains its run on N GPUs: the profile has to ask for them (`gpus-per-node: N`). For a job array of your own, `--job $SLURM_ARRAY_TASK_ID` makes the command do the run that has this number among the ones it is asked for.

The modules are in [drbenchmark/train/](../drbenchmark/train/): `cli` (the command), `arguments` (the options of the script of a task), `run` (the name of a run and its files), `runs` (the runs that were computed), `trainer` (the steps that the kinds of tasks share), `distributed` (the training on several GPUs) and `slurm` (the job arrays).
