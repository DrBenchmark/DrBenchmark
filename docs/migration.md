# Coming from the earlier layout

The repository became a toolkit: a package, `drbenchmark/`, with one sub-package and one command for each thing it does. This page is for a repository that was used before: it says where everything went, and how to keep the runs that were computed.

## In four steps

```bash
git pull
pip install -r requirements.txt                              # `evaluate` and `python-liquid` are not needed any more
python -m drbenchmark.tools.cli migrate-layout               # lists what would be moved
python -m drbenchmark.tools.cli migrate-layout --move        # moves it
```

`migrate-layout` moves the runs, the kept models, the corpora and the copies of the models to their new places. **A run that was computed is read where it is moved**: its scores are collected, and its model predicts. It is a run of before: it was trained with the order of the examples and the dropout of one seed, whatever its own ([below](#what-changed-for-a-run)), and gets the name that such a run has now. **The command that trains computes the runs of today**, which draw them with their seed, next to the ones of before. Nothing is replaced, and what cannot be moved is listed with the reason: see [tools.md](./tools.md#migrate-layout).

Then:

- **`models.txt` is now `models.yaml`**, with a short name for each model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`. A `models.txt` of yours is not read any more: copy its models to `models.yaml`.
- **A YAML file of a recipe of yours** loses `output_dir`, `run_dir` and `data_dir`: `migrate-layout` removes these lines when they are the ones of the earlier layout.
- **The recipes are in `recipes/fr/`**, the directory of the language of the benchmark, which is in French: `git pull` moves the ones of the benchmark there, with the template. The runs that were computed keep their names, which do not depend on where a recipe is, and the models that they kept predict as before: a kept model names the script of its task where it was, and the same script is read in `recipes/fr/`. The directory that a recipe had, `recipes/<recipe>/`, may still be there with what Git does not track: what the earlier layout kept in it (its data, its results, its kept models), which `migrate-layout` moves, the bytecode of its scripts, and the files that you added to it. `migrate-layout --move` removes this directory once it has nothing left but what nothing reads.
- **A recipe of yours, and a file that you added to a recipe of the benchmark** (the YAML file or the script of a task of yours) are not moved when Git does not track them, and are read where they are, in `recipes/<recipe>/`: a script or a YAML file of a task that is not in `recipes/fr/<recipe>/` is looked for there, with the prompts next to this YAML file. Their tasks are trained and their models predict as before. A launcher of yours, `run_<task>.sh`, starts the script that is next to it, with the YAML file of its recipe: when this script is one of the benchmark, which moved, the launcher is to move with it, to `recipes/fr/<recipe>/scripts/`, and its YAML file to `recipes/fr/<recipe>/yaml/`.
- **The launchers are in the directory of their recipe**, next to its README, and no longer with its scripts: `bash recipes/fr/cas/run_pos.sh <model>`. A launcher finds its files from its own location, `scripts/<task>.py` and `yaml/<task>.yaml`, where it had `<task>.py` and `../yaml/<task>.yaml`. A command of yours that names a launcher of the benchmark in `scripts/` is to change. A launcher of yours runs where it is, next to the script that it starts. The tests of the repository look for the launcher of a task in the directory of its recipe: to put yours there, move it and change its two paths in this way.
- **To put a recipe of yours with the other ones**, run `migrate-layout` first, which reads the earlier layout where it was, then move it: `mv recipes/mycorpus recipes/fr/mycorpus`, or `git mv` when Git tracks it. A script that is moved finds the package from its own location, which is then one directory deeper: `parents[4]` instead of `parents[3]`, in the line that adds the root of the repository to the search path. A relative path of a YAML file that leaves the recipe, and a link of a README, have one more `../`. In a repository of yours where Git tracks a file that you added to a recipe of the benchmark, `git pull` moves it with the recipe and stops for you to confirm it (`CONFLICT (file location)`): a script is then to change in the same way. The tests of the repository look for the recipes in `recipes/fr/`: a recipe of yours is moved there before they are run.
- **The corpora** are described in [drbenchmark/corpus/catalogue/](../drbenchmark/corpus/catalogue/), one module for each corpus, in the directory of its language: [corpus.md](./corpus.md#the-catalogue). A corpus that was added to the list of `drbenchmark/corpus/registry.py`, with its module of `drbenchmark/corpus/converters/`, becomes such a module.
- **The scores** are collected again, in `reports/` instead of `stats/`: `python -m drbenchmark.tools.cli report`.
- **The copies of the models** are moved as they are. Since February 2025 the earlier script saved what `AutoModel` loads, not the files that the HuggingFace Hub has: `python -m drbenchmark.model.cli download --force` saves the ones of the models of `models.yaml` again, and `download <model> --force` the copy of another model, on a machine that has the network. [model.md](./model.md#copies-that-an-earlier-version-saved) says what such a copy lacks, which results it changed, and how to compute them again: the runs that read it are kept.
- **A conda environment** that was made before can remove what is not used any more: `pip uninstall evaluate python-liquid`.

## Commands

| Before                                                    | Now                                                                              |
|:----------------------------------------------------------|:---------------------------------------------------------------------------------|
| `python run.py --tasks ... --models ...`                  | `python -m drbenchmark.train.cli --tasks ... --models ...`                       |
| `python predict.py ...`                                   | `python -m drbenchmark.predict.cli ...`                                          |
| `python download_datasets_locally.py`                     | `python -m drbenchmark.corpus.cli download`                                      |
| `python download_models_locally.py`                       | `python -m drbenchmark.model.cli download`                                       |
| `python tools/CollectAndAverageScores.py`                 | `python -m drbenchmark.tools.cli collect-and-average-scores`                     |
| `python tools/<Tool>.py`                                  | `python -m drbenchmark.tools.cli <tool>`: the same name, in lower case with hyphens |
| `python tools/RemoveKeptModels.py [--remove]`             | `python -m drbenchmark.model.cli remove --fine-tuned [--yes]`                    |
| `python tools/WriteSlurmScriptForMissingRuns.py`          | `python -m drbenchmark.train.cli ... --slurm <profile>`                          |
| `sbatch run_all_slurm.sh`                                 | `python -m drbenchmark.train.cli --tasks all --nb-run 4 --slurm default --submit` |
| `sbatch run_all_jean_zay.sh`, `sbatch run_one_jean_zay.sh` | `python -m drbenchmark.train.cli ... --slurm jean-zay --submit`                  |
| `import predict` in a notebook                            | `from drbenchmark import predict`                                                |

New commands: `python -m drbenchmark.corpus.cli` (`list`, `info`, `verify`, `prepare`, `import`, `export`), `python -m drbenchmark.model.cli` (`list`, `info`, `verify`, `remove`, `publish`), `python -m drbenchmark.metrics.cli`, and the tools `report` and `migrate-layout`.

## Files and directories

| Before                                                    | Now                                                                              |
|:----------------------------------------------------------|:---------------------------------------------------------------------------------|
| `run.py`                                                  | `drbenchmark/train/cli.py`                                                       |
| `predict.py`                                              | `drbenchmark/predict/` (`cli.py`, `predictor.py`, `files.py`, `display.py`)      |
| `recipes/common/utils.py`                                 | `drbenchmark/train/arguments.py`, `drbenchmark/train/run.py`                     |
| `recipes/common/training.py`                              | `drbenchmark/train/trainer.py`                                                   |
| `recipes/common/<kind>.py`                                | `drbenchmark/task/<kind>.py`, `drbenchmark/model/encoders/<kind>.py`             |
| `metrics/seqeval.py`, the library `evaluate`              | `drbenchmark/metrics/`, which calls `seqeval` itself                             |
| `data_loaders_hf/DEFT2019.py`                             | `drbenchmark/corpus/catalogue/fr/deft2019.py`                                    |
| `tools/<Tool>.py`                                         | `drbenchmark/tools/{scores,runs,analysis}/<tool>.py`                             |
| `tools/README.md`                                         | [docs/tools.md](./tools.md)                                                      |
| `TUTORIAL.md`, `recipes/ADDING_A_TASK.md`                 | [docs/tutorial.md](./tutorial.md), [docs/adding_a_task.md](./adding_a_task.md)   |
| `predict_demo.ipynb`                                      | [notebooks/predict_demo.ipynb](../notebooks/predict_demo.ipynb)                  |
| `models.txt`                                              | `models.yaml`                                                                    |
| `run_all_slurm.sh`, `run_all_jean_zay.sh`, `run_one_jean_zay.sh` | `slurm/default.yaml`, `slurm/jean-zay.yaml`                               |
| `stats/`                                                  | `reports/`                                                                       |
| `recipes/<recipe>/`: its scripts, its YAML files, its README | `recipes/fr/<recipe>/`: the directory of the language of the benchmark, which is in French |
| `recipes/template/`                                       | `recipes/fr/template/`, next to the recipes                                      |
| `recipes/<recipe>/data/local_hf_<subset>/`                | `corpora/<corpus>/<subset>/`, with a manifest                                    |
| `recipes/<recipe>/runs/<run>.json`                        | `runs/<task>/<run>.json`                                                         |
| `recipes/<recipe>/save_models/<run>_best_model/`          | `models/fine_tuned/<task>/<run>/`                                                |
| `models/<organisation>_<model>/`, in lower case           | `models/pretrained/<organisation>/<model>/`, with a manifest                     |

The scripts of the recipes are named after their task, and their launchers after their YAML file, in the directory of the recipe:

| Before                                                    | Now                                          |
|:----------------------------------------------------------|:---------------------------------------------|
| `scripts/task_1_finetuning_bert_pos.py`, `scripts/finetuning_bert_ner.py` | `scripts/pos.py`, `scripts/ner.py` |
| `scripts/run_task_1.sh`, `scripts/run.sh`                 | `run_pos.sh`, `run_ner.sh`                   |
| `yaml/pos.yaml`                                           | `yaml/pos.yaml`: without `output_dir`, `run_dir` and `data_dir` |

The names of the files follow four rules: lower case and underscores; a name says what the file has; neither `bert` nor the number of a task; one word for one notion.

## What changed for a run

- **Its name** is built from what it computes: its task, its model, its seed and its hyper-parameters. It no longer depends on where its files are, nor on the offline mode: a run that was computed with the network is not computed again without it.
- **Its seed** draws the order of the examples of each epoch and what its training drops, with the weights that are added to its model. Since the first version of the benchmark, the library that trains seeded the first two again with a seed of its own, which the scripts did not give to it: every run of a task read its examples in the same order and dropped the same numbers, whatever its seed, and the standard deviations of the paper are the ones of the added weights alone. A run of today says what its seed draws, `seed_draws`, and has another name: the command that trains computes every run that trains its model again, the results of before stay where they are, and `collect-and-average-scores` does not average the ones with the others, and says how many runs of before it reads. Move the results of before out of `runs/<task>/` to build the tables of today. See [train.md](./train.md).
- **Its model** is named in its results (`model`): the name on the HuggingFace Hub, with or without the network.
- **Its results** also say what it was trained on (`hardware`), and which revision of its model and which corpus it read (`sources`).
- **`--offline`** only forbids the network. The corpus is read in the same directory in both modes: with the network, it is downloaded and saved there first when it is not.
- **`--fewshot`** is now `--train_ratio`, and `fewshot` is `train_ratio` in a YAML file: the proportion of the training set that a run uses, which is not what few-shot learning names. Showing a few examples of the training set to a model that is not trained is a method of the decoders, `--method few_shot`, with `--shots`: see [decoders.md](./decoders.md). The earlier name is still read, on the command line and in a YAML file of yours, and a line says the name of today. A run that was computed with it keeps its name: it is not computed again, and its results are read as they are. The tool that draws the scores of these runs, `plot-few-shot-scores`, is now `plot-train-ratio-scores`: its figures are written in `reports/train_ratio/` instead of `reports/fewshot/`.
- **The scores of the validation set of the tasks that label words** have the names of the scores of the test set: `overall_f1`, `overall_accuracy`, `overall_precision` and `overall_recall`, which were `f1`, `accuracy`, `precision` and `recall`. They are the same numbers, and a run keeps the epoch that it kept: no run is computed again, and no name changes. The results of a run of today say `overall_f1` where the ones of before say `f1`, for the score that chose its checkpoint. In a script of one's own, `metric_for_best_model="f1"` is still read.
- **The questions whose answers are chosen** keep the model of the epoch whose Hamming score is the highest on the validation set, the first score of the table. Their checkpoint was chosen on their exact match ratio, the accuracy of the classes that they are answered with. For the two tasks whose questions have several right answers, `frenchmedmcqa-mcqa` and `mediqal-mcqa_mcqm`, a run of today says which epoch it keeps and has another name: the command that trains computes it again, and `collect-and-average-scores` does not average it with the runs of before. Nothing changes for `mediqal-mcqa_mcqu`, `medexpqa-mcqa` and `frbmedqa-mcqa`, whose questions have one right answer: the two scores are the same number. See [train.md](./train.md).
- **The classification tasks** that give one class to an example (`cas-cls`, `essai-cls`, `diamed-cls`, `frenchmedmcqa-cls`, `deft2020-cls`, `pxcorpus-cls`, `parhaf-cls`) keep the model of the epoch whose weighted F1 is the highest on the validation set, the score of the table. Their checkpoint was chosen on the accuracy of this set: the numbers of the paper for these tasks are the ones of such models. A run of today says which epoch it keeps and has another name: the command that trains computes it again, the results of before stay where they are, and `collect-and-average-scores` does not average the ones with the others. Move the results of before out of `runs/<task>/` to build the tables of today. See [train.md](./train.md).
- **The two similarity tasks**, `clister-regr` and `deft2020-regr`, keep the model of the epoch whose EDRM is the highest on the validation set. Their checkpoint was chosen on the RMSE of this set, and their runs kept the epoch of the highest RMSE, often the first one, since the first version of the benchmark: the numbers of the paper for these two tasks are the ones of such models. Their EDRM also counted a predicted score outside of 0 to 5 as an answer that is missing: it is now brought back to 0 or to 5 ([metrics.md](./metrics.md)). A run of today says which epoch it keeps and has another name: the command that trains computes it again, the results of before stay where they are, and `collect-and-average-scores` does not average the ones with the others. Move the results of before out of `runs/clister-regr/` and `runs/deft2020-regr/` to build the tables of today. See [train.md](./train.md).
- **FlauBERT, on the tasks that label words** (`pos`, `ner`), scores one label per word: the one of its first sub-token, as the other models. Its runs scored the label of each sub-token in the first version of the benchmark, and the numbers of the paper for FlauBERT on these tasks are such scores; since January 2026 they stopped without results. A run of today says which label it scores and has another name: the command that trains computes it, the results of before stay where they are, and `collect-and-average-scores` does not average the ones with the others. Move the results of before out of `runs/<task>/` to build the tables of today. See [train.md](./train.md).
- **One GPU** is used by a run, even on a machine that has several: `--devices` and `--strategy` say otherwise. See [train.md](./train.md).
- **A subset in another language** that a launcher of E3C or of MantraGSC was given by hand, `run_ner.sh <model> English_clinical`, was a run of the task `e3c-ner`, in `runs/e3c-ner/`. It is now a run of `e3c-ner_clinical@en`, a task of its own, in `runs/e3c-ner_clinical@en/`: under another name, it is computed again. See [corpus.md](./corpus.md#other-languages).
- **DEFT-2019** is prepared once from the files of its distribution, `python -m drbenchmark.corpus.cli prepare DEFT2019 --from <directory>`, instead of being read from `recipes/deft2019/data/` by a loading script, which the recent versions of `datasets` do not run any more.
