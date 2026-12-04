"""Tests of the job arrays for SLURM that the command that trains writes: `--slurm <profile>`.

SLURM is not there. A job array is run by bash as one of its jobs, with programs that only
record how they are called instead of `srun`, `conda`, `module` and `python`, and `sbatch` is a
program that keeps what it is given.
"""

import os
import shutil
import subprocess
import sys

import pytest

from helpers import PACKAGE, REPO, Task, copy_package, python_m, use_repository

from drbenchmark.train import arguments as script_arguments, run as run_module, slurm

MODELS = ["first/model", "second/model"]


@pytest.fixture
def repository(tmp_path):
    """A copy of the repository: the package, the recipes, the profiles of the clusters and a file of two models."""
    root = tmp_path / "repository"
    root.mkdir()
    copy_package(root)
    shutil.copy(REPO / "config.yaml", root)
    shutil.copytree(REPO / "recipes", root / "recipes", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "slurm", root / "slurm")
    (root / "models.yaml").write_text("First: first/model\nSecond: second/model\n")
    return root


@pytest.fixture
def elsewhere(tmp_path):
    directory = tmp_path / "elsewhere"
    directory.mkdir()
    return directory


def job_array(repository, *arguments, profile="default", cwd=None, **variables):
    """Ask the command of a repository for the job array of runs: what it prints, and what it says."""
    return python_m("drbenchmark.train.cli", *arguments, "--slurm", profile, repository=repository, cwd=cwd, timeout=120, **variables)


def run_job(script, number, directory, cwd):
    """Run a job of a job array with bash, from a directory: its exit code, and what it called.

    `srun`, `conda`, `module` and `python` record their arguments, one per line after their
    name, in the order they are called: [[program, argument, ...]].
    """
    programs, home, recorded = directory / "bin", directory / "home", directory / "called.txt"
    programs.mkdir(parents=True, exist_ok=True)
    home.mkdir(exist_ok=True)
    for name in (".profile", ".bashrc"):
        (home / name).touch()
    recorded.write_text("")
    for name in ("srun", "conda", "module", "python"):
        program = programs / name
        program.write_text(f"#!/bin/sh\n{{ echo '{name}'; for argument in \"$@\"; do printf '%s\\n' \"$argument\"; done; echo; }} >> '{recorded}'\n")
        program.chmod(0o755)
    path = directory / "job_array.sh"
    path.write_text(script)
    # Nothing of the environment of the tests is given to the job
    environ = {"PATH": f"{programs}{os.pathsep}/usr/bin{os.pathsep}/bin", "HOME": str(home), "SLURM_ARRAY_TASK_ID": str(number)}
    completed = subprocess.run(["bash", str(path)], cwd=cwd, env=environ, capture_output=True, text=True, timeout=60)
    calls = [call.split("\n") for call in recorded.read_text().split("\n\n") if call]
    return completed, calls


def options_of(script):
    """The `#SBATCH` lines of a job array: {option: value}."""
    lines = [line[len("#SBATCH --"):] for line in script.splitlines() if line.startswith("#SBATCH --")]
    return {line.split("=", 1)[0]: (line.split("=", 1)[1] if "=" in line else True) for line in lines}


def results_of(repository, task_name, model, seed, *options, monkeypatch):
    """Where the run of a task for a model writes its results, in a repository."""
    task = Task(task_name)
    use_repository(monkeypatch, repository)
    argv = [f"--config={repository / 'recipes' / 'fr' / task.recipe / 'yaml' / task.config_path.name}", f"--model={model}", "--seed", str(seed), *options]
    if task.cli_subset:
        argv += ["--subset", task.cli_subset]
    return run_module.get_run_path(script_arguments.read_arguments(argv))


# ---------------------------------------------------------------------------------------------
# The profiles of the clusters
# ---------------------------------------------------------------------------------------------

def test_profiles_of_the_repository():
    assert slurm.profiles() == ["default", "jean-zay"]
    default, jean_zay = slurm.read_profile("default"), slurm.read_profile("jean-zay")
    for profile in (default, jean_zay):
        assert sorted(profile) == ["max_running_jobs", "options", "setup"] and profile["max_running_jobs"] == 100
        # One GPU for each job, which does one run
        assert (profile["options"]["job-name"], profile["options"]["ntasks"], profile["options"]["gpus-per-node"]) == ("DrBenchmark", 1, 1)
        assert profile["options"]["time"] == "01:30:00"
        assert profile["setup"].splitlines()[-1] == "conda activate DrBenchmark"
    assert (default["options"]["partition"], default["options"]["constraint"]) == ("gpu", "GPURAM_Min_12GB")
    assert (jean_zay["options"]["partition"], jean_zay["options"]["qos"], jean_zay["options"]["account"]) == ("gpu_p2", "qos_gpu-t3", "<ACCOUNT>@v100")
    assert jean_zay["setup"].splitlines()[0] == "module purge"
    # The command names them
    usage = python_m("drbenchmark.train.cli", "--help")
    assert "(default, jean-zay)" in " ".join(usage.stdout.split())


@pytest.mark.parametrize("content, expected", [
    ("options:\n  array: 0-10\n", "array is written by the command, which gives one job to each run"),
    ("options: [a, b]\n", "a profile has `options`, what each job asks SLURM for, `max_running_jobs` and `setup`"),
    ("options: {}\nmodules: [x]\n", "modules is not known. A profile has `options`, `max_running_jobs`, `setup` and `srun`"),
    ("max_running_jobs: 0\n", "`max_running_jobs` is a number of jobs, at least 1"),
    ("max_running_jobs: many\n", "`max_running_jobs` is a number of jobs, at least 1"),
    ("options: [unclosed\n", "is not a YAML file: "),
])
def test_profile_that_cannot_be_read_is_said(content, expected, repository, monkeypatch):
    use_repository(monkeypatch, repository)
    monkeypatch.setattr("drbenchmark.paths.SLURM_DIR", str(repository / "slurm"))
    (repository / "slurm" / "mine.yaml").write_text(content)
    with pytest.raises(slurm.SlurmError) as error:
        slurm.read_profile("mine")
    assert str(error.value).startswith(f"{repository}/slurm/mine.yaml") and expected in str(error.value)


def test_unknown_profile_is_refused(repository):
    completed = job_array(repository, "--tasks", "cas-pos", profile="nowhere")
    assert completed.returncode == 1 and completed.stdout == ""
    assert completed.stderr.splitlines()[-1] == (
        f"nowhere is not a profile of {repository}/slurm: its profiles are default, jean-zay. A profile is a YAML file named after its cluster.")


# ---------------------------------------------------------------------------------------------
# The job array of the runs that are asked for
# ---------------------------------------------------------------------------------------------

def test_job_array_has_one_job_for_each_run(repository, elsewhere, tmp_path):
    completed = job_array(repository, "--tasks", "cas-pos", "e3c-ner_clinical", "--nb-run", "2", cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    script = completed.stdout
    assert "INFO::8 run(s): 8 to compute, 0 already computed" in completed.stderr

    # What each job asks SLURM for: the options of the profile, the logs in the repository, and one job for each run
    profile = slurm.read_profile("default")
    assert script.startswith("#!/bin/bash\n#SBATCH --")
    assert options_of(script) == {
        "output": f"{repository}/logs/%x_%A_%a.out", "error": f"{repository}/logs/%x_%A_%a.err",
        **{name: str(value) for name, value in profile["options"].items()}, "array": "0-7%100",
    }
    assert subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode == 0
    assert "\n# Written by `python -m drbenchmark.train.cli --slurm default`: one job for each of the 8 run(s) that are not\n" in script

    # Task by task, then model by model: each job does one run, with its seed, as a step of the job
    runs = [(task, model, seed) for task in ("cas-pos", "e3c-ner_clinical") for model in MODELS for seed in (0, 1)]
    for number, (task, model, seed) in enumerate(runs):
        done, calls = run_job(script, number, tmp_path / "slurm", cwd=tmp_path)
        assert done.returncode == 0, done.stderr
        # What the profile sets up, then the command, in the repository: the job array is submitted from any directory
        assert calls == [
            ["conda", "activate", "DrBenchmark"],
            ["srun", "python", "-m", "drbenchmark.train.cli", "--tasks", task, "--models", model, "--nb-run", "1", "--seed", str(seed)],
        ]
        assert done.stdout == f"job {number}: python -m drbenchmark.train.cli --tasks {task} --models {model} --nb-run 1 --seed {seed}\n"
    # The job array is not bigger than its runs
    done, calls = run_job(script, len(runs), tmp_path / "slurm", cwd=tmp_path)
    assert calls[-1] == ["srun"]


def test_job_goes_to_the_repository(repository, elsewhere, tmp_path):
    """The command of a job is the one of the package of the repository, wherever the job array is submitted from."""
    script = job_array(repository, "--tasks", "cas-pos", "--models", "first/model", cwd=elsewhere).stdout
    assert f"\ncd {repository} || exit 1\n" in script
    # A repository that is not there any more: the job stops before it sets its environment up
    gone = script.replace(f"cd {repository} ", f"cd {repository}-moved ")
    done, calls = run_job(gone, 0, tmp_path / "slurm", cwd=tmp_path)
    assert done.returncode == 1 and calls == []


def test_runs_that_are_computed_have_no_job(repository, monkeypatch, tmp_path):
    """The command does not compute again a run whose results exist: it has no job either."""
    asked = ("--tasks", "cas-pos", "cas-cls", "--models", "first/model", "--nb-run", "2")
    for task, seed in (("cas-pos", 1), ("cas-cls", 0)):
        results = results_of(repository, task, "first/model", seed, monkeypatch=monkeypatch)
        os.makedirs(os.path.dirname(results), exist_ok=True)
        open(results, "w").close()

    completed = job_array(repository, *asked)
    assert "INFO::4 run(s): 2 to compute, 2 already computed" in completed.stderr
    assert options_of(completed.stdout)["array"] == "0-1%100"
    jobs = [run_job(completed.stdout, number, tmp_path / "slurm", cwd=tmp_path)[1][-1] for number in (0, 1)]
    assert [(job[5], job[-1]) for job in jobs] == [("cas-pos", "0"), ("cas-cls", "1")]

    # A run with other options is another run: it is not computed
    assert "INFO::4 run(s): 4 to compute, 0 already computed" in job_array(repository, *asked, "--epochs", "2").stderr
    # The model is the same one by its short name: its runs are the same ones
    assert "INFO::4 run(s): 2 to compute, 2 already computed" in job_array(repository, *asked[:3], "--models", "first", "--nb-run", "2").stderr

    # Once every run is computed, there is nothing to submit
    for task, seed in (("cas-pos", 0), ("cas-cls", 1)):
        results = results_of(repository, task, "first/model", seed, monkeypatch=monkeypatch)
        open(results, "w").close()
    completed = job_array(repository, *asked)
    assert completed.returncode == 1 and completed.stdout == ""
    assert completed.stderr.splitlines()[-2:] == [completed.stderr.splitlines()[-2], "Every run is computed: there is no job to write."]
    assert "INFO::4 run(s): 0 to compute, 4 already computed" in completed.stderr.splitlines()[-2]


def test_options_of_the_runs_are_given_to_the_jobs(repository, tmp_path):
    completed = job_array(repository, "--tasks", "cas-pos", "--models", "first/model", "--seed", "5", "--nb-run", "2", "--epochs", "2",
                          "--offline", "false", "--devices", "cpu", "--log-level", "DEBUG")
    assert completed.returncode == 0, completed.stderr[-3000:]
    jobs = [run_job(completed.stdout, number, tmp_path / "slurm", cwd=tmp_path)[1][-1] for number in (0, 1)]
    assert jobs == [
        ["srun", "python", "-m", "drbenchmark.train.cli", "--tasks", "cas-pos", "--models", "first/model", "--nb-run", "1", "--seed", seed,
         "--epochs", "2", "--offline", "False", "--devices", "cpu", "--log-level", "DEBUG"]
        for seed in ("5", "6")
    ]
    # A job whose run is shared between the GPUs that the profile asks for
    completed = job_array(repository, "--tasks", "cas-pos", "--models", "first/model", "--devices", "2", "--strategy", "ddp")
    assert run_job(completed.stdout, 0, tmp_path / "slurm", cwd=tmp_path)[1][-1][-4:] == ["--devices", "2", "--strategy", "ddp"]


def test_models_are_given_to_the_jobs_as_they_are_found_from_the_repository(repository, elsewhere, tmp_path):
    """A job runs in the repository: a model that is given from the current directory is given by its whole path, in one argument."""
    (elsewhere / "my model").mkdir()
    completed = job_array(repository, "--tasks", "cas-pos", "--models", "my model", "Some-Org/It's a model", cwd=elsewhere)
    assert completed.returncode == 0, completed.stderr[-3000:]
    jobs = [run_job(completed.stdout, number, tmp_path / "slurm", cwd=tmp_path)[1][-1] for number in (0, 1)]
    assert [job[job.index("--models") + 1] for job in jobs] == [str(elsewhere / "my model"), "Some-Org/It's a model"]
    assert all(job[job.index("--models") + 2:] == ["--nb-run", "1", "--seed", "0"] for job in jobs)


def test_profile_of_one_s_own_cluster(repository, tmp_path):
    (repository / "slurm" / "mine.yaml").write_text(
        "options:\n  partition: big\n  exclusive: true\n  requeue: false\n  time: '00:10:00'\n  output: /scratch/logs/%j.out\n"
        "max_running_jobs: null\nsrun: false\n")
    completed = job_array(repository, "--tasks", "cas-pos", "--models", "first/model", "--nb-run", "3", profile="mine")
    assert completed.returncode == 0, completed.stderr[-3000:]
    # An option that is true has no value, one that is false is not written, and nothing limits the jobs that run at the same time
    assert [line for line in completed.stdout.splitlines() if line.startswith("#SBATCH")] == [
        "#SBATCH --output=/scratch/logs/%j.out", f"#SBATCH --error={repository}/logs/%x_%A_%a.err", "#SBATCH --partition=big",
        "#SBATCH --exclusive", "#SBATCH --time=00:10:00", "#SBATCH --array=0-2",
    ]
    # Nothing to set up, and the command is not a step of the job
    done, calls = run_job(completed.stdout, 2, tmp_path / "slurm", cwd=tmp_path)
    assert calls == [["python", "-m", "drbenchmark.train.cli", "--tasks", "cas-pos", "--models", "first/model", "--nb-run", "1", "--seed", "2"]]


@pytest.mark.parametrize("options, expected", [
    (["--job", "0"], "--slurm writes one job for each run: --job is for a job array of your own"),
    (["--devices", "2"], "--slurm writes one job for each run: with --devices 2, give --strategy ddp for a job to use its GPUs"),
])
def test_options_that_do_not_go_with_a_job_array_are_refused(options, expected, repository):
    completed = job_array(repository, "--tasks", "cas-pos", *options)
    assert completed.returncode == 2 and expected in completed.stderr and completed.stdout == ""


def test_run_that_cannot_be_asked_for_is_said(repository):
    """As a batch that the GPUs of a run cannot share: before any job is written."""
    completed = job_array(repository, "--tasks", "cas-pos", "--models", "first/model", "--devices", "3", "--strategy", "ddp")
    assert completed.returncode == 1 and completed.stdout == ""
    assert completed.stderr.splitlines()[-1].startswith("cas-pos, first/model: The batch size of the run, 16, cannot be divided between 3 GPUs")
    # A test set without examples: each job would train its model, then fail
    completed = job_array(repository, "--tasks", "cas-pos", "--models", "first/model", "--max_test_samples", "-1")
    assert completed.returncode == 1 and completed.stdout == ""
    assert completed.stderr.splitlines()[-1].startswith("cas-pos, first/model: `max_test_samples` must be a whole number, at least 1, got -1: ")


# ---------------------------------------------------------------------------------------------
# The job array is given to sbatch
# ---------------------------------------------------------------------------------------------

def fake_sbatch(directory, answer="Submitted batch job 4242", code=0):
    """A program `sbatch` that keeps the script it is given, and answers as SLURM does: the directory that has it."""
    directory.mkdir(parents=True, exist_ok=True)
    program = directory / "sbatch"
    program.write_text(f"#!/bin/sh\ncat > '{directory}/submitted.sh'\necho \"$PWD\" > '{directory}/submitted_from.txt'\n"
                       + (f"echo '{answer}'\n" if code == 0 else f"echo '{answer}' >&2\nexit {code}\n"))
    program.chmod(0o755)
    return directory


def test_nothing_is_submitted_unless_it_is_asked(repository, tmp_path):
    programs = fake_sbatch(tmp_path / "bin")
    completed = job_array(repository, "--tasks", "cas-pos", "--models", "first/model", PATH=f"{programs}{os.pathsep}{os.environ['PATH']}")
    assert completed.returncode == 0 and completed.stdout.startswith("#!/bin/bash\n")
    assert not (programs / "submitted.sh").exists() and not (repository / "logs").exists()


def test_job_array_is_submitted(repository, elsewhere, tmp_path):
    programs = fake_sbatch(tmp_path / "bin")
    asked = ("--tasks", "cas-pos", "--models", "first/model", "--nb-run", "2")
    printed = job_array(repository, *asked).stdout
    completed = job_array(repository, *asked, "--submit", cwd=elsewhere, PATH=f"{programs}{os.pathsep}{os.environ['PATH']}")
    assert completed.returncode == 0, completed.stderr[-3000:]
    # What SLURM answers, and the script that it got: the one that is printed without --submit
    assert completed.stdout == "Submitted batch job 4242\n"
    assert (programs / "submitted.sh").read_text() == printed
    # The directory of the logs of the jobs is there before they start
    assert (repository / "logs").is_dir()


def test_what_sbatch_refuses_is_said(repository, tmp_path):
    programs = fake_sbatch(tmp_path / "bin", "sbatch: error: Batch job submission failed: Invalid account", code=1)
    asked = ("--tasks", "cas-pos", "--models", "first/model", "--submit")
    completed = job_array(repository, *asked, PATH=f"{programs}{os.pathsep}{os.environ['PATH']}")
    assert completed.returncode == 1 and completed.stdout == ""
    assert completed.stderr.splitlines()[-1] == "`sbatch` refused the job array: sbatch: error: Batch job submission failed: Invalid account"

    # A machine that has no SLURM: the directory of Python, and what bash needs
    completed = job_array(repository, *asked, PATH=f"{os.path.dirname(sys.executable)}{os.pathsep}/usr/bin{os.pathsep}/bin")
    if shutil.which("sbatch", path=f"{os.path.dirname(sys.executable)}{os.pathsep}/usr/bin{os.pathsep}/bin") is None:
        assert completed.returncode == 1
        assert completed.stderr.splitlines()[-1] == "`sbatch` is not a command of this machine: the job array was not submitted. Without --submit, it is printed."


def test_submit_needs_a_profile(repository):
    completed = python_m("drbenchmark.train.cli", "--tasks", "cas-pos", "--submit", repository=repository)
    assert completed.returncode == 2 and "--submit gives a job array to sbatch: it goes with --slurm" in completed.stderr


def test_module_of_the_job_arrays_does_not_load_what_trains():
    """The command writes a job array on a login node: it does not need the libraries that train."""
    source = (PACKAGE / "train" / "slurm.py").read_text()
    assert not any(f"import {library}" in source for library in ("torch", "transformers", "datasets", "numpy"))
