"""Job arrays for SLURM: one job for each run that is not computed yet, with the profile of a cluster.

A profile is a YAML file of `slurm/`, named after its cluster: what each job asks SLURM for
(`options`, the `#SBATCH` lines), how many jobs run at the same time (`max_running_jobs`), and
what a job runs before the command that trains (`setup`: the modules to load, the environment
to activate).

A job is the command that trains, for one run: `python -m drbenchmark.train.cli --tasks <task>
--models <model> --nb-run 1 --seed <seed>`. The job array goes to the directory of the
repository first: it can be submitted from any directory.
"""

import os
import shlex
import subprocess

from .. import paths

# What the command writes itself in a job array: a profile does not give it
RESERVED = ("array",)


class SlurmError(Exception):
    """A job array cannot be written or submitted: the message says why."""


def profiles():
    """The names of the profiles of `slurm/`."""
    names = sorted(os.listdir(paths.SLURM_DIR)) if os.path.isdir(paths.SLURM_DIR) else []
    return [os.path.splitext(name)[0] for name in names if name.endswith(".yaml")]


def read_profile(name):
    """The profile of a cluster: {"options": {...}, "max_running_jobs": ..., "setup": ...}."""
    path = os.path.join(paths.SLURM_DIR, f"{name}.yaml")
    if not os.path.isfile(path):
        raise SlurmError(f"{name} is not a profile of {paths.SLURM_DIR}: its profiles are {', '.join(profiles()) or 'none'}. "
                         "A profile is a YAML file named after its cluster.")
    # Imported where it is used: a command starts without the libraries, and says the one that is not installed (see `dependencies`)
    import yaml

    with open(path, encoding="utf-8") as f:
        try:
            profile = yaml.safe_load(f) or {}
        except yaml.YAMLError as error:
            raise SlurmError(f"{path} is not a YAML file: {error}")
    if not isinstance(profile, dict) or not isinstance(profile.get("options", {}), dict):
        raise SlurmError(f"{path}: a profile has `options`, what each job asks SLURM for, `max_running_jobs` and `setup`")
    unknown = sorted(set(profile) - {"options", "max_running_jobs", "setup", "srun"})
    if unknown:
        raise SlurmError(f"{path}: {', '.join(unknown)} is not known. A profile has `options`, `max_running_jobs`, `setup` and `srun`")
    reserved = sorted(set(profile.get("options", {})) & set(RESERVED))
    if reserved:
        raise SlurmError(f"{path}: {', '.join(reserved)} is written by the command, which gives one job to each run")
    limit = profile.get("max_running_jobs")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise SlurmError(f"{path}: `max_running_jobs` is a number of jobs, at least 1")
    return profile


def option(name, value):
    """A `#SBATCH` line: an option that is true has no value."""
    return f"#SBATCH --{name}" if value is True else f"#SBATCH --{name}={value}"


def job_array(profile_name, commands):
    """The script of a job array that does commands, one for each job: a text for `sbatch`.

    `commands` are lists of arguments. The logs of the jobs are written in `logs/`, in the repository.
    """
    profile = read_profile(profile_name)
    if not commands:
        raise SlurmError("Every run is computed: there is no job to write.")
    options = {
        "output": os.path.join(paths.LOGS_DIR, "%x_%A_%a.out"),
        "error": os.path.join(paths.LOGS_DIR, "%x_%A_%a.err"),
        **profile.get("options", {}),
    }
    limit = profile.get("max_running_jobs")
    options["array"] = f"0-{len(commands) - 1}" + (f"%{limit}" if limit else "")
    lines = ["#!/bin/bash"]
    lines += [option(name, value) for name, value in options.items() if value is not None and value is not False]
    lines += [
        "",
        f"# Written by `python -m drbenchmark.train.cli --slurm {profile_name}`: one job for each of the {len(commands)} run(s) that are not",
        "# computed yet. A run whose results exist is not computed again: the same command, later, only writes the jobs of",
        "# the runs that are still missing.",
        "",
        f"cd {shlex.quote(paths.REPO_DIR)} || exit 1",
        "",
    ]
    setup = (profile.get("setup") or "").strip("\n")
    if setup:
        lines += [setup, ""]
    lines.append("JOBS=(")
    lines += [f"    {shlex.quote(shlex.join(command))}" for command in commands]
    lines += [
        ")",
        "",
        "COMMAND=${JOBS[$SLURM_ARRAY_TASK_ID]}",
        'echo "job $SLURM_ARRAY_TASK_ID: $COMMAND"',
        # `srun` starts the command as a step of the job, which SLURM accounts for
        'eval "srun $COMMAND"' if profile.get("srun", True) else 'eval "$COMMAND"',
        "",
    ]
    return "\n".join(lines)


def submit(script):
    """Give a job array to `sbatch`: what it answers."""
    os.makedirs(paths.LOGS_DIR, exist_ok=True)
    try:
        completed = subprocess.run(["sbatch"], input=script, capture_output=True, text=True)
    except FileNotFoundError:
        raise SlurmError("`sbatch` is not a command of this machine: the job array was not submitted. Without --submit, it is printed.")
    if completed.returncode != 0:
        raise SlurmError(f"`sbatch` refused the job array: {(completed.stderr or completed.stdout).strip()}")
    return completed.stdout.strip()
