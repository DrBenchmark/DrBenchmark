"""Tests of the dependencies: the files that describe them, and what a command says when one of them is not installed.

The files are requirements.txt and constraints.txt. The message is the one of `drbenchmark.dependencies`:
a library is "not installed" for a test when `sys.modules` has None under its name. Python then refuses
to import it, as it does for a module that it does not find, and nothing is uninstalled.
"""

import ast
import os
import re
import subprocess
import sys
from importlib import metadata

import pytest
from packaging.requirements import Requirement

from helpers import ALL_RECIPES, PACKAGE, RECIPES, REPO, environ_of

from drbenchmark import dependencies
from drbenchmark.corpus import registry, sources


def read_requirements(name):
    """Requirements listed in a file, without its comments."""
    requirements = []
    for line in (REPO / name).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            requirements.append(Requirement(line))
    return requirements


def normalise(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_ids(requirement):
    return requirement.name


REQUIREMENTS = read_requirements("requirements.txt")
# Exact versions of a tested environment: {normalised name: requirement "name==version"}
TESTED = {normalise(requirement.name): requirement for requirement in read_requirements("constraints.txt")}


@pytest.mark.parametrize("requirement", REQUIREMENTS, ids=requirement_ids)
def test_requirement_has_an_upper_bound(requirement):
    """A new major release of a dependency is not installed before the tests pass with it."""
    assert any(specifier.operator in ("<", "<=", "==", "~=") for specifier in requirement.specifier), requirement


def test_library_that_the_package_asks_the_hub_with_has_a_lowest_version():
    """`drbenchmark.model.store` calls it for the copies of the models: the lowest version that it works with is tested, not only the one that the other libraries allow."""
    (requirement,) = [requirement for requirement in REQUIREMENTS if normalise(requirement.name) == "huggingface-hub"]
    assert [specifier.operator for specifier in requirement.specifier if specifier.operator == ">="] == [">="]


def test_constraints_are_exact_versions():
    for constraint in TESTED.values():
        (specifier,) = constraint.specifier
        assert specifier.operator == "==" and "*" not in specifier.version, constraint


@pytest.mark.parametrize("requirement", REQUIREMENTS, ids=requirement_ids)
def test_tested_version_is_allowed_by_the_requirements(requirement):
    """The two files can be used together: `pip install -r requirements.txt -c constraints.txt`."""
    assert normalise(requirement.name) in TESTED, f"{requirement.name} is missing from constraints.txt"
    constraint = TESTED[normalise(requirement.name)]
    (specifier,) = constraint.specifier
    assert requirement.specifier.contains(specifier.version), f"{constraint} is not allowed by {requirement}"


@pytest.mark.parametrize("requirement", REQUIREMENTS, ids=requirement_ids)
def test_installed_version_is_allowed_by_the_requirements(requirement):
    """The tests run in an environment that requirements.txt describes."""
    try:
        installed = metadata.version(requirement.name)
    except metadata.PackageNotFoundError:
        pytest.fail(f"{requirement.name} is not installed", pytrace=False)
    assert requirement.specifier.contains(installed, prereleases=True), (
        f"{requirement.name} {installed} is installed, but requirements.txt asks for {requirement.specifier}"
    )


# ---------------------------------------------------------------------------------------------
# A library that is not installed: what the commands say
# ---------------------------------------------------------------------------------------------

COMMANDS = ("corpus", "model", "train", "predict", "metrics", "tools")
# The module of a library of requirements.txt, when it is not the name that it is installed by
MODULES = {"scikit-learn": "sklearn"}


def message(library, python=None):
    return (
        f"The library `{library}` is not installed for the Python that runs this command: {python or sys.executable}\n"
        "The benchmark needs the libraries of requirements.txt:\n"
        "- when they are installed in an environment, activate it, then run the command again (`conda activate DrBenchmark` for the one of the README);\n"
        "- otherwise, install them with `pip install -r requirements.txt`."
    )


def not_found(name):
    """The error of Python for a module that is not found."""
    return ModuleNotFoundError(f"No module named '{name}'", name=name)


def without(libraries, program, *arguments, cwd=REPO, **variables):
    """Run a program of Python, with its arguments, by a Python in which the libraries are not installed.

    The program is the name of a module, which is run as `python -m` runs it, or the path of a script.
    """
    start = (
        "import runpy, sys\n"
        f"for library in {list(libraries)!r}:\n"
        "    sys.modules[library] = None\n"
        f"sys.argv = {[str(program), *(str(argument) for argument in arguments)]!r}\n"
        + (f"runpy.run_path({str(program)!r}, run_name='__main__')\n" if os.sep in str(program) else f"runpy.run_module({program!r}, run_name='__main__', alter_sys=True)\n")
    )
    return subprocess.run([sys.executable, "-c", start], cwd=cwd, env=environ_of(REPO, HF_HUB_OFFLINE="1", **variables), capture_output=True, text=True, timeout=300)


# ---------------------------------------------------------------------------------------------
# The message, and the errors that it is said for
# ---------------------------------------------------------------------------------------------

def test_message_has_the_library_the_python_and_what_to_do():
    assert dependencies.missing("datasets") == message("datasets")
    assert sys.executable in dependencies.missing("torch") and "`torch`" in dependencies.missing("torch")


def test_only_a_library_of_the_benchmark_is_said_to_be_not_installed():
    assert dependencies.library_of(not_found("datasets")) == "datasets"
    # The module of a library that is not found is the library that is not installed
    assert dependencies.library_of(not_found("transformers.models.modernbert")) == "transformers"
    # A module of the package, or of anyone's code, that is not found is an error of this code
    assert dependencies.library_of(not_found("drbenchmark.nothing")) is None
    assert dependencies.library_of(not_found("a_module_of_mine")) is None
    assert dependencies.library_of(ModuleNotFoundError("No module named")) is None
    # Another error, even of an import, is not a library that is not installed
    assert dependencies.library_of(ImportError("cannot import name 'x' from 'datasets'", name="datasets")) is None
    assert dependencies.library_of(ValueError("datasets")) is None


def third_party_imports(directory):
    """The modules that the files of a directory import, which are neither of Python nor of the package: {module: a file that imports it}."""
    found = {}
    for path in sorted(directory.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top not in sys.stdlib_module_names and top != "drbenchmark":
                    found.setdefault(top, str(path.relative_to(REPO)))
    return found


def test_training_is_loaded_without_a_warning_about_a_bound_of_the_requirements():
    """`transformers` loads `peft` with its Trainer, and the last versions of `peft` before 1.0 warn that 1.0 needs transformers 5.

    `requirements.txt` bounds the two libraries together: a run does not say it each time it trains.
    """
    code = "import warnings; warnings.simplefilter('default'); from drbenchmark.train import trainer; import peft"
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "Support for Transformers" not in completed.stderr and "peft" not in completed.stderr
    bounds = {requirement.name: str(requirement.specifier) for requirement in REQUIREMENTS}
    assert "<1" in bounds["peft"].split(",") and "<5" in bounds["transformers"].split(",")


def test_libraries_are_the_ones_that_the_package_and_requirements_have():
    """A library that the code imports, or that requirements.txt installs, is one whose absence is said."""
    imported = {**third_party_imports(ALL_RECIPES), **third_party_imports(PACKAGE)}
    assert imported and {"datasets", "transformers", "torch", "yaml"} <= set(imported)
    assert {module: path for module, path in imported.items() if module not in dependencies.LIBRARIES} == {}
    required = [requirement.name for requirement in REQUIREMENTS]
    assert len(required) > 10 and [name for name in required if MODULES.get(name, name) not in dependencies.LIBRARIES] == []
    assert set(dependencies.OF_A_RUN) <= set(dependencies.LIBRARIES) and list(dependencies.LIBRARIES) == sorted(dependencies.LIBRARIES, key=str.lower)


# ---------------------------------------------------------------------------------------------
# A command, a script, and the work that is not begun
# ---------------------------------------------------------------------------------------------

def test_command_stops_with_the_message():
    @dependencies.said
    def main(library=None):
        """The command."""
        if library is not None:
            raise not_found(library)
        return "done"

    assert main() == "done" and (main.__name__, main.__doc__) == ("main", "The command.")
    with pytest.raises(SystemExit) as stopped:
        main("seqeval")
    assert stopped.value.code == message("seqeval")
    with pytest.raises(SystemExit) as stopped:
        main(library="sklearn.metrics")
    assert stopped.value.code == message("sklearn")
    # Another module that is not found keeps its error
    with pytest.raises(ModuleNotFoundError, match="a_module_of_mine"):
        main("a_module_of_mine")


def test_work_is_not_begun_without_its_libraries(monkeypatch):
    assert dependencies.require() is None and dependencies.require("json", "os") is None
    monkeypatch.setitem(sys.modules, "seqeval", None)
    with pytest.raises(SystemExit) as stopped:
        dependencies.require("json", "seqeval", "a_library_that_nobody_has")
    assert stopped.value.code == message("seqeval")
    with pytest.raises(SystemExit) as stopped:
        dependencies.require("a_library_that_nobody_has")
    assert stopped.value.code == message("a_library_that_nobody_has")


@pytest.mark.parametrize("command", COMMANDS)
def test_command_is_loaded_without_any_library(command):
    """The module of a command imports no library: it starts with any Python, and says the first library that it needs."""
    program = (
        "import importlib, sys\n"
        "from drbenchmark import dependencies\n"
        "for library in dependencies.LIBRARIES:\n"
        "    sys.modules[library] = None\n"
        f"importlib.import_module('drbenchmark.{command}.cli')\n"
        "print('loaded')\n"
    )
    done = subprocess.run([sys.executable, "-c", program], cwd=REPO, env=environ_of(REPO), capture_output=True, text=True, timeout=300)
    assert (done.returncode, done.stdout, done.stderr) == (0, "loaded\n", "")


@pytest.mark.parametrize("command", COMMANDS)
def test_command_is_started_by_a_function_that_says_the_library(command):
    """`said` keeps the function that it calls: each of the commands of the package has it."""
    import importlib

    main = importlib.import_module(f"drbenchmark.{command}.cli").main
    assert callable(getattr(main, "__wrapped__", None)) and main.__module__ == f"drbenchmark.{command}.cli"
    assert main.__wrapped__.__name__ == "main"


def test_script_says_the_library_at_its_end(tmp_path):
    """The script of a task imports the libraries before it trains: the one that is not installed is the last thing that it says."""
    script = tmp_path / "script.py"
    script.write_text(
        "import sys\n"
        "from drbenchmark import dependencies\n"
        "dependencies.say_at_the_end()\n"
        "print('begun')\n"
        "import importlib\n"
        "importlib.import_module(sys.argv[1])\n"
        "print('not said')\n"
    )
    done = without(["seqeval"], script, "seqeval")
    assert (done.returncode, done.stdout, done.stderr) == (1, "begun\n", message("seqeval") + "\n")
    # Another error ends the script as Python ends it: with its traceback
    done = without(["seqeval"], script, "a_module_of_mine")
    assert done.returncode == 1 and done.stdout == "begun\n"
    assert done.stderr.startswith("Traceback") and done.stderr.rstrip().endswith("ModuleNotFoundError: No module named 'a_module_of_mine'")
    assert "is not installed" not in done.stderr


# ---------------------------------------------------------------------------------------------
# The commands of the package
# ---------------------------------------------------------------------------------------------

def test_download_of_a_corpus_says_the_library_and_not_its_source(monkeypatch, tmp_path, capsys):
    """`download` said that the corpus could not be read from its source, whatever stopped it: a library is not what the source did."""
    from helpers import use_stores

    from drbenchmark.corpus import cli

    use_stores(monkeypatch, tmp_path)
    monkeypatch.setattr(sources, "download", lambda url, target, token=False: pytest.fail(f"{url} is downloaded before the library is looked for"))
    monkeypatch.setitem(sys.modules, "datasets", None)
    # A corpus of the HuggingFace Hub, and one that is read where its authors distribute it: its files are not downloaded first
    for corpus in ("FrenchMedMCQA", next(corpus.name for corpus in registry.CORPORA.values() if getattr(corpus.source, "kind", None) == "web")):
        monkeypatch.setattr(sys, "argv", ["corpus", "download", corpus])
        with pytest.raises(SystemExit) as stopped:
            cli.main()
        assert stopped.value.code == message("datasets")
    assert os.listdir(tmp_path / "corpora") == [] if (tmp_path / "corpora").is_dir() else True
    # What the source itself says is still said of the source
    monkeypatch.delitem(sys.modules, "datasets")
    hub = registry.CORPORA["frenchmedmcqa"].source
    monkeypatch.setattr(type(hub), "fetch", lambda self, subset: (_ for _ in ()).throw(not_found("a_module_of_the_dataset")))
    monkeypatch.setattr(sys, "argv", ["corpus", "download", "FrenchMedMCQA"])
    from drbenchmark.corpus import store
    with pytest.raises(store.CorpusError, match="The corpus FrenchMedMCQA cannot be read from its source: No module named 'a_module_of_the_dataset'"):
        cli.main()


def test_download_of_a_model_says_the_library(monkeypatch, tmp_path):
    from helpers import use_stores

    from drbenchmark.model import cli

    use_stores(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr(sys, "argv", ["model", "download", "someone/a-model"])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == message("huggingface_hub")


def test_training_stops_before_its_first_run(tmp_path):
    """Every run would fail in the same way: the command says the library once, and starts no run."""
    options = ["--tasks", "cas-pos", "cas-cls", "--models", "someone/a-model", "another/model", "--nb-run", "2"]
    for libraries, said in ((["torch"], "torch"), (["transformers", "datasets"], "transformers"), (["datasets"], "datasets")):
        done = without(libraries, "drbenchmark.train.cli", *options, RUNS_DIR=tmp_path / "runs", MODELS_DIR=tmp_path / "models", LOGS_DIR=tmp_path / "logs")
        assert (done.returncode, done.stdout, done.stderr) == (1, "", message(said) + "\n")
    assert not (tmp_path / "runs").exists() and not (tmp_path / "models").exists()
    # A job array is written without them: its jobs are the ones that train
    done = without(["torch", "transformers", "datasets"], "drbenchmark.train.cli", *options, "--slurm", "default", RUNS_DIR=tmp_path / "runs")
    assert done.returncode == 0 and "#SBATCH --array=0-7" in done.stdout, done.stderr


def test_script_of_a_task_says_the_library(tmp_path):
    """A script that is started without the command, by its launcher or by hand, ends with the message and not with a traceback."""
    script = RECIPES / "cas" / "scripts" / "pos.py"
    done = without(["transformers"], script, "--config", RECIPES / "cas" / "yaml" / "pos.yaml", "--run_dir", tmp_path / "runs", "--output_dir", tmp_path / "models",
                   "--data_dir", tmp_path / "corpora", "--model_name", "someone/a-model")
    assert (done.returncode, done.stderr) == (1, message("transformers") + "\n")
    assert not (tmp_path / "runs").exists()


def test_scores_of_a_file_say_the_library(tmp_path):
    (tmp_path / "words.conll").write_text("Le DET\n\n")
    scored = ("drbenchmark.metrics.cli", "--task", "cas-pos", "--predictions", tmp_path / "words.conll", "--references", tmp_path / "words.conll")
    done = without(["seqeval"], *scored)
    assert (done.returncode, done.stdout, done.stderr) == (1, "", message("seqeval") + "\n")
    # No model is needed to score a file: a task is read without the library that loads the models, which may not be installed
    done = without(["transformers"], *scored)
    assert done.returncode == 0 and done.stdout.startswith(f"1 examples of {tmp_path / 'words.conll'}\n")


def test_tool_says_the_library(tmp_path):
    """A tool imports its libraries when it is loaded, which the command of the tools does."""
    done = without(["seaborn"], "drbenchmark.tools.cli", "count-classes-of-datasets", cwd=tmp_path)
    assert (done.returncode, done.stdout, done.stderr) == (1, "", message("seaborn") + "\n")
