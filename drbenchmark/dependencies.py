"""What a command says when a library that the benchmark needs is not installed.

The commands of the package need the libraries of `requirements.txt`. They are often installed
in an environment, the one that `conda activate DrBenchmark` activates: in a terminal where it
is not activated, `python` is another Python, which does not have them. A command then stopped
on the first library that it imports, with an error of Python, or with a message about something
else, as a corpus that cannot be read from its source.

Such a command now stops with one message, `missing`: the library, the Python that runs the
command, and what to do. Only the libraries that the package imports are spoken of in this way:
another module that is not found is an error of the code, which keeps its traceback.
"""

import functools
import importlib.util
import sys

# The modules of the libraries that the package, the recipes and the libraries of requirements.txt import
LIBRARIES = (
    "accelerate", "aiohttp", "datasets", "dill", "huggingface_hub", "jinja2", "matplotlib", "numpy", "openpyxl", "packaging", "pandas", "peft", "pyarrow", "requests",
    "sacremoses", "scipy", "seaborn", "sentencepiece", "seqeval", "sklearn", "tensorboardX", "tokenizers", "torch", "tqdm", "transformers", "yaml",
)
# The libraries without which no run can be computed: the ones that the command which trains looks for before it starts the runs
OF_A_RUN = ("torch", "transformers", "datasets")


def library_of(error):
    """The library that an error says is not installed: None for another error, and for a module that is not a library of the benchmark."""
    if not isinstance(error, ModuleNotFoundError):
        return None
    name = (error.name or "").split(".")[0]
    return name if name in LIBRARIES else None


def missing(library):
    """What to say of a library that is not installed for the Python that runs the command."""
    return (
        f"The library `{library}` is not installed for the Python that runs this command: {sys.executable}\n"
        "The benchmark needs the libraries of requirements.txt:\n"
        "- when they are installed in an environment, activate it, then run the command again (`conda activate DrBenchmark` for the one of the README);\n"
        "- otherwise, install them with `pip install -r requirements.txt`."
    )


def said(main):
    """The function of a command, which stops with `missing` when a library is not installed, instead of an error of Python."""
    @functools.wraps(main)
    def checked(*args, **kwargs):
        try:
            return main(*args, **kwargs)
        except ModuleNotFoundError as error:
            library = library_of(error)
            if library is None:
                raise
            sys.exit(missing(library))
    return checked


def say_at_the_end():
    """For a script that imports the libraries before it has a function to call: an error that nothing caught ends it with `missing`.

    The script of a task imports the libraries that train at its beginning. Python gives an
    error that ends a program to `sys.excepthook`, which prints its traceback: the one of a
    library that is not installed is said as `missing` says it. The script ends with the
    status 1, as for any error.
    """
    previous = sys.excepthook

    def hook(kind, error, traceback):
        library = library_of(error)
        if library is None:
            previous(kind, error, traceback)
        else:
            print(missing(library), file=sys.stderr)

    sys.excepthook = hook


def require(*libraries):
    """Stop with `missing` when one of the libraries is not installed: before work whose every part would fail for it."""
    for library in libraries:
        if importlib.util.find_spec(library) is None:
            sys.exit(missing(library))
