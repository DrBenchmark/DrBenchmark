"""Training and evaluation of a model on tasks.

- `cli`: the command, `python -m drbenchmark.train.cli`
- `arguments`: the command line of the script of a task
- `run`: the name of a run, the files that it writes and what it is computed with
- `runs`: the runs that were computed, read from their results
- `trainer`: the steps that the kinds of tasks share
- `optimizers`: what updates the weights of a run that asks for another optimizer than the one of the library
- `display`: the lines that a run writes about itself, and the scores of its test set
- `progress`: what a run shows while it trains, one line for each epoch
- `distributed`: the training of a run on several GPUs

The package is also the function that trains, for a program: `from drbenchmark import train`,
then `train("cas-pos", "DrBERT-FS", epochs=2)`. See `drbenchmark.api.train`.
"""

import sys
import types


class _Package(types.ModuleType):
    """This package, which is called as the function that trains."""

    def __call__(self, task, model, seed=0, quiet=False, **options):
        from .. import api

        return api.train(task, model, seed, quiet, **options)


sys.modules[__name__].__class__ = _Package
