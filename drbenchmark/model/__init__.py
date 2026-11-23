"""The models that are evaluated.

- `cli`: the command, `python -m drbenchmark.model.cli`
- `store`: the models of `models.yaml` and their short names, their copies in `models/pretrained/`, and how a model is found
- `fine_tuned`: the models that the runs kept in `models/fine_tuned/`, which can be removed and published
- `methods`: what a run does with its model, which is the one entry of the runs: the methods of each architecture
- `encoders`: what an encoder does for each kind of task, with its fine-tuning
"""
