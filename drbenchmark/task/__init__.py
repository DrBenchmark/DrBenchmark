"""The tasks of the benchmark.

The script of a task, in its recipe, only states what is specific to it: it creates the
`Task` of its kind, which trains a model and says how to predict with it. A task says what does
not depend on the model; what a model of an architecture does for a task of each kind is in
`drbenchmark.model`: `drbenchmark.model.encoders` for BERT and the models that were built after it.

- `registry`: the tasks of the benchmark, and what is started for each of them
- `base`: what a task is
- `token_classification`: part-of-speech tagging and named-entity recognition
- `sequence_classification`: multi-class classification
- `multi_label_classification`: multi-label classification
- `multiple_choice`: the questions whose answers are chosen among the ones that they give
- `regression`: semantic textual similarity
"""
