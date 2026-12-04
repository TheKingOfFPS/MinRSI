"""This value namespaces training RNG only. Evaluation scopes stay frozen."""
from rsi_common import digest

TRAINING_SEED = 20261125


def course_seed(generation):
    return int(digest([TRAINING_SEED, "course", generation])[:16], 16)


def training_group_seed(generation, step, question_id):
    return int(digest([TRAINING_SEED, generation, step, "train", question_id])[:8], 16)
