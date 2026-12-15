"""Optional seeding of Python's random module (correction F20; added, not in the original).

The scraper and the corpus miner draw random samples without a seed, so two runs select different reviews.
Setting CORPUS_ANALYSIS_SEED=<integer> makes a run repeatable. Without it nothing is seeded, exactly as before.
"""
import os
import random


def seed_from_env():
    """Seed `random` from CORPUS_ANALYSIS_SEED if it is set; return the seed used, or None."""
    value = os.environ.get("CORPUS_ANALYSIS_SEED", "").strip()
    if not value:
        return None
    random.seed(int(value))
    return int(value)
