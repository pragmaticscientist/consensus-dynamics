"""Owner-authorized disjoint ten-seed Gemma V2 baseline cohort."""
from dataclasses import dataclass
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS
CAMPAIGN_DESIGN = "gemma4_v2_baseline_seeds11to20_v1"
MODEL_KEY = "gemma4-31b"
SUPPORTS = (5, 4, 3, 2, 1)
REPLICATE_INDICES = tuple(range(11, 21))
SEED_SOURCE = "sha256(gemma4-v2-baseline-seeds11to20-v1:<replicate>), first 8 bytes big-endian, masked to 63 bits"
SEEDS = (3786888153832895369, 1083776161221975802, 4343440519933281529, 977528644968803421, 8387096205799859433, 1026494810883914431, 6115130823820535989, 8083987151293809634, 876671041778135919, 8141641260273467859)

@dataclass(frozen=True)
class Task:
    initial_correct_support: int
    replicate: int
    seed: int

def tasks():
    if len(set(SEEDS)) != 10 or set(SEEDS) & set(OPEN_WEIGHT_COMPARISON_SEEDS):
        raise ValueError("additional baseline seeds must be distinct and disjoint")
    return tuple(Task(s, r, seed) for s in SUPPORTS for r, seed in zip(REPLICATE_INDICES, SEEDS))
