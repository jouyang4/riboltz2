import importlib
import os

STRUCTURES_DIR = "structures"
LOCAL_ROOT = os.path.join("riboltz2_out", "runs")
DRIVE_OUTPUT_BASE = os.path.join("riboltz2_out", "checkpoints")
BOLTZ_CACHE = "~/.boltz"
MSA_SERVER_URL = "https://api.colabfold.com"
RESUME = True
OVERWRITE_EXISTING = False
TRUST_LOCAL_OUTPUTS = False
RETRY_FAILED = True
STOP_ON_CONDITION_FAILURE = False
STOP_ON_SEED_FAILURE = False
CHECKPOINT_SCHEMA_VERSION = 1
RUN_IDS = None
TARGET_TRIPLETS = []
SEEDS_10 = [42, 123, 456, 789, 1024, 2048, 3333, 5555, 7777, 9999]
SEEDS_20 = SEEDS_10 + [1111, 2222, 4444, 6666, 8888, 10101, 12121, 14141, 16161, 18181]
ENGINE_MODULES = ("config", "structure", "carve", "clamp", "constraints", "boltz_io", "iterate", "jobs", "predict")
CONFIG_KEYS = ("STRUCTURES_DIR", "LOCAL_ROOT", "DRIVE_OUTPUT_BASE", "BOLTZ_CACHE", "MSA_SERVER_URL", "RESUME", "OVERWRITE_EXISTING", "TRUST_LOCAL_OUTPUTS", "RETRY_FAILED", "STOP_ON_CONDITION_FAILURE", "STOP_ON_SEED_FAILURE", "RUN_IDS", "TARGET_TRIPLETS")

__all__ = list(CONFIG_KEYS) + ["CHECKPOINT_SCHEMA_VERSION", "SEEDS_10", "SEEDS_20", "ENGINE_MODULES", "CONFIG_KEYS", "configure", "current_config"]


def configure(**values):
    unknown = sorted(set(values) - set(CONFIG_KEYS))
    if unknown:
        raise KeyError("error=unknown_config_key keys=%s" % ",".join(unknown))
    for name in ENGINE_MODULES:
        module = importlib.import_module("riboltz2." + name)
        for key, value in values.items():
            setattr(module, key, value)
    return current_config()


def current_config():
    module = importlib.import_module("riboltz2.config")
    return {key: getattr(module, key) for key in CONFIG_KEYS}
