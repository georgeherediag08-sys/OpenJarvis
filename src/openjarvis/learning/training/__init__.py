"""Training data extraction and fine-tuning pipelines for trace-driven learning."""

from openjarvis.learning.training.data import TrainingDataMiner

__all__ = [
    "HAS_TORCH",
    "LoRATrainer",
    "LoRATrainingConfig",
    "TrainingDataMiner",
]


def __getattr__(name: str):
    if name in {"HAS_TORCH", "LoRATrainer", "LoRATrainingConfig"}:
        from openjarvis.learning.training import lora

        return getattr(lora, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
