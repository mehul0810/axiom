"""Single shared offline MLX loader and memory-release helper."""

import gc
import os

REPETITION_CONTEXT_SIZE = 20


def configure_offline_env():
    """Set offline and telemetry flags before importing Hugging Face or MLX-LM."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def make_mlx_backend(model_path, device="gpu"):
    """Return (load_backend, release_backend) closures for one local MLX model."""
    configure_offline_env()
    import mlx.core as mx

    # Select device before importing mlx_lm so CPU mode does not touch Metal stream defaults.
    mx.set_default_device(getattr(mx, device))
    from mlx_lm import load, stream_generate

    def load_backend():
        model, tokenizer = load(
            str(model_path),
            lazy=False,
            trust_remote_code=False,
            tokenizer_config={"trust_remote_code": False, "local_files_only": True},
        )
        mx.eval(model.parameters())
        return model, tokenizer

    def release_backend():
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    return load_backend, release_backend, stream_generate


def make_repetition_processors(penalty=1.08):
    """Build MLX-LM logits processors to prevent greedy repetition loops."""
    if not penalty or penalty <= 1.0:
        return None
    from mlx_lm.sample_utils import make_logits_processors
    return make_logits_processors(
        repetition_penalty=float(penalty), repetition_context_size=REPETITION_CONTEXT_SIZE,
    )
