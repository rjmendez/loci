"""Error type for the ARTEX distillation export."""


class ArtexDistillError(ValueError):
    """Bad input, bad config, a failed extract, a broken accounting invariant or a gate self-check
    failure. The CLI maps it to exit code 2."""
