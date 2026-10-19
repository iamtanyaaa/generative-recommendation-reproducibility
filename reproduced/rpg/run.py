"""Prepare native RPG inputs, train, or evaluate a selected checkpoint."""

from sidrec.experiments.native_amazon import parse_args, run

from .data import AmazonReviews2014
from .model import RPG
from .tokenizer import RPGTokenizer
from .trainer import Trainer


def main() -> None:
    """Delegate only local staging/reporting; native algorithm components stay separate."""
    args = parse_args()
    from .utils import get_config

    config = get_config("RPG", "AmazonReviews2014", str(args.config), None)
    if config.get("reproduction_profile") == "rpg_sentence_t5_beauty":
        from .inputs import verify_inputs

        verify_inputs(args.raw_dir)
    run(
        args,
        config,
        dataset_type=AmazonReviews2014,
        tokenizer_type=RPGTokenizer,
        model_type=RPG,
        trainer_type=Trainer,
    )


if __name__ == "__main__":
    main()
