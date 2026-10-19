"""Prepare native DIFF_GRM inputs, train, or evaluate a selected checkpoint."""

from sidrec.experiments.native_amazon import parse_args, run

from .data import AmazonReviews2014
from .model import DIFF_GRM
from .tokenizer import DIFF_GRMTokenizer
from .trainer import DIFF_GRMTrainer


def main() -> None:
    """Delegate only local staging/reporting; native algorithm components stay separate."""
    args = parse_args()
    from .utils import get_config

    config = get_config("DIFF_GRM", "AmazonReviews2014", str(args.config), None)
    run(
        args,
        config,
        dataset_type=AmazonReviews2014,
        tokenizer_type=DIFF_GRMTokenizer,
        model_type=DIFF_GRM,
        trainer_type=DIFF_GRMTrainer,
    )


if __name__ == "__main__":
    main()
