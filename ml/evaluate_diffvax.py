"""Run the evaluate diffvax workflow."""

from ml.evaluate_dev_baselines import main as run


def main():
    run(variant="original")


if __name__ == "__main__":
    main()
