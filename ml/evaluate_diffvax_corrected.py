"""Run the evaluate diffvax corrected workflow."""

from ml.evaluate_dev_baselines import main as run


def main():
    run(variant="corrected")


if __name__ == "__main__":
    main()
