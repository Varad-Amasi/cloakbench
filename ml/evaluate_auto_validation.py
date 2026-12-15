"""Run the evaluate auto validation workflow."""

from ml.evaluate_validation_full import main as run


def main():
    run(variant="automatic")


if __name__ == "__main__":
    main()
