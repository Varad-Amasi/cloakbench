"""Run the evaluate bounded quality workflow."""

from ml.evaluate_validation_quality import main as run


def main():
    run(bounded=True)


if __name__ == "__main__":
    main()
