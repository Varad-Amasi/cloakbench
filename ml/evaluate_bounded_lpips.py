"""Run the evaluate bounded lpips workflow."""

from ml.evaluate_validation_lpips import main as run


def main():
    run(bounded=True)


if __name__ == "__main__":
    main()
