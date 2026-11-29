import argparse

from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Machine Learning Lifecycle - Churn Prediction"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument("--load-data", action="store_true")
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--train", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--save", action="store_true")
    group.add_argument("--load", action="store_true")
    group.add_argument("--all", action="store_true")

    args = parser.parse_args()

    if args.all:
        print("\n===== MACHINE LEARNING LIFECYCLE =====")

        print("\n1. Loading Data")
        load_data()

        print("\n2. Preparing Data")
        x_train, x_test, y_train, y_test = prepare_data()

        print("\n3. Training Model")
        model = train_model(x_train, y_train)

        print("\n4. Saving Model")
        save_model(model)

        print("\n5. Loading Saved Model")
        model = load_model()

        print("\n6. Evaluating Model")
        evaluate_model(model, x_test, y_test)

        print("\n===== LIFECYCLE COMPLETED =====")

    elif args.load_data:
        load_data()

    elif args.prepare:
        prepare_data()

    elif args.train or args.save:
        x_train, x_test, y_train, y_test = prepare_data()
        model = train_model(x_train, y_train)
        save_model(model)

    elif args.evaluate:
        x_train, x_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, x_test, y_test)

    elif args.load:
        load_model()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
