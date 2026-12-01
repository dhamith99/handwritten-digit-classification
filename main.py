from src.data_loader import load_data, split_data
from src.train_model import train_model, save_model
from src.evaluate_model import (
    evaluate_model,
    save_confusion_matrix
)


def main():
    print("Handwritten Digit Classification")
    print("-" * 40)

    # Step 1: Load the dataset
    X, y = load_data()

    print(f"Total samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")

    # Step 2: Split the dataset
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Step 3: Train the model
    model = train_model(X_train, y_train)
    print("Model trained successfully.")

    # Step 4: Evaluate the model
    metrics = evaluate_model(model, X_test, y_test)

    print("\nModel Evaluation Results")
    print("-" * 40)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f} ({value:.2%})")

    # Step 5: Save the model
    model_path = save_model(model)

    print(f"\nModel saved to: {model_path}")

    # Step 6: Generate confusion matrix
    matrix_path = save_confusion_matrix(
        model, X_test, y_test
    )

    print(f"Confusion matrix saved to: {matrix_path}")
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()