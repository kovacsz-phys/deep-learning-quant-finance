"""Train and visualize a neural-network Black-Scholes approximation."""

from quant_finance.training import train_black_scholes_model
from quant_finance.evaluation import evaluate_black_scholes_model
from quant_finance.visualization import plot_black_scholes_diagnostics


def main():
    print("===== TRAINING BLACK-SCHOLES NEURAL NETWORK =====")

    model, scaler, history, X_test, y_test = train_black_scholes_model(
        n_samples=100_000,
        seed=42,
        epochs=200,
        batch_size=512,
        patience=15,
    )

    print("\n===== FINANCIAL EVALUATION =====")

    metrics = evaluate_black_scholes_model(
        model,
        scaler,
        X_test,
        y_test,
    )

    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\n===== GENERATING DIAGNOSTIC FIGURES =====")

    results = plot_black_scholes_diagnostics(
        model=model,
        scaler=scaler,
        history=history,
        X_test=X_test,
        y_test=y_test,
        output_dir="reports/figures",
    )

    for name, value in results.items():
        print(f"{name}: {value}")

    print("\nVisualization completed.")


if __name__ == "__main__":
    main()
