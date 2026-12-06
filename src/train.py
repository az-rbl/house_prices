"""Train and tune a Keras binary classifier with Optuna, MLflow, and DagsHub."""

import argparse
import json
from pathlib import Path

import dagshub
import keras
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight


class OptunaPruningCallback(keras.callbacks.Callback):
    """Report a monitored validation metric to Optuna and prune unpromising trials."""

    def __init__(self, trial: optuna.Trial, monitor: str = "val_roc_auc") -> None:
        super().__init__()
        self.trial = trial
        self.monitor = monitor

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        score = logs.get(self.monitor)
        if score is None:
            return
        self.trial.report(float(score), step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"Trial pruned at epoch {epoch} ({self.monitor}={score:.4f})")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Tune and train a binary NN classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory with preprocessed .npy files.")
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="Directory to save the best model.")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials.")
    parser.add_argument("--epochs", type=int, default=30, help="Max epochs per Optuna trial.")
    parser.add_argument("--final-epochs", type=int, default=50, help="Max epochs for final model training.")
    parser.add_argument("--experiment-name", type=str, default="house-purchase-binary-nn", help="MLflow experiment name.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--local-mlflow", action="store_true", help="Log to local ./mlruns instead of DagsHub.")
    return parser.parse_args()


def load_splits(data_dir: Path) -> tuple[np.ndarray, ...]:
    """Load preprocessed train/val/test NumPy arrays."""
    return (
        np.load(data_dir / "X_train.npy"),
        np.load(data_dir / "X_val.npy"),
        np.load(data_dir / "X_test.npy"),
        np.load(data_dir / "y_train.npy"),
        np.load(data_dir / "y_val.npy"),
        np.load(data_dir / "y_test.npy"),
    )


def get_balanced_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights for binary targets."""
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train.astype(int))
    return {int(c): float(w) for c, w in zip(classes, weights)}


def build_model(params: dict, input_dim: int) -> keras.Model:
    """Construct and compile a Keras MLP binary classifier from hyperparameters."""
    l2_reg = keras.regularizers.l2(params["l2_reg"])
    layers: list[keras.layers.Layer] = [keras.Input(shape=(input_dim,))]

    for i in range(params["n_layers"]):
        layers.append(
            keras.layers.Dense(
                units=params[f"units_l{i}"],
                activation=None if params["use_batchnorm"] else params["activation"],
                kernel_regularizer=l2_reg,
            )
        )
        if params["use_batchnorm"]:
            layers.append(keras.layers.BatchNormalization())
            layers.append(keras.layers.Activation(params["activation"]))
        if params["dropout_rate"] > 0.0:
            layers.append(keras.layers.Dropout(params["dropout_rate"]))

    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    model = keras.Sequential(layers)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=params["learning_rate"]),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
            keras.metrics.BinaryAccuracy(name="accuracy"),
        ],
    )
    return model


def sample_hyperparams(trial: optuna.Trial) -> dict:
    """Sample hyperparameters for a single Optuna trial."""
    n_layers = trial.suggest_int("n_layers", 1, 4)
    params = {
        "n_layers": n_layers,
        "activation": trial.suggest_categorical("activation", ["relu", "gelu", "swish"]),
        "use_batchnorm": trial.suggest_categorical("use_batchnorm", [True, False]),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.1),
        "l2_reg": trial.suggest_float("l2_reg", 1e-6, 1e-2, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "use_class_weight": trial.suggest_categorical("use_class_weight", [True, False]),
    }
    for i in range(n_layers):
        params[f"units_l{i}"] = trial.suggest_int(f"units_l{i}", 32, 256, step=32)
    return params


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold that maximizes F1 score on validation predictions."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    denom = precisions[:-1] + recalls[:-1]
    f1_scores = np.where(denom > 0, 2 * precisions[:-1] * recalls[:-1] / denom, 0.0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def save_diagnostic_plots(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    """Generate and save confusion matrix and ROC/PR curve plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["No Purchase (0)", "Purchase (1)"]).plot(ax=ax, cmap="Blues")
    ax.set_title("Test Confusion Matrix")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    paths.append(cm_path)

    # ROC & PR Curves
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(y_true, y_prob):.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Test ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(rec, prec, label=f"PR-AUC = {average_precision_score(y_true, y_prob):.4f}")
    axes[1].set_title("Test Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.tight_layout()
    curves_path = output_dir / "roc_pr_curves.png"
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)
    paths.append(curves_path)

    return paths


def main() -> None:
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    if not args.local_mlflow:
        dagshub.init(repo_owner="az-rbl", repo_name="house_prices", mlflow=True)
    mlflow.set_experiment(args.experiment_name)

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits(args.data_dir)
    balanced_weights = get_balanced_class_weights(y_train)
    input_dim = X_train.shape[1]

    with mlflow.start_run(run_name="optuna_study") as parent_run:
        mlflow.log_params({
            "n_trials": args.n_trials,
            "trial_epochs": args.epochs,
            "final_epochs": args.final_epochs,
            "seed": args.seed,
            "input_dim": input_dim,
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
        })

        def objective(trial: optuna.Trial) -> float:
            keras.backend.clear_session()
            params = sample_hyperparams(trial)
            class_weight = balanced_weights if params["use_class_weight"] else None

            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                model = build_model(params, input_dim)
                callbacks = [
                    keras.callbacks.EarlyStopping(
                        monitor="val_roc_auc", mode="max", patience=5, restore_best_weights=True
                    ),
                    OptunaPruningCallback(trial, monitor="val_roc_auc"),
                ]
                try:
                    history = model.fit(
                        X_train,
                        y_train,
                        validation_data=(X_val, y_val),
                        epochs=args.epochs,
                        batch_size=params["batch_size"],
                        class_weight=class_weight,
                        callbacks=callbacks,
                        verbose=0,
                    )
                except optuna.TrialPruned:
                    mlflow.set_tag("status", "pruned")
                    raise

                best_epoch = int(np.argmax(history.history["val_roc_auc"]))
                best_val_roc_auc = float(history.history["val_roc_auc"][best_epoch])
                mlflow.log_metrics({
                    "val_roc_auc": best_val_roc_auc,
                    "val_pr_auc": float(history.history["val_pr_auc"][best_epoch]),
                    "val_loss": float(history.history["val_loss"][best_epoch]),
                    "val_accuracy": float(history.history["val_accuracy"][best_epoch]),
                    "best_epoch": best_epoch + 1,
                })
                mlflow.set_tag("status", "completed")
                return best_val_roc_auc

        sampler = optuna.samplers.TPESampler(seed=args.seed)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
        study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
        study.optimize(objective, n_trials=args.n_trials)

        best_params = study.best_params
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_val_roc_auc", float(study.best_value))

        # Train final model with best hyperparameters
        keras.backend.clear_session()
        keras.utils.set_random_seed(args.seed)
        final_model = build_model(best_params, input_dim)
        final_class_weight = balanced_weights if best_params["use_class_weight"] else None
        final_callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_roc_auc", mode="max", patience=8, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_roc_auc", mode="max", factor=0.5, patience=3, min_lr=1e-6
            ),
        ]
        final_model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=args.final_epochs,
            batch_size=best_params["batch_size"],
            class_weight=final_class_weight,
            callbacks=final_callbacks,
            verbose=1,
        )

        # Tune decision threshold on validation set, then evaluate on test set
        val_probs = final_model.predict(X_val, batch_size=256, verbose=0).ravel()
        optimal_threshold = find_optimal_threshold(y_val, val_probs)

        test_probs = final_model.predict(X_test, batch_size=256, verbose=0).ravel()
        test_preds = (test_probs >= optimal_threshold).astype(int)
        test_eval = final_model.evaluate(X_test, y_test, batch_size=256, verbose=0, return_dict=True)

        test_metrics = {
            "test_loss": float(test_eval["loss"]),
            "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
            "test_pr_auc": float(average_precision_score(y_test, test_probs)),
            "test_accuracy": float(accuracy_score(y_test, test_preds)),
            "test_precision": float(precision_score(y_test, test_preds, zero_division=0)),
            "test_recall": float(recall_score(y_test, test_preds, zero_division=0)),
            "test_f1": float(f1_score(y_test, test_preds, zero_division=0)),
            "optimal_threshold": optimal_threshold,
        }
        mlflow.log_metrics(test_metrics)

        args.model_dir.mkdir(parents=True, exist_ok=True)
        model_path = args.model_dir / "best_model.keras"
        final_model.save(model_path)
        mlflow.log_artifact(str(model_path), artifact_path="model")

        best_params_path = args.model_dir / "best_params.json"
        with open(best_params_path, "w", encoding="utf-8") as f:
            json.dump({"best_params": best_params, "test_metrics": test_metrics}, f, indent=2)
        mlflow.log_artifact(str(best_params_path), artifact_path="metadata")

        for plot_path in save_diagnostic_plots(y_test, test_probs, test_preds, args.model_dir / "plots"):
            mlflow.log_artifact(str(plot_path), artifact_path="plots")

        print(f"\nMLflow Parent Run ID: {parent_run.info.run_id}")
        print("Best Hyperparameters:", json.dumps(best_params, indent=2))
        print("Test Metrics:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
