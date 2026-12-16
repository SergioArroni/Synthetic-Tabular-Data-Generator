import argparse
import os
import time
import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from Hefesto.preprocess import PrepExe
from Hefesto.models.diffusion.diffusion import DiffusionModel
from Hefesto.train_test import Test
from Hefesto.train_test import Train
from Hefesto.preprocess.load_data import do_data_loader, read_data
from Hefesto.utils.utils import load_model, save_model

# Best model from the thesis (trained on 20000 rows), tracked in the repository.
DEFAULT_MODEL_PATH = (
    "./all_results/synthetic/final_results_20000_final/"
    "model_DiffusionModel_1719511544.8437448.pt"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train or load the diffusion model and evaluate the synthetic data."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train a new model instead of loading --model-path.",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Checkpoint to load when --train is not given.",
    )
    # 45 epochs is what the thesis model (20000 rows) was trained with.
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument(
        "--n-trials",
        type=int,
        default=100,
        help="Optuna trials per utility (TSTR/TRTS/...) evaluation.",
    )
    parser.add_argument(
        "--no-prep",
        action="store_true",
        help="Skip regenerating the train/test/val split.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seed = 42
    load = not args.train
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    prep = not args.no_prep
    hard_prep = False

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    bach_size = 256
    prep_exe = None
    if prep:
        prep_exe = PrepExe(
            device=device,
            seed=seed,
            cant_train=20000,
            cant_test=20000,
            cant_val=20000,
            hard_prep=hard_prep,
        )
        prep_exe.prep_exe()

    df_test = read_data("data/cardio/split/cardio_test.csv")
    df_train = read_data("data/cardio/split/cardio_train.csv")
    df_val = read_data("data/cardio/split/cardio_val.csv")
    columnas = df_test.columns

    train_loader: DataLoader = do_data_loader(df_train, bach_size, columnas, seed=seed)
    test_loader: DataLoader = do_data_loader(df_test, bach_size, columnas, seed=seed)
    val_loader: DataLoader = do_data_loader(df_val, bach_size, columnas, seed=seed)

    epochs = args.epochs
    T = 300
    # betas = torch.linspace(0.1, 0.9, T)
    # Crear una secuencia de betas donde el incremento no es lineal
    initial_beta = 0.1
    final_beta = 0.9

    # Usar una función exponencial para suavizar la introducción del ruido
    exponential_growth = torch.logspace(
        torch.log10(torch.tensor(initial_beta)),
        torch.log10(torch.tensor(final_beta)),
        steps=T,
    )

    betas = exponential_growth
    input_dim = train_loader.dataset.features.shape[1]
    hidden_dim = 128
    timestamp = time.time()
    alpha = 0.5

    model = DiffusionModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        T=T,
        dropout=0.7,
        device=device,
        alpha=alpha,
        seed=seed,
        betas=betas,
    )

    if load:
        model = load_model(args.model_path, model)
    else:
        train = Train(model=model, device=device, timestamp=timestamp, epochs=epochs)

        train.train_model(train_loader, val_loader)

        model = train.model

        os.makedirs("./save_models", exist_ok=True)
        save_model(f"./save_models/model_{model}_{timestamp}.pt", model)

    test = Test(
        model=model,
        test_loader=test_loader,
        val_loader=val_loader,
        device=device,
        preprocess=prep_exe,
        seed=seed,
        hard_prep=hard_prep,
        n_trials=args.n_trials,
    )
    test.evaluate_model()


if __name__ == "__main__":
    main()
