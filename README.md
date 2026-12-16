# Synthetic Tabular Data Generator Based on Diffusion Models

## Description

This repository contains the code and data used for a research project by Sergio Arroni. The goal of the project is to create a synthetic tabular data generator using diffusion models. Different datasets can be found in `./all_results/synthetic` within their respective folders.

## Repository Structure

- `data/`: Contains the data used in the project, divided into subfolders by type.
- `img/`: Images used for training and analysis.
- `prep/`: Data preprocessing scripts.
- `all_results/`: Results obtained during project development.
- `final_results_tmp/`: Temporary results of the model.
- `doc/`: Research work and resources used.
- `main.py`: Main script of the project.
- `requirements.txt`: List of dependencies needed to run the project.
- `requirements-lock.txt`: Exact versions the code was last tested with.
- `.gitignore`: Files and folders ignored by git.

## Installation

Tested with Python 3.14 (Windows on CPU, Linux on CPU and CUDA). A CUDA GPU is optional: the code falls back to CPU automatically.

1. **Clone the repository**:

   ```bash
   git clone https://github.com/SergioArroni/Synthetic-Tabular-Data-Generator.git
   cd Synthetic-Tabular-Data-Generator
   ```

2. **Create and activate a virtual environment**:

   ```bash
   py -3.14 -m venv .venv   # or: python3.14 -m venv .venv
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate
   ```

3. **(Optional) Install PyTorch with CUDA support** before the rest of the dependencies,
   using the command that the [PyTorch selector](https://pytorch.org/get-started/locally/)
   gives for your OS and CUDA version.

4. **Install the dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

   `requirements.txt` lists the direct dependencies with minimum versions. To reproduce the exact
   environment the code was last tested with (Python 3.14, CPU, December 2026), use
   `pip install -r requirements-lock.txt` instead.

## Usage

Run every command from the repository root.

1. **(Optional) Exploratory preprocessing** (data report, feature selection and SHAP analysis,
   written to `prep/`):

   ```bash
   python -m prep.prep
   ```

2. **Evaluate the pre-trained model** (default). It loads the thesis checkpoint
   `all_results/synthetic/final_results_20000_final/model_DiffusionModel_1719511544.8437448.pt`,
   generates synthetic data and writes the quality, privacy and utility results to `final_results_tmp/`:

   ```bash
   python main.py
   ```

3. **Train a new model** (saved to `save_models/`, loss curve to `img/train/`):

   ```bash
   python main.py --train --epochs 45
   ```

Useful options (`python main.py --help`):

| Option | Default | Description |
| --- | --- | --- |
| `--train` | off | Train a new model instead of loading a checkpoint. |
| `--model-path PATH` | thesis checkpoint | Checkpoint to load when not training. |
| `--epochs N` | 45 | Training epochs. 45 is what the thesis model (20,000 rows) used; the thesis used more epochs for smaller training sets. |
| `--n-trials N` | 100 | Optuna trials for each utility test (TTS, TTSR, TSTR, TRTS). Lower it (e.g. 5) for a quick run; 100 takes hours on CPU. |
| `--no-prep` | off | Reuse the existing `data/cardio/split/` files instead of regenerating them. |

> Note: a run overwrites the files in `final_results_tmp/` and `data/cardio/split/`.
> The reference results of the thesis are kept untouched in `all_results/`.

## Explanation of Main Components

### `main.py`

The main script initializes seeds, preprocesses data if required, loads data, sets up and trains a diffusion model, and evaluates the model.

- **Command-line options**: `--no-prep` skips data preprocessing, `--train` trains a new model instead of loading a pre-trained one (see [Usage](#usage)).
- **Training and Evaluation**: Uses PyTorch for training; model hyperparameters (batch size, `T`, betas, hidden size...) are set in `main.py`.

### `Hefesto/train_test/test/test.py`

The `Test` class evaluates the model's performance in terms of efficiency, quality, and privacy.

- **Evaluation Methods**: Includes methods for generating synthetic data, evaluating efficiency, quality, and privacy.
- **Customization**: The tests can be modified depending on the specific evaluation criteria needed for the experiment.

### `Hefesto/models/diffusion/diffusion.py`

The `DiffusionModel` class defines the architecture and training procedure for the diffusion model.

- **Components**:
  - **Encoder**: Converts input into a higher-dimensional latent representation.
  - **Transformer**: Processes the latent representation.
  - **Decoder**: Converts the processed latent representation back into the original input size.
- **Diffusion Process**: Iteratively adds noise controlled by beta values and adjusted based on the standard deviation of the activations.
- **Training**: Uses PyTorch for backpropagation and gradient clipping.

### Extendability

The project is structured to easily allow the addition of new models. This is achieved by using a strategy pattern, which ensures that new models can be integrated without altering the existing codebase significantly. This makes the project flexible and adaptable to various experimental needs.

## Contributions

To contribute, please follow these steps:

1. Fork the repository.
2. Create a new branch (`git checkout -b feature/new-feature`).
3. Make your changes and commit them (`git commit -am 'Add new feature'`).
4. Push your changes (`git push origin feature/new-feature`).
5. Open a Pull Request.

## Contact

Sergio Arroni - [sergioArroni@outlook.com](sergioArroni@outlook.com)

## Resources

- More details can be found in the [official repository](https://github.com/SergioArroni/Synthetic-Tabular-Data-Generator).
