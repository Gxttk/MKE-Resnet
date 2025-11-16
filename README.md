### 1. Setup Environment

```
conda env create -f environment.yml
```

### 2. Prepare Files

1. **Place Model**: Copy your pre-trained `.pth` model file to the path specified by `best_model_path` in the `config/config.yaml` file.
2. **Place Data**: Put your raw `.txt` test set files (`ind_Positive.txt` and `ind_Negative.txt`) in the directories specified by `original_data_paths` in `config/config.yaml`.

### 3. Step 1: Preprocess Data

Run `data_process.py` to generate the `.pt` data file.

Bash

```
python data_process.py
```

### 4. Step 2: Run Evaluation

Run `run_evaluation.py` to load the model and the `.pt` file, and see the final performance metrics.

Bash

```
python run_evaluation.py
```

## 🔧 Configuration

All file paths and basic parameters are managed in `config/config.yaml`.
