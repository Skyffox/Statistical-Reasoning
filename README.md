# Statistisch Redeneren

Lab exercises for the course *Statistisch Redeneren* (Statistical Reasoning), made in 2018.
The exercises cover probability distributions, regression, classification, clustering,
dimensionality reduction and a small neural network. Most algorithms are written from scratch
with NumPy; Jupyter notebooks show the results.

## Requirements

- Python 3.10 or newer (tested with Python 3.13)
- The packages in `requirements.txt`: NumPy, SciPy, Matplotlib, scikit-learn, Pillow,
  and Jupyter Notebook

## How to run

Run all commands from this folder. The commands are for PowerShell on Windows.

1. Create a virtual environment and install the packages:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

2. Open the notebooks, pick one in the `notebooks` folder and choose *Run > Run All Cells*:

   ```powershell
   jupyter notebook
   ```

3. Or run one of the scripts:

   ```powershell
   python src/nn.py
   python src/digitsnn.py
   python src/cluster.py
   ```

   `digitsnn.py` and `cluster.py` open plot windows; close a window to continue.

## Project layout

```text
.
├── notebooks/         Notebooks, one per topic
├── src/               Code used by the notebooks, can also be run directly
├── data/              Input data for the notebooks
├── requirements.txt   Python packages
├── .pylintrc          Pylint settings
└── .gitignore         Files Git should skip
```

The notebooks find `data/` and `src/` with relative paths, so keep them in the `notebooks` folder.

### Notebooks

| Notebook | Description |
| --- | --- |
| [`probability_distributions.ipynb`](notebooks/probability_distributions.ipynb) | Uniform, binomial and normal distributions, sums of random variables |
| [`galton_board.ipynb`](notebooks/galton_board.ipynb) | Simulation of a Galton board |
| [`bayes_classifier.ipynb`](notebooks/bayes_classifier.ipynb) | Minimum error (Bayes) classifier on the Iris data |
| [`naive_bayes_classifier.ipynb`](notebooks/naive_bayes_classifier.ipynb) | Naive Bayes: predict sex from weight, height and shoe size |
| [`linear_regression.ipynb`](notebooks/linear_regression.ipynb) | House prices predicted with gradient descent |
| [`logistic_regression.ipynb`](notebooks/logistic_regression.ipynb) | Separation boundary between two classes, and the XOR problem |
| [`principal_component_analysis.ipynb`](notebooks/principal_component_analysis.ipynb) | Principal component analysis (PCA) of image details |
| [`k_nearest_neighbour.ipynb`](notebooks/k_nearest_neighbour.ipynb) | k-nearest neighbour classifier written from scratch |
| [`k_means_clustering.ipynb`](notebooks/k_means_clustering.ipynb) | k-means clustering, uses `cluster.py` |
| [`neural_network.ipynb`](notebooks/neural_network.ipynb) | Neural network on XOR and handwritten digits, uses `nn.py` and `digitsnn.py` |

### Scripts

| Script | Description |
| --- | --- |
| [`cluster.py`](src/cluster.py) | k-means implementation and step-by-step plots |
| [`nn.py`](src/nn.py) | Neural network implementation; running it learns XOR |
| [`digitsnn.py`](src/digitsnn.py) | Trains the network on the scikit-learn digits data |

### Data

| File | Description |
| --- | --- |
| [`data/biometrie2014.csv`](data/biometrie2014.csv) | Weight, height and shoe size, for `naive_bayes_classifier.ipynb` |
| [`data/housesRegr.csv`](data/housesRegr.csv) | House data, for `linear_regression.ipynb` |
| [`data/iris.data`](data/iris.data) | Iris data set, for `bayes_classifier.ipynb` and `k_nearest_neighbour.ipynb` |
| [`data/trui.png`](data/trui.png) | Picture, for `principal_component_analysis.ipynb` |
