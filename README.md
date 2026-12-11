# ANALYSIHA — Data Mining Studio

An interactive Data Mining application built with **Python** and **Streamlit**. It provides a user-friendly interface for exploring datasets, preprocessing data, training machine learning classification models, and evaluating their performance.

## Features

### 1. Data Import
- Import CSV files.
- Import Excel files (`.xlsx`, `.xls`).
- Import ARFF datasets.

### 2. Data Exploration
- Dataset preview and information.
- Descriptive statistics.
- Missing values and duplicate detection.
- Numerical histograms.
- Categorical attribute distributions.
- Correlation heatmap.

### 3. Data Preprocessing
- Missing value handling (mean, median, mode, or row removal).
- Duplicate removal.
- Categorical text normalization.
- Ordinal and One-Hot Encoding.
- Outlier detection and treatment.

### 4. Data Separation
- Train/test split (80/20).
- Automatic numerical and categorical preprocessing.
- Missing value imputation.
- Feature scaling and encoding.
- Duplicate and highly correlated feature removal.
- Preprocessing fitted on training data to reduce data leakage.

### 5. Machine Learning Models
- **K-Nearest Neighbors (KNN):** adjustable k, cross-validation, and optimal k selection.
- **Naïve Bayes:** CategoricalNB.
- **Decision Tree (C4.5 approximation):** configurable tree parameters and depth.

### 6. Model Evaluation
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC curves and AUC
- Performance visualizations

## Technologies

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy

## Installation and Setup

Follow these steps to run the project for the first time.

### Prerequisites

- Python 3.13 recommended.
- Git.
- Internet connection for installing dependencies.

### 1. Clone the repository

```bash
git clone https://github.com/raouf171/ANALYSIHA-final_data_mining_project.git
```

### 2. Navigate to the project directory

```bash
cd ANALYSIHA-final_data_mining_project
```

### 3. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -3.13 -m venv .venv
```

### 4. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

## Project Structure

```text
ANALYSIHA-final_data_mining_project/
│
├── app.py
├── requirements.txt
├── README.md
│
├── modules/
│   └── data_loader.py
│
└── pages/
    ├── 1_Import_Data.py
    ├── 2_Data_Exploration.py
    ├── 3_Preprocessing.py
    ├── 4_Data_Separation.py
    ├── 5_KNN.py
    ├── 6_Naive_Bayes.py
    └── 7_C45.py
```

## Usage

1. Launch the application.
2. Import a dataset.
3. Explore its structure and characteristics.
4. Apply preprocessing operations.
5. Select the target attribute and separate training and testing data.
6. Train and evaluate the available classification models.

---

**Project:** Data Mining — Academic Project  
**Interface:** Streamlit  
**Language:** Python
