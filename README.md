# Student Performance Prediction

Prediction of student pass/fail outcomes and score levels using study habits, demographics, and academic history data.

## Project Overview

This project analyses the factors that influence student academic performance and builds a classification model to predict whether a student will pass or fail — and at what score level — based on behavioural and demographic features.

## Dataset

| Source | Description |
|--------|-------------|
| [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance) | 649 students, grades + lifestyle features (Math & Portuguese) |
| [Kaggle — Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) | 1000 students with scores across subjects |
| [Open University Learning Analytics](https://analyse.kmi.open.ac.uk/open_dataset) | Large-scale OU student activity & result data |

> **Note:** Raw data files are not committed to this repo. Download sources above and place in `data/raw/`.

## Project Structure

```
student-performance-prediction/
├── data/
│   ├── raw/              # Source data (gitignored)
│   └── processed/        # Cleaned, feature-engineered data
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   ├── 02_features.ipynb     # Feature engineering & preprocessing
│   ├── 03_modelling.ipynb    # Model training & evaluation
│   └── 04_insights.ipynb     # Final insights & visualizations
├── src/
│   ├── preprocessing.py      # Data cleaning utilities
│   ├── features.py           # Feature engineering helpers
│   └── evaluation.py         # Classification metrics
├── reports/
│   └── final_report.pdf
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/yourusername/student-performance-prediction.git
cd student-performance-prediction
pip install -r requirements.txt
jupyter notebook notebooks/01_eda.ipynb
```

## Phases

| Phase | Focus | Milestone |
|-------|-------|-----------|
| 1 | Data collection & EDA | Clean dataset + grade distribution analysis |
| 2 | Feature engineering | Modelling-ready feature matrix |
| 3 | Modelling & evaluation | Best classifier selected, metrics documented |
| 4 | Insights & presentation | Final report + feature importance visualizations |

## Results

_To be updated after modelling is complete._

## Tech Stack

Python · pandas · scikit-learn · matplotlib · seaborn · Jupyter

## Author

Your Name — [GitHub](https://github.com/yourusername)
