# Workspace Price Tier Prediction

## Project Overview

This project focuses on predicting the rental price tier of workspaces using machine learning. It is a multiclass classification problem where each workspace is classified into one of four price tiers based on its location, capacity, facilities, operator information, customer reviews, and other relevant attributes.

The project covers an end-to-end machine learning workflow, including exploratory data analysis, data preprocessing, feature engineering, model training, evaluation, and hyperparameter tuning.

## Project Objective

- Predict workspace price tiers accurately.
- Identify important factors influencing workspace pricing.
- Compare the performance of different machine learning algorithms.
- Improve prediction performance through feature engineering and hyperparameter tuning.

## Dataset

| Description | Details |
|---|---:|
| Training samples | 279,746 |
| Testing samples | 114,538 |
| Original training columns | 60 |
| Training samples after duplicate removal | 278,630 |
| Features after feature engineering | 144 |
| Numerical features | 133 |
| Categorical features | 11 |
| Target variable | price_tier |
| Number of classes | 4 |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- CatBoost
- Jupyter Notebook

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Dataset structure and summary statistics
- Missing value analysis
- Duplicate detection
- Target class distribution
- Numerical and categorical feature analysis
- Correlation analysis
- Outlier and skewness analysis

### 2. Data Preprocessing

- Removal of duplicate records
- Missing value imputation
- Categorical feature encoding
- Numerical feature scaling for applicable models
- Date conversion
- Training and validation data splitting

### 3. Feature Engineering

- Extraction of information from date-related features
- Log transformation of skewed numerical features
- Extraction of facility codes using regular expressions
- Binary encoding of the top 60 most frequent facilities
- Analysis of highly correlated features
- Handling of missing and inconsistent values

### 4. Machine Learning Models

The following machine learning algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- LightGBM
- CatBoost

### 5. Model Performance

The baseline validation accuracy of each model is shown below:

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | 49.96% |
| Decision Tree | 61.13% |
| Random Forest | 71.79% |
| LightGBM | 69.79% |
| CatBoost | **72.10%** |

CatBoost achieved the highest baseline validation accuracy and was selected for further hyperparameter tuning.

### 6. Hyperparameter Tuning

GridSearchCV with 3-fold cross-validation was used to tune the CatBoost model using Macro F1-score as the scoring metric.

The selected training configuration was:

| Hyperparameter | Value |
|---|---:|
| Iterations | 2000 |
| Depth | 7 |
| Learning rate | 0.05 |
| L2 leaf regularization | 5 |
| Loss function | MultiClass |
| Evaluation metric | Macro F1 |
| Early stopping rounds | 150 |

### 7. Evaluation Metrics

The models were evaluated using:

- Accuracy
- Macro F1-score

Macro F1-score was used as the primary evaluation metric because it assigns equal importance to all four price tiers.

## Results

- CatBoost outperformed the other baseline models.
- Feature engineering expanded the feature set to 144 features.
- Hyperparameter tuning and early stopping were applied to improve model generalisation.
- The recorded CatBoost training log achieved a validation Macro F1-score of approximately 0.7119.

## How to Run

1. Clone or download this repository.
2. Install the required Python libraries:

   pip install numpy pandas matplotlib seaborn scikit-learn lightgbm catboost jupyter

3. Download the required dataset.
4. Open the Jupyter Notebook.
5. Update the dataset paths if required.
6. Execute all notebook cells sequentially.

## Future Improvements

- Advanced feature selection
- Additional hyperparameter optimisation
- Model ensembling and stacking
- Explainable AI using SHAP
- Deployment as a web-based prediction application

## Conclusion

This project demonstrates the application of machine learning to a real-world workspace pricing classification problem. Among the evaluated baseline models, CatBoost achieved the highest validation accuracy, highlighting the effectiveness of gradient boosting for structured tabular data.
