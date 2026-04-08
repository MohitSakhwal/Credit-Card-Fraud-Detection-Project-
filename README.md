Credit Card Fraud Detection Project
Overview
This project focuses on building and evaluating machine learning models to detect fraudulent credit card transactions. The primary challenge in this domain is the highly imbalanced nature of the dataset, where legitimate transactions vastly outnumber fraudulent ones. We employ various techniques, including data preprocessing, feature scaling, and oversampling, to prepare the data for robust model training.

Problem Statement
Credit card fraud is a significant concern for financial institutions and consumers alike. Early and accurate detection of fraudulent transactions can prevent substantial financial losses. This project aims to develop and compare several machine learning classification models capable of identifying fraudulent transactions effectively, even with limited fraudulent samples.

Dataset Description
The dataset used in this project contains transactions made by credit cards in September 2013 by European cardholders. It comprises two days of transactions, where we have 492 frauds out of 284,807 transactions. The dataset is highly unbalanced, with the positive class (frauds) accounting for 0.172% of all transactions.

It contains only numerical input variables which are the result of a PCA transformation. Unfortunately, due to confidentiality issues, we cannot provide the original features and more background information about the data.

Time: Number of seconds elapsed between this transaction and the first transaction in the dataset.
V1, V2, ..., V28: These are the principal components obtained from a PCA transformation. These features are anonymized due to privacy concerns, but they represent various characteristics of the transaction, potentially including aspects like transaction amount, time, merchant category, location, and other transactional patterns.
Amount: Transaction Amount, which is the only feature that has not been transformed with PCA.
Class: This is the response variable, and it takes value 1 in case of fraud and 0 otherwise.
Methodology
The project follows a standard machine learning pipeline:

Data Loading and Initial Exploration: Loading the creditcard.csv file, displaying basic information, and examining the distribution of legitimate vs. fraudulent transactions.
Data Preprocessing:
Duplicate Removal: Eliminating duplicate transaction entries.
Missing Value Handling: Dropping rows with any missing values, especially ensuring the Class column is clean.
Data Splitting: Dividing the dataset into training and testing sets (80/20 split) using stratified sampling to ensure that the proportion of fraudulent transactions is maintained in both sets.
Feature Scaling: Applying StandardScaler to normalize the numerical features (V1-V28, Time, Amount) in the training data and then transforming both training and test sets.
Handling Imbalanced Data (SMOTE): Utilizing the Synthetic Minority Over-sampling Technique (SMOTE) on the training data to generate synthetic samples for the minority class (fraudulent transactions), thereby balancing the class distribution and improving model learning.
Models Implemented
We trained and evaluated three different classification algorithms:

Logistic Regression: A fundamental linear model, often used as a baseline.
XGBoost (Extreme Gradient Boosting): A powerful and efficient open-source implementation of the gradient boosted decision tree algorithm.
Random Forest: An ensemble learning method that constructs a multitude of decision trees during training and outputs the class that is the mode of the classes (classification) or mean prediction (regression) of the individual trees.
Evaluation Metrics
Given the highly imbalanced nature of the dataset, standard accuracy alone is not sufficient. We focus on the following metrics:

Accuracy: Overall correctness of the model.
Precision: The proportion of correctly identified positive predictions (minimizing false positives).
Recall (Sensitivity): The proportion of actual positive cases that are correctly identified (minimizing false negatives).
F1-Score: The harmonic mean of precision and recall, providing a balanced measure.
ROC-AUC Score: Area Under the Receiver Operating Characteristic Curve, indicating the model's ability to distinguish between classes.
Confusion Matrix: A table summarizing the performance of the classification model.
Key Findings
The comparison of the three models after applying SMOTE to balance the training data shows:

XGBoost generally provides a good balance between precision and recall, achieving high accuracy and a strong F1-score, making it a robust choice for this imbalanced dataset.
Random Forest also performs very well, often with comparable or slightly better precision than XGBoost, indicating fewer false positives.
Logistic Regression, while simpler, showed competitive ROC-AUC but struggled more with precision, suggesting it has a higher rate of false positives compared to the tree-based models.
This project demonstrates the importance of handling data imbalance and selecting appropriate evaluation metrics when dealing with real-world fraud detection problems****
