# Kepler Exoplanet Classifier

This repository contains a light-weight Python workflow that uses machine learning to identify potential exoplanets from the NASA Kepler space telescope search results. Using historical cumulative data, the pipeline handles data cleaning, handles missing data via median imputation, and utilizes a **Gradient Boosting Classifier** to determine whether a celestial object is a **Confirmed Exoplanet** or a **False Positive**.

## Key Features
* **Automated Data Retrieval:** Dynamically pulls the latest version of the `nasa/kepler-exoplanet-search-results` dataset directly via `kagglehub`.
* **Data Preprocessing & Cleaning:** Standardizes feature sets by removing identifiers and high-uncertainty data columns (e.g., error margin flags) to prevent data leakage.
* **Missing Value Imputation:** Safely flags and fills null fields using median values.
* **Predictive Modeling:** Implements a `GradientBoostingClassifier` achieving **~86% classification accuracy**.
* **Feature Importance Analysis:** Includes built-in evaluation mapping to visualize which stellar and planetary attributes (e.g., transit duration, planet radius, orbital period) matter most.

## Dataset Insights
The pipeline processes **9,564 unique planetary observations** consisting of 50 initial features down to the 14 most impactful predictors, classifying outcomes into two key targets:
* `0`: False Positive (5,023 samples)
* `1`: Confirmed Exoplanet (2,293 samples)

## Quick Start

### 1. Prerequisites
Ensure you have Python installed along with the required analytical libraries:
```bash
pip install kagglehub[pandas-datasets] pandas scikit-learn matplotlib
