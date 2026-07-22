# UCI Human Activity Recognition Classification

## Project Overview
Advanced machine learning system for classifying human activities using smartphone sensor data. Implements comprehensive feature engineering and hyperparameter optimization to achieve 95.7% accuracy on 6-class activity recognition.

---

## 🚀 Streamlit Interactive Web Application

An interactive, production-ready Streamlit application is included in this repository to run real-time inference and batch predictions using the optimized XGBoost classifier.

### 🌟 Key Features

1. **Single Observation Predictor**:
   - **Preset Activity Profiles**: Choose from real, pre-loaded test profiles (e.g. Walking, Sitting, Laying) to see how the model behaves.
   - **Interactive Sensor Sliders**: Tweak any of the 54 selected sensor values (grouped into Gravity, Body Acc, Gyroscope, and Angles) to see predictions update in real-time.
   - **Confidence Visualization**: View beautiful interactive bar charts representing classification probabilities for all 6 activities.
   - **Physical Sensor Signature**: Interactive radar charts comparing sensor configurations.

2. **Batch CSV Predictor**:
   - Upload any CSV file of sensor readings.
   - Provides a downloadable template matching the 54 feature layout.
   - Process multiple records in batch with prediction statistics, distribution bar charts, and a downloadable output CSV.

### 🛠️ Local Setup and Run

1. **Activate Virtual Environment**:
   ```bash
   # On Windows (PowerShell)
   .\venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train Model (If needed)**:
   The pre-trained XGBoost model `har_model.pkl` is already included. If you want to train it again, you can execute the notebooks in `Jupyter Notebooks/`.

4. **Launch Streamlit App**:
   ```bash
   streamlit run app.py
   ```

### ☁️ Deployment to Streamlit Community Cloud

This project is fully structured for Streamlit Community Cloud:
1. Commit and push the repository to GitHub (ensure `app.py`, `requirements.txt`, `har_model.pkl`, `feature_names.pkl`, and `sample_test_data.csv` are pushed).
2. Navigate to [Streamlit Share](https://share.streamlit.io) and log in with GitHub.
3. Click **Deploy an app**, select this repository, choose the branch, set the Main file path to `app.py`, and click **Deploy**.

---

## Dataset & Problem
- **Source**: UCI Machine Learning Repository - Human Activity Recognition Using Smartphones
- **Activities**: Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying
- **Data**: 7,352 training samples, 2,947 test samples, 561 sensor features
- **Challenge**: Multi-class classification with high-dimensional sensor data

## Methodology

### Data Processing & Feature Engineering
- Comprehensive data cleaning with duplicate feature handling
- Statistical feature selection using ANOVA F-tests
- Correlation-based feature reduction (95% threshold)
- Multiple feature set creation: All features (561), Mean/Std (66), Optimized sets (25-53 features)

### Model Development
- **Algorithms**: Random Forest and XGBoost with extensive comparison
- **Optimization**: Two-stage hyperparameter tuning (RandomizedSearch + GridSearch)
- **Validation**: 3-fold stratified cross-validation for robust performance estimation
- **Evaluation**: Accuracy, F1-macro, and custom efficiency metrics

## Key Results

| Feature Set | Features | Test Accuracy | F1-Macro | Efficiency Score |
|-------------|----------|---------------|----------|------------------|
| All Features | 561 | 95.7% | 95.7% | 1.63 |
| Research Baseline | 66 | 92.4% | 92.2% | 12.91 |
| XGB Optimized | 54 | 93.5% | 93.4% | 17.31 |
| RF Efficient | 26 | 91.5% | 91.4% | 32.17 |

## Technical Highlights
- **95% Feature Reduction**
- **Systematic feature selection and model optimization**
- **Production Ready Web App**

## Project Structure
- `app.py`: Streamlit Application entry point
- `har_model.pkl`: Pre-trained XGBoost Classifier (54 features)
- `feature_names.pkl`: List of 54 features used by the model
- `sample_test_data.csv`: Sample records used for preset UI profiles
- `requirements.txt`: Python package dependencies
- `Initial data/`: Original UCI HAR dataset
- `Jupyter Notebooks/`: Analysis and modeling notebooks
- `Processed Data/`: Feature-engineered datasets
- `Final Feature Sets/`: Optimized feature combinations

## Technologies Used
Python, Streamlit, Pandas, Scikit-learn, XGBoost, Plotly, NumPy

## Key Insights
This project demonstrates that intelligent feature engineering can achieve strong performance with dramatically reduced computational requirements, making the solution practical for real-time mobile applications while maintaining over 93% accuracy with 90% fewer features.

## Citation
Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). Human Activity Recognition Using Smartphones [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K.
