# AI-Based State-Wise Accident Risk Assessment and Fatality Prediction Using ANN, AIS and PSO

## Project Overview

The AI-Based State-Wise Accident Risk Assessment and Fatality Prediction project is a machine learning and bio-inspired optimization framework designed to analyze historical accident statistics, estimate fatalities, identify high-severity regions, and evaluate accident severity patterns across Indian states and Union Territories.

The project integrates Artificial Neural Networks (ANN), Artificial Immune Systems (AIS), and Particle Swarm Optimization (PSO) to investigate the effectiveness of conventional and nature-inspired optimization techniques in regression-based fatality prediction.

The system performs automated data preprocessing, feature engineering, model training, optimization, fatality prediction, exploratory risk classification, performance evaluation, and graphical visualization.

The proposed framework provides an experimental approach to data-driven accident analysis and regional safety assessment.

---

## Project Objectives

- Analyze historical state-wise accident and fatality statistics.
- Identify accident and fatality trends across different years.
- Develop an Artificial Neural Network for fatality prediction.
- Implement Artificial Immune System optimization using clonal selection.
- Implement Particle Swarm Optimization for neural network parameter optimization.
- Compare conventional and bio-inspired machine learning algorithms.
- Estimate state-wise accident fatality ratios.
- Classify regions into low, moderate, and high-severity categories.
- Generate comprehensive performance evaluation reports.
- Visualize historical trends, correlations, predictions, and optimization performance.
- Export trained models in H5, PKL, YAML, and JSON formats.
- Support experimental data-driven accident prevention research.

---

## Dataset Description

**Dataset Name:** RS_Session_265_AU_1871_A_and_B_1.csv

The dataset contains historical accident and fatality statistics for Indian states and Union Territories covering the years 2020, 2021, and 2022.

| Parameter | Description |
|---|---|
| Dataset format | CSV |
| Geographical coverage | Indian States and Union Territories |
| Historical period | 2020–2022 |
| Problem type | Regression |
| Target variable | Number of Fatalities |
| Training year | 2021 |
| Testing year | 2022 |
| Previous-year reference | 2020 |

The aggregate total row is excluded during preprocessing to prevent duplication of regional statistics.

### Dataset Attributes

| Attribute | Description |
|---|---|
| State/UT | Name of State or Union Territory |
| 2020 - Number of Accidents | Recorded accidents during 2020 |
| 2020 - Number of Fatalities | Recorded fatalities during 2020 |
| 2021 - Number of Accidents | Recorded accidents during 2021 |
| 2021 - Number of Fatalities | Recorded fatalities during 2021 |
| 2022 - Number of Accidents | Recorded accidents during 2022 |
| 2022 - Number of Fatalities | Recorded fatalities during 2022 |

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computation and optimization |
| Pandas | Dataset processing and analysis |
| Scikit-learn | Machine learning and evaluation |
| TensorFlow | Deep learning framework |
| Keras | Neural network development |
| Matplotlib | Graphical visualization |
| Seaborn | Statistical visualization |
| Joblib | Model artifact serialization |
| H5Py | H5 model storage |
| PyYAML | Configuration management |
| JSON | Model architecture serialization |
| Jupyter Notebook | Experimental development environment |
| AIS | Bio-inspired neural network optimization |
| PSO | Swarm intelligence optimization |

---

## System Architecture

```mermaid
flowchart TD
    A[Historical Accident Dataset] --> B[Data Cleaning]
    B --> C[Data Transformation]
    C --> D[Feature Engineering]
    D --> E[Chronological Train-Test Split]
    E --> F[Feature Scaling]

    F --> G[Conventional ANN]
    F --> H[AIS Optimized ANN]
    F --> I[PSO Optimized ANN]
    F --> J[Conventional ML Models]

    G --> K[Model Evaluation]
    H --> K
    I --> K
    J --> K

    K --> L[Fatality Prediction]
    L --> M[Accident Severity Classification]
    M --> N[Performance Comparison]
    N --> O[Graphs and CSV Reports]
    N --> P[Model Serialization]
```

---

## Project Methodology

### 1. Data Collection

Historical accident and fatality statistics are obtained from the supplied CSV dataset.

The dataset provides regional accident information for three consecutive years.

### 2. Data Preprocessing

The preprocessing stage includes:

- Loading the CSV dataset.
- Removing unnecessary whitespace.
- Converting numerical attributes into appropriate data types.
- Removing aggregate total records.
- Handling missing values.
- Handling invalid numerical entries.
- Transforming wide-format data into long-format data.
- Sorting records according to state and year.
- Handling division-by-zero conditions.
- Standardizing numerical input features.

### 3. Feature Engineering

The following features are generated for model development:

| Feature | Description |
|---|---|
| Accidents | Current-year accident count |
| Previous_Accidents | Previous-year accident count |
| Previous_Fatalities | Previous-year fatality count |
| Previous_Fatality_Ratio | Previous-year fatalities per 100 accidents |
| Accident_Growth | Percentage change in accident count |
| Log_Accidents | Logarithmic transformation of accident count |

The current-year fatality ratio is used for analysis and severity classification rather than as a prediction input, preventing direct target leakage.

### 4. Dataset Splitting

The project uses chronological dataset splitting instead of randomly mixing historical years.

| Dataset | Purpose |
|---|---|
| 2020 | Previous-year feature generation |
| 2021 | Model training and validation |
| 2022 | Independent model testing |

For AIS and PSO, the 2021 dataset is further divided into fitting and validation subsets.

The 2022 dataset is not used for optimization or model selection.

### 5. Feature Scaling

StandardScaler is used to normalize input features and target values.

The standardization formula is:

$$
z = \frac{x-\mu}{\sigma}
$$

Where:

- x represents the original feature value.
- μ represents the training feature mean.
- σ represents the training feature standard deviation.
- z represents the standardized feature value.

Scaling parameters are learned from training data and reused during testing.

---

## Mathematical Formulation

### Fatality Ratio

The fatality ratio represents the number of fatalities per 100 recorded accidents.

$$
FR = \frac{F}{A}\times100
$$

Where:

- FR = Fatality ratio
- F = Number of fatalities
- A = Number of accidents

This ratio is not necessarily a probability because a single accident may involve multiple fatalities.

### Accident Growth Rate

$$
AGR = \frac{A_t-A_{t-1}}{A_{t-1}}\times100
$$

Where:

- AGR = Accident growth rate
- A_t = Current-year accidents
- A_{t-1} = Previous-year accidents

### Logarithmic Transformation

$$
L_A = \log(1+A)
$$

The logarithmic transformation helps reduce the influence of highly skewed accident counts.

---

## Machine Learning Algorithms

The project evaluates the following algorithms:

| Algorithm | Purpose |
|---|---|
| Artificial Neural Network | Baseline deep learning regression |
| AIS Optimized ANN | Clonal selection-based parameter optimization |
| PSO Optimized ANN | Swarm-based parameter optimization |
| Linear Regression | Linear regression baseline |
| Decision Tree Regression | Rule-based nonlinear regression |
| Random Forest Regression | Ensemble-based prediction |
| Gradient Boosting Regression | Sequential ensemble learning |
| Support Vector Regression | Kernel-based regression |
| Historical Persistence | Previous-year fatality baseline |

---

## Artificial Neural Network

The Artificial Neural Network learns relationships between accident-related features and fatality counts.

### ANN Architecture

```mermaid
flowchart LR
    A[Input Layer: 6 Features] --> B[Dense Layer: 16 Neurons]
    B --> C[Dense Layer: 8 Neurons]
    C --> D[Output Layer: 1 Neuron]
    D --> E[Predicted Fatalities]
```

### ANN Configuration

| Parameter | Value |
|---|---|
| Input features | 6 |
| First hidden layer | 16 neurons |
| Second hidden layer | 8 neurons |
| Output layer | 1 neuron |
| Hidden activation | ReLU |
| Output activation | Linear |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Maximum epochs | 300 |
| Batch size | 4 |
| Dropout | 0.10 |
| L2 regularization | 0.001 |
| Loss function | Mean Squared Error |
| Random seed | 42 |

The conventional ANN uses gradient-based backpropagation and the Adam optimizer to minimize prediction error.

### ReLU Activation Function

$$
ReLU(x)=\max(0,x)
$$

### Neural Network Prediction

$$
h_1=ReLU(XW_1+b_1)
$$

$$
h_2=ReLU(h_1W_2+b_2)
$$

$$
\hat{y}=h_2W_3+b_3
$$

Where W represents neural network weights and b represents biases.

---

## Artificial Immune System Optimization

Artificial Immune System is a nature-inspired optimization technique based on the biological immune system.

The project implements a Clonal Selection Algorithm to optimize neural network weights and biases.

Each antibody represents a candidate solution containing all trainable neural network parameters.

### AIS Optimization Workflow

```mermaid
flowchart TD
    A[Initialize Antibody Population] --> B[Evaluate Fitness]
    B --> C[Calculate Antibody Affinity]
    C --> D[Select High-Affinity Antibodies]
    D --> E[Cloning]
    E --> F[Affinity-Based Hypermutation]
    F --> G[Evaluate Mutated Antibodies]
    G --> H[Immune Memory and Survival Selection]
    H --> I[Diversity Maintenance]
    I --> J{Stopping Condition}
    J -->|No| B
    J -->|Yes| K[Validation-Selected Antibody]
    K --> L[AIS Optimized Neural Network]
```

### AIS Fitness Function

$$
F(w)=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2+
\frac{\lambda}{D}\sum_{j=1}^{D}w_j^2
$$

Where:

- N = Number of training samples
- D = Number of optimized parameters
- w = Candidate antibody
- λ = Regularization coefficient
- y = Actual fatality count in scaled units
- ŷ = Predicted fatality count in scaled units

### Antibody Affinity

$$
Affinity(w)=\frac{1}{1+F(w)}
$$

Higher affinity indicates lower prediction error and better candidate fitness.

### Hypermutation

$$
w'_j=w_j+m_j\epsilon_j
$$

$$
\epsilon_j\sim\mathcal{N}(0,\sigma^2)
$$

Where:

- m_j = Mutation mask
- ε_j = Gaussian mutation noise
- σ = Adaptive mutation strength

### AIS Configuration

| Parameter | Value |
|---|---|
| Population size | 60 |
| Maximum generations | 300 |
| Selected antibodies | 15 |
| Clones per antibody | 8 |
| Mutation rate | 0.15 |
| Mutation strength | 0.25 |
| Diversity replacement rate | 0.10 |
| Lower parameter bound | -3.0 |
| Upper parameter bound | 3.0 |
| Optimized parameters | 257 |
| Regularization coefficient | 0.001 |
| Early stopping patience | 60 |
| Random seed | 42 |

The final AIS model is selected according to validation performance.

---

## Particle Swarm Optimization

Particle Swarm Optimization is a population-based optimization technique inspired by the collective movement of birds and fish.

Each particle represents a candidate neural network containing weights and biases.

Particles improve their positions by learning from their personal best solutions and the global best solution.

### PSO Optimization Workflow

```mermaid
flowchart TD
    A[Initialize Particle Swarm] --> B[Initialize Particle Velocities]
    B --> C[Evaluate Fitness]
    C --> D[Update Personal Best]
    D --> E[Update Global Best]
    E --> F[Calculate Adaptive Inertia]
    F --> G[Update Particle Velocities]
    G --> H[Update Particle Positions]
    H --> I[Evaluate Validation Performance]
    I --> J{Stopping Condition}
    J -->|No| C
    J -->|Yes| K[Validation-Selected Particle]
    K --> L[PSO Optimized Neural Network]
```

### PSO Velocity Update

$$
v_i^{t+1}=\omega v_i^t+
c_1r_1(pBest_i-x_i^t)+
c_2r_2(gBest-x_i^t)
$$

### Particle Position Update

$$
x_i^{t+1}=x_i^t+v_i^{t+1}
$$

### Adaptive Inertia Weight

$$
\omega_t=\omega_{max}-
(\omega_{max}-\omega_{min})\frac{t}{T-1}
$$

Where:

- v = Particle velocity
- x = Particle position
- ω = Inertia weight
- c1 = Cognitive coefficient
- c2 = Social coefficient
- r1 and r2 = Random coefficients
- pBest = Personal best position
- gBest = Global best position
- T = Maximum number of iterations

### PSO Configuration

| Parameter | Value |
|---|---|
| Swarm size | 60 |
| Maximum iterations | 300 |
| Maximum inertia weight | 0.9 |
| Minimum inertia weight | 0.4 |
| Cognitive coefficient | 1.5 |
| Social coefficient | 1.5 |
| Maximum velocity | 0.5 |
| Lower position bound | -3.0 |
| Upper position bound | 3.0 |
| Optimized parameters | 257 |
| Regularization coefficient | 0.001 |
| Early stopping patience | 60 |
| Random seed | 42 |

The PSO implementation optimizes neural network parameters without gradient-based backpropagation.

---

## ANN vs AIS vs PSO

| Characteristic | ANN | AIS-ANN | PSO-ANN |
|---|---|---|---|
| Optimization technique | Adam | Clonal Selection | Particle Swarm |
| Gradient-based | Yes | No | No |
| Population-based | No | Yes | Yes |
| Search mechanism | Backpropagation | Cloning and mutation | Velocity and position |
| Memory mechanism | Optimizer moments | Immune memory | Personal and global best |
| Population size | Not applicable | 60 | 60 |
| Maximum iterations | 300 | 300 | 300 |
| Model selection | Validation loss | Validation loss | Validation loss |
| Prediction type | Regression | Regression | Regression |
| Model export | H5, PKL, YAML, JSON | H5, PKL, YAML, JSON | H5, PKL, YAML, JSON |

---

## Accident Risk Classification

The system performs exploratory accident severity classification using predicted fatality ratios.

The classification thresholds are derived from the 33rd and 67th percentiles of historical training-year fatality ratios.

| Risk Category | Classification Criteria |
|---|---|
| No Recorded Accidents | Current accident count equals zero |
| Low Risk | Predicted fatality ratio is at or below the lower threshold |
| Moderate Risk | Predicted fatality ratio lies between the thresholds |
| High Risk | Predicted fatality ratio exceeds the upper threshold |

These categories provide relative severity indicators for exploratory regional analysis.

They are not official government risk classifications or population-adjusted accident probabilities.

---

## Performance Evaluation Metrics

### Mean Absolute Error

$$
MAE=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat{y}_i|
$$

MAE measures the average absolute difference between actual and predicted fatalities.

Lower MAE indicates better prediction performance.

### Mean Squared Error

$$
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2
$$

MSE penalizes larger prediction errors more heavily.

### Root Mean Squared Error

$$
RMSE=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}
$$

RMSE measures prediction error in the original target units.

### Coefficient of Determination

$$
R^2=1-\frac{\sum_{i=1}^{N}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{N}(y_i-\bar{y})^2}
$$

R² measures model performance relative to predicting the mean target value.

| Metric | Preferred Value |
|---|---|
| MAE | Lower |
| MSE | Lower |
| RMSE | Lower |
| R² Score | Higher |

R² can be negative when the model performs poorly.

Since this project is a regression problem, classification accuracy is not an appropriate evaluation metric.

---

## Project Visualization

### Model Training and Validation Performance

The following graph illustrates the conventional ANN training and validation performance across training epochs.

![Model Training and Validation Performance](accuracy_graph.png)

The visualization helps analyze:

- Model learning behavior.
- Training loss reduction.
- Validation performance.
- Model convergence.
- Potential overfitting and underfitting.
- Generalization behavior.

The file is named accuracy_graph.png for project consistency, but the plotted values represent regression training and validation loss rather than classification accuracy.

---

## Additional Visualizations

The project generates the following graphical outputs:

| Visualization | Description |
|---|---|
| accuracy_graph.png | ANN training and validation performance |
| heatmap.png | Feature correlation analysis |
| comparison_graph.png | Machine learning model comparison |
| result_graph.png | Regression evaluation metrics |
| prediction_graph.png | Actual versus predicted fatalities |
| actual_vs_predicted.png | Prediction scatter plot |
| risk_distribution_graph.png | Regional risk distribution |
| top_risk_states_graph.png | States with highest predicted fatality counts |
| residual_graph.png | Residual error analysis |
| historical_trend_graph.png | Historical accident and fatality trends |
| mae_graph.png | Training and validation MAE |

The AIS and PSO implementations generate corresponding visualizations using ais_ and pso_ prefixes.

### AIS-Specific Visualizations

| File | Description |
|---|---|
| ais_accuracy_graph.png | AIS training and validation performance |
| ais_convergence_graph.png | AIS fitness convergence |
| ais_affinity_graph.png | Antibody affinity improvement |
| ais_diversity_graph.png | Antibody population diversity |
| ais_weight_distribution_graph.png | Optimized weight distribution |
| ais_error_distribution_graph.png | Prediction error distribution |

### PSO-Specific Visualizations

| File | Description |
|---|---|
| pso_accuracy_graph.png | PSO training and validation performance |
| pso_convergence_graph.png | Swarm fitness convergence |
| pso_inertia_graph.png | Adaptive inertia weight |
| pso_diversity_graph.png | Particle swarm diversity |
| pso_velocity_graph.png | Average particle velocity |
| pso_weight_distribution_graph.png | Optimized weight distribution |
| pso_optimization_comparison_graph.png | ANN, AIS and PSO comparison |
| pso_combined_prediction_graph.png | Combined fatality predictions |

---

## Model Serialization

The trained models and preprocessing artifacts are exported in multiple formats.

| Format | Purpose |
|---|---|
| H5 | Neural network architecture and trained weights |
| PKL | Preprocessing scalers, model metadata and optimization parameters |
| YAML | Project configuration and hyperparameters |
| JSON | Serialized neural network architecture |

### Conventional ANN Files

- model.h5
- model.pkl
- model.yaml
- model.json

### AIS Model Files

- ais_model.h5
- ais_model.pkl
- ais_model.yaml
- ais_model.json

### PSO Model Files

- pso_model.h5
- pso_model.pkl
- pso_model.yaml
- pso_model.json

---

## Generated CSV Reports

| File | Description |
|---|---|
| result.csv | Conventional model evaluation metrics |
| prediction.csv | State-wise fatality predictions |
| historical_trend.csv | Annual accident and fatality statistics |
| risk_summary.csv | Regional severity distribution |
| all_model_predictions.csv | Predictions from all evaluated models |
| ais_result.csv | AIS model evaluation results |
| ais_prediction.csv | AIS state-wise predictions |
| ais_optimization_history.csv | Generation-wise AIS optimization history |
| ais_optimized_antibody.csv | Optimized antibody parameters |
| ais_risk_summary.csv | AIS risk classification summary |
| ais_historical_trend.csv | AIS historical statistics |
| ais_all_model_predictions.csv | AIS model comparison predictions |
| pso_result.csv | PSO model evaluation results |
| pso_prediction.csv | PSO state-wise predictions |
| pso_optimization_history.csv | Iteration-wise PSO optimization history |
| pso_optimized_particle.csv | Optimized particle parameters |
| pso_optimization_comparison.csv | ANN, AIS and PSO performance comparison |
| pso_risk_summary.csv | PSO risk classification summary |
| pso_historical_trend.csv | PSO historical statistics |
| pso_all_model_predictions.csv | Combined model predictions |

---

## Prediction Report Structure

The generated prediction reports contain the following attributes:

| Column | Description |
|---|---|
| State | State or Union Territory |
| Year | Evaluation year |
| Accidents | Recorded accident count |
| Previous_Accidents | Previous-year accident count |
| Previous_Fatalities | Previous-year fatality count |
| Actual_Fatalities | Actual recorded fatalities |
| Predicted_Fatalities | Estimated fatalities |
| Predicted_Fatalities_Rounded | Rounded fatality estimate |
| Absolute_Error | Absolute prediction error |
| Actual_Fatality_Ratio | Recorded fatalities per 100 accidents |
| Predicted_Fatality_Ratio | Estimated fatalities per 100 accidents |
| Risk_Category | Exploratory regional severity category |

---

## Project Directory Structure

```text
AI-Based State-Wise Accident Risk Assessment/
│
├── RS_Session_265_AU_1871_A_and_B_1.csv
├── README.md
│
├── model.h5
├── model.pkl
├── model.yaml
├── model.json
│
├── accuracy_graph.png
├── heatmap.png
├── comparison_graph.png
├── result.csv
├── result_graph.png
├── prediction.csv
├── prediction_graph.png
├── mae_graph.png
├── actual_vs_predicted.png
├── risk_distribution_graph.png
├── risk_summary.csv
├── top_risk_states_graph.png
├── residual_graph.png
├── historical_trend.csv
├── historical_trend_graph.png
├── all_model_predictions.csv
│
├── ais_model.h5
├── ais_model.pkl
├── ais_model.yaml
├── ais_model.json
├── ais_accuracy_graph.png
├── ais_heatmap.png
├── ais_comparison_graph.png
├── ais_result.csv
├── ais_result_graph.png
├── ais_prediction.csv
├── ais_prediction_graph.png
├── ais_convergence_graph.png
├── ais_affinity_graph.png
├── ais_diversity_graph.png
├── ais_actual_vs_predicted.png
├── ais_risk_distribution_graph.png
├── ais_risk_summary.csv
├── ais_top_risk_states_graph.png
├── ais_residual_graph.png
├── ais_error_distribution_graph.png
├── ais_historical_trend.csv
├── ais_historical_trend_graph.png
├── ais_all_model_predictions.csv
├── ais_optimization_history.csv
├── ais_optimized_antibody.csv
├── ais_weight_distribution_graph.png
├── ais_performance_summary.json
│
├── pso_model.h5
├── pso_model.pkl
├── pso_model.yaml
├── pso_model.json
├── pso_accuracy_graph.png
├── pso_heatmap.png
├── pso_comparison_graph.png
├── pso_result.csv
├── pso_result_graph.png
├── pso_prediction.csv
├── pso_prediction_graph.png
├── pso_convergence_graph.png
├── pso_inertia_graph.png
├── pso_diversity_graph.png
├── pso_velocity_graph.png
├── pso_actual_vs_predicted.png
├── pso_risk_distribution_graph.png
├── pso_risk_summary.csv
├── pso_top_risk_states_graph.png
├── pso_residual_graph.png
├── pso_error_distribution_graph.png
├── pso_historical_trend.csv
├── pso_historical_trend_graph.png
├── pso_all_model_predictions.csv
├── pso_optimization_history.csv
├── pso_optimized_particle.csv
├── pso_weight_distribution_graph.png
├── pso_performance_summary.json
├── pso_optimization_comparison.csv
├── pso_optimization_comparison_graph.png
└── pso_combined_prediction_graph.png
```

---

## Installation and Setup

### Prerequisites

Ensure that the following software is installed:

- Python 3.10 or a compatible Python version
- Jupyter Notebook or JupyterLab
- Python package manager (pip)
- TensorFlow-compatible computing environment

### Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib h5py pyyaml jupyter
```

### Configure Dataset Path

```python
DATASET_PATH = r"C:\Users\sagni\Downloads\AI-Based State-Wise Accident Risk Assessment\RS_Session_265_AU_1871_A_and_B_1.csv"
```

### Configure Output Directory

```python
OUTPUT_DIR = r"C:\Users\sagni\Downloads\AI-Based State-Wise Accident Risk Assessment"
```

Update these paths according to your local computing environment.

### Launch Jupyter Notebook

```bash
jupyter notebook
```

---

## How to Run the Project

### Step 1: Train the Conventional ANN

Execute the conventional ANN training implementation.

The system will:

- Load and preprocess the dataset.
- Generate historical input features.
- Train the neural network.
- Evaluate regression performance.
- Export the trained model and preprocessing artifacts.

### Step 2: Generate Conventional Results

Execute the evaluation and visualization implementation.

The system will generate performance graphs, prediction reports, comparison reports, and severity classifications.

### Step 3: Execute AIS Optimization

Run the Artificial Immune System implementation.

The system will:

- Initialize antibody populations.
- Calculate fitness and affinity.
- Perform cloning and hypermutation.
- Maintain population diversity.
- Select optimized neural network parameters.
- Generate all outputs with the ais_ prefix.

### Step 4: Execute PSO Optimization

Run the Particle Swarm Optimization implementation.

The system will:

- Initialize particle positions and velocities.
- Evaluate candidate fitness.
- Update personal and global best solutions.
- Optimize neural network parameters.
- Select the final model using validation performance.
- Generate all outputs with the pso_ prefix.

### Step 5: Compare Model Performance

Open the following reports:

```text
result.csv
ais_result.csv
pso_result.csv
pso_optimization_comparison.csv
```

Compare the R², MAE, MSE, and RMSE values to evaluate model performance.

---

## Loading the Trained Models

### Load Conventional ANN

```python
import tensorflow as tf
import joblib

model = tf.keras.models.load_model(
    "model.h5",
    compile=False
)

artifacts = joblib.load("model.pkl")

scaler_X = artifacts["scaler_X"]
scaler_y = artifacts["scaler_y"]

print("ANN model loaded successfully")
```

### Load AIS Model

```python
import tensorflow as tf
import joblib

ais_model = tf.keras.models.load_model(
    "ais_model.h5",
    compile=False
)

ais_artifacts = joblib.load("ais_model.pkl")

print("AIS model loaded successfully")
```

### Load PSO Model

```python
import tensorflow as tf
import joblib

pso_model = tf.keras.models.load_model(
    "pso_model.h5",
    compile=False
)

pso_artifacts = joblib.load("pso_model.pkl")

print("PSO model loaded successfully")
```

Only load PKL files obtained from trusted sources.

---

## Sample Fatality Prediction

The following example demonstrates how to generate a fatality estimate using the trained PSO model.

```python
import numpy as np
import joblib
import tensorflow as tf

model = tf.keras.models.load_model(
    "pso_model.h5",
    compile=False
)

artifacts = joblib.load("pso_model.pkl")

scaler_X = artifacts["scaler_X"]
scaler_y = artifacts["scaler_y"]

# Example input values

accidents = 150
previous_accidents = 120
previous_fatalities = 40

previous_fatality_ratio = (
    previous_fatalities / previous_accidents * 100
    if previous_accidents > 0
    else 0
)

accident_growth = (
    (accidents - previous_accidents)
    / previous_accidents * 100
    if previous_accidents > 0
    else 0
)

log_accidents = np.log1p(accidents)

sample = np.array([[
    accidents,
    previous_accidents,
    previous_fatalities,
    previous_fatality_ratio,
    accident_growth,
    log_accidents
]])

sample_scaled = scaler_X.transform(sample)

prediction_scaled = model.predict(
    sample_scaled,
    verbose=0
)

prediction = scaler_y.inverse_transform(
    prediction_scaled
)[0][0]

prediction = max(0, float(prediction))

if accidents == 0:
    prediction = 0

print("Estimated Fatalities:", round(prediction, 2))
```

The example uses hypothetical accident statistics for demonstration purposes.

---

## Research Contributions

The project investigates the following research contributions:

- Integration of conventional deep learning and bio-inspired optimization for accident fatality prediction.
- Direct neural network weight and bias optimization using Artificial Immune Systems.
- Gradient-free neural network optimization using Particle Swarm Optimization.
- Historical accident feature engineering for regression-based prediction.
- Chronological evaluation of accident fatality prediction models.
- Data-driven exploratory accident severity classification.
- Comparative evaluation of conventional and optimized machine learning algorithms.
- Automated generation of reproducible model artifacts and analytical reports.
- Visualization of antibody affinity, population diversity, particle velocity, and optimization convergence.

These contributions represent the proposed experimental framework. Establishing scientific novelty requires a comprehensive literature review and comparison with existing research.

---

## Applications

The proposed framework may support exploratory research in the following areas:

- Regional accident analysis.
- Accident severity assessment.
- Public safety research.
- Historical fatality trend analysis.
- Regional safety resource planning.
- Accident prevention strategy development.
- Government statistical analysis.
- Emergency response planning research.
- Data-driven policy research.
- Bio-inspired optimization research.
- Comparative machine learning experiments.

---

## Advantages

- Automated dataset preprocessing.
- Multiple machine learning algorithms.
- Integration of conventional and bio-inspired optimization.
- Gradient-free neural network optimization.
- Chronological model evaluation.
- Historical baseline comparison.
- State-wise fatality estimation.
- Automated exploratory severity classification.
- Comprehensive graphical visualization.
- Multiple model serialization formats.
- Reproducible experimental configurations.
- Independent ANN, AIS, and PSO output files.
- Detailed optimization history and evaluation reports.

---

## Limitations

- The dataset covers only three historical years.
- The number of state-level observations is limited.
- Small training datasets may cause overfitting.
- Accident counts must be available to generate current-year fatality estimates.
- The model does not independently forecast future accident counts.
- Population, traffic exposure, weather, infrastructure, and other contextual variables are not included.
- The dataset column headings alone do not establish the specific accident category.
- Regional severity categories are exploratory and not official safety classifications.
- Fatalities per 100 accidents should not be interpreted as an individual probability of death.
- AIS and PSO may require more computational resources than conventional optimization.
- AIS and PSO have different fitness evaluation budgets despite having the same maximum iteration count.
- Performance improvements are not guaranteed.
- Results from a single chronological test year may not generalize to future years.

---

## Future Enhancements

- Integrate additional historical accident datasets.
- Include population and traffic exposure information.
- Incorporate geographical and environmental variables.
- Include weather and infrastructure-related attributes.
- Develop hybrid AIS-PSO optimization techniques.
- Implement adaptive mutation and swarm parameters.
- Introduce multi-objective optimization.
- Evaluate model uncertainty and prediction intervals.
- Perform repeated experiments using multiple random seeds.
- Compare algorithms under equal computational budgets.
- Implement rolling-window temporal validation.
- Develop independent accident count forecasting models.
- Integrate explainable AI techniques such as SHAP.
- Develop interactive dashboards using Streamlit.
- Introduce GIS-based geographical visualizations.
- Deploy the prediction framework through REST APIs.
- Develop cloud-based accident analysis platforms.
- Investigate real-time accident monitoring systems.

---

## Expected Outcomes

The project is designed to produce:

- Trained conventional ANN models.
- AIS-optimized neural network models.
- PSO-optimized neural network models.
- State-wise fatality prediction reports.
- Historical accident and fatality analysis.
- Exploratory regional severity classifications.
- Comparative machine learning evaluation reports.
- Optimization convergence analysis.
- Feature correlation visualizations.
- Serialized models and preprocessing artifacts.
- Reproducible experimental configurations.

Actual numerical performance results are generated during execution and are available in the corresponding CSV and JSON reports.

---

## Reproducibility

The project uses a fixed random seed of 42 to improve experimental reproducibility.

The AIS and PSO implementations use the same neural network architecture and internal training-validation split.

However, exact numerical results may vary depending on:

- Python version.
- TensorFlow version.
- Hardware configuration.
- Numerical computation libraries.
- Operating system.
- Random initialization behavior.

For rigorous research comparisons, multiple independent experimental runs and equal fitness evaluation budgets are recommended.

---

## Conclusion

The AI-Based State-Wise Accident Risk Assessment and Fatality Prediction project presents an integrated machine learning framework combining Artificial Neural Networks, Artificial Immune Systems, and Particle Swarm Optimization.

The system transforms historical accident statistics into meaningful input features, estimates fatalities, evaluates regional accident severity, and compares conventional and nature-inspired optimization algorithms.

Through automated model training, optimization, evaluation, visualization, and serialization, the project establishes a reproducible experimental foundation for accident-related data analysis and bio-inspired machine learning research.

Further validation using larger datasets and additional contextual variables is necessary before applying the framework to operational public safety decisions.

---

## References

1. Kennedy, J., and Eberhart, R. (1995). Particle Swarm Optimization. Proceedings of the IEEE International Conference on Neural Networks.

2. de Castro, L. N., and Von Zuben, F. J. (2002). Learning and Optimization Using the Clonal Selection Principle. IEEE Transactions on Evolutionary Computation.

3. Kingma, D. P., and Ba, J. (2015). Adam: A Method for Stochastic Optimization. International Conference on Learning Representations.

4. Breiman, L. (2001). Random Forests. Machine Learning.

5. Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. Annals of Statistics.

6. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research.

7. TensorFlow Documentation: https://www.tensorflow.org/

8. Scikit-learn Documentation: https://scikit-learn.org/

9. NumPy Documentation: https://numpy.org/

10. Pandas Documentation: https://pandas.pydata.org/

---

## Disclaimer

This project is developed for educational, experimental, and research purposes.

The generated predictions and risk classifications should not be interpreted as official accident forecasts, government safety assessments, or guaranteed future outcomes.

The framework requires additional validation before being used for operational or policy decisions.

---

## Keywords

Artificial Intelligence, Machine Learning, Deep Learning, Artificial Neural Network, Artificial Immune System, Particle Swarm Optimization, Clonal Selection Algorithm, Accident Risk Assessment, Fatality Prediction, Bio-Inspired Optimization, Regression Analysis, Predictive Analytics, State-Wise Accident Analysis, Swarm Intelligence, Data Science, TensorFlow, Python.

---

## Project Status

- [x] Dataset preprocessing implementation
- [x] Feature engineering implementation
- [x] Artificial Neural Network implementation
- [x] Artificial Immune System implementation
- [x] Particle Swarm Optimization implementation
- [x] Model evaluation implementation
- [x] Risk classification implementation
- [x] Graphical visualization implementation
- [x] Model serialization implementation
- [x] Comparative analysis implementation
- [x] Project documentation
- [ ] Multi-year external validation
- [ ] Independent experimental replication
- [ ] Interactive dashboard
- [ ] Cloud deployment

---

**AI-Based State-Wise Accident Risk Assessment and Fatality Prediction Using ANN, AIS and PSO**

*An integrated machine learning and bio-inspired optimization framework for intelligent accident data analysis.*
