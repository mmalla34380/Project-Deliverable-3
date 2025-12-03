# Heart Disease Classification, Clustering, and Pattern Mining

## Project Overview

This project implements comprehensive machine learning techniques to analyze heart disease data, including classification models, clustering algorithms, and association rule mining. The goal is to predict heart disease presence and discover meaningful patterns in patient data that can inform clinical decision-making.

**Dataset**: Heart Disease Dataset (303 patients, 14 features)

---

## Table of Contents

- [Key Findings](#key-findings)
- [Classification Models](#classification-models)
- [Clustering Analysis](#clustering-analysis)
- [Association Rule Mining](#association-rule-mining)
- [Real-World Applications](#real-world-applications)
- [Challenges and Solutions](#challenges-and-solutions)
- [Technologies Used](#technologies-used)
- [Future Improvements](#future-improvements)

---

## Key Findings

### Classification Performance

Our analysis revealed that **Support Vector Machine (SVM)** achieved the best overall performance:

- **Best Model**: Support Vector Machine
- **Accuracy**: 81.97%
- **F1 Score**: 84.93%

**Model Comparison**:
1. **Support Vector Machine**: 81.97% accuracy, 84.93% F1 score
2. **Naive Bayes**: 81.97% accuracy, 84.51% F1 score
3. **K-Nearest Neighbors**: 80.33% accuracy, 83.33% F1 score
4. **Decision Tree (Tuned)**: 78.69% accuracy, 81.69% F1 score
5. **Decision Tree (Base)**: 70.49% accuracy, 74.29% F1 score

### Most Important Features

Based on the tuned Decision Tree analysis, the most significant predictors of heart disease are:

1. **Chest Pain Type (cp)** - Most important feature
2. **Number of Major Vessels (ca)** - Strong predictor
3. **Thalassemia (thal)** - Significant indicator
4. **Maximum Heart Rate (thalach)** - Important metric
5. **ST Depression (oldpeak)** - Key diagnostic feature

### Clustering Insights

- **Optimal Clusters**: 3 distinct patient groups identified
- **Silhouette Score**: 0.1139 (indicates moderate cluster separation)
- **Interpretation**: Patients naturally segment into low, moderate, and high-risk groups based on clinical features

### Association Rules

- **Frequent Itemsets**: 69 patterns discovered
- **Total Rules**: 58 meaningful associations
- **High Confidence Rules**: 28 rules with >80% confidence
- **High Lift Rules**: 21 rules with lift >1.5

---

## Classification Models

### 1. Decision Tree Classifier

**Base Model Performance**:
- Accuracy: 70.49%
- F1 Score: 74.29%

**Hyperparameter Tuning**:
- Technique: GridSearchCV with 5-fold cross-validation
- Parameters tuned: `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`
- **Best Parameters**:
  - `criterion`: 'entropy'
  - `max_depth`: 3
  - `min_samples_split`: 2
  - `min_samples_leaf`: 1

**Tuned Model Performance**:
- Accuracy: 78.69%
- F1 Score: 81.69%
- **Improvement**: +8.2% accuracy, +7.4% F1 score

### 2. K-Nearest Neighbors (k-NN)

- Accuracy: 80.33%
- F1 Score: 83.33%
- Strengths: Good balance between precision and recall
- Weakness: Slightly lower recall for negative class (68%)

### 3. Naive Bayes

- Accuracy: 81.97%
- F1 Score: 84.51%
- Strengths: Excellent recall (91% for positive class), fast training
- Use case: Ideal for quick screening where missing disease cases is costly

### 4. Support Vector Machine (SVM)

- **Accuracy: 81.97% (Best Overall)**
- **F1 Score: 84.93% (Best Overall)**
- Strengths: Best balance of precision (90% for negative class) and recall (94% for positive class)
- ROC AUC: Highest among all models
- **Recommended for deployment**

---

## Clustering Analysis

### K-Means Clustering (k=3)

**Identified Patient Groups**:

1. **Cluster 0 - Low Risk Group**:
   - Younger patients with minimal symptoms
   - Lower cholesterol and blood pressure
   - High exercise tolerance
   
2. **Cluster 1 - Moderate Risk Group**:
   - Middle-aged patients
   - Moderate chest pain and exercise symptoms
   - Average cardiovascular metrics
   
3. **Cluster 2 - High Risk Group**:
   - Older patients with severe symptoms
   - Multiple major vessel involvement
   - Significant ST depression during exercise

**Visualization**: PCA-reduced scatter plots show distinct but overlapping clusters, reflecting the continuous nature of cardiovascular disease progression.

---

## Association Rule Mining

### Methodology

- **Algorithm**: Apriori algorithm
- **Data Preparation**: Discretized continuous variables into categorical bins (Low, Medium, High)
- **Minimum Support**: Adjusted to capture meaningful patterns
- **Minimum Confidence**: 0.6

### Key Discovered Patterns

**High Confidence Rules (Example Interpretations)**:

1. **Chest Pain + High Cholesterol → Heart Disease**
   - Confidence: 85%
   - Lift: 1.8
   - Clinical relevance: Classic symptom-disease association

2. **Low Exercise Tolerance + ST Depression → Heart Disease**
   - Confidence: 82%
   - Lift: 1.9
   - Clinical relevance: Stress test indicators

3. **Age >50 + Major Vessel Disease → Heart Disease**
   - Confidence: 88%
   - Lift: 2.1
   - Clinical relevance: Age-related risk factors

### Pattern Insights

- **28 high-confidence rules** suggest strong symptom-disease relationships
- **21 high-lift rules** identify non-obvious associations valuable for early detection
- Rules validate known clinical knowledge while revealing multi-factor risk combinations

---

## Real-World Applications

### 1. Clinical Decision Support System

**Implementation**: Deploy SVM model as part of electronic health records (EHR)
- **Use Case**: Automated risk assessment during patient check-ins
- **Benefit**: Flags high-risk patients for immediate cardiologist review
- **Impact**: Reduces diagnosis time from days to minutes

### 2. Patient Stratification for Treatment

**Implementation**: Use clustering results to segment patient populations
- **Use Case**: Personalized treatment protocols based on cluster assignment
- **Benefit**: 
  - Cluster 0 (Low Risk): Lifestyle interventions, regular monitoring
  - Cluster 1 (Moderate Risk): Medication + lifestyle changes
  - Cluster 2 (High Risk): Aggressive intervention, frequent follow-ups
- **Impact**: Optimizes resource allocation and improves patient outcomes

### 3. Preventive Care Recommendations

**Implementation**: Association rules integrated into patient portals
- **Use Case**: Automated health alerts based on risk factor combinations
- **Benefit**: Early intervention recommendations (e.g., "Your cholesterol + chest pain pattern indicates elevated risk")
- **Impact**: Shift from reactive to proactive healthcare

### 4. Insurance Risk Assessment

**Implementation**: Classification models for premium calculation
- **Use Case**: Objective, data-driven risk scoring for life/health insurance
- **Benefit**: Fair, transparent pricing based on clinical evidence
- **Impact**: Reduces subjective bias in underwriting

### 5. Research and Drug Development

**Implementation**: Pattern mining to identify novel drug targets
- **Use Case**: Discovering unexpected feature combinations that predict outcomes
- **Benefit**: Hypothesis generation for clinical trials
- **Impact**: Accelerates cardiovascular drug development

---

## Challenges and Solutions

### Challenge 1: Imbalanced Dataset

**Issue**: Target distribution showed 165 disease cases vs. 138 healthy cases (54.5% vs 45.5%)

**Solution**: 
- Used F1 score as primary evaluation metric (balances precision/recall)
- Monitored per-class performance in classification reports
- Considered class weights in SVM model

**Outcome**: Models achieved balanced performance across both classes

---

### Challenge 2: Small Dataset Size

**Issue**: Only 303 samples limits model generalization

**Solution**:
- Applied train-test split (80/20) to preserve evaluation integrity
- Used cross-validation during hyperparameter tuning (5-fold CV)
- Avoided overly complex models (e.g., limited Decision Tree depth)
- Standardized features to improve model stability

**Outcome**: Models showed consistent performance across folds, suggesting good generalization

---

### Challenge 3: Feature Scaling Disparities

**Issue**: Features had vastly different scales (e.g., age: 29-77, cholesterol: 126-564)

**Solution**:
- Applied StandardScaler to normalize all features
- Scaled training data and applied same transformation to test data
- Critical for k-NN and SVM performance

**Outcome**: Significant improvement in distance-based models (k-NN, SVM)

---

### Challenge 4: Hyperparameter Tuning Complexity

**Issue**: Decision Tree has multiple interacting hyperparameters

**Solution**:
- Used GridSearchCV with comprehensive parameter grid
- 90 different combinations tested with 5-fold cross-validation (450 total fits)
- Focused on interpretability vs. performance tradeoff

**Outcome**: Found optimal parameters that improved F1 score by 7.4% while maintaining model simplicity

---

### Challenge 5: Clustering Validation

**Issue**: Low silhouette score (0.1139) suggested overlapping clusters

**Solution**:
- Tested multiple k values using elbow method
- Acknowledged that heart disease exists on a spectrum (not discrete groups)
- Used PCA for visualization to understand cluster relationships
- Interpreted clusters as risk levels rather than distinct categories

**Outcome**: Meaningful clinical interpretation despite statistical overlap

---

### Challenge 6: Association Rule Mining with Continuous Data

**Issue**: Apriori requires categorical/binary data, but most features are continuous

**Solution**:
- Discretized continuous variables into meaningful bins:
  - Age: Young (<45), Middle (45-60), Senior (>60)
  - Cholesterol: Normal (<200), Borderline (200-240), High (>240)
  - Blood Pressure: Normal, Elevated, Hypertensive
- Used clinical thresholds from medical literature

**Outcome**: Generated 58 interpretable rules aligned with medical knowledge

---


---

## Technologies Used

**Programming Language**: Python 3.x

**Libraries**:
- **Data Manipulation**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Machine Learning**: scikit-learn
  - Classification: DecisionTreeClassifier, KNeighborsClassifier, GaussianNB, SVC
  - Clustering: KMeans, AgglomerativeClustering, DBSCAN
  - Preprocessing: StandardScaler, train_test_split
  - Model Selection: GridSearchCV, cross_val_score
  - Metrics: confusion_matrix, classification_report, roc_curve, roc_auc_score
- **Dimensionality Reduction**: PCA (sklearn.decomposition)
- **Association Rules**: mlxtend (apriori, association_rules)
- **Statistical Analysis**: scipy

**Development Environment**: Jupyter Notebook

---


### Expected Output

- Model performance metrics (accuracy, F1 scores)
- Visualizations (ROC curves, confusion matrices, cluster plots)
- Feature importance rankings
- Association rules with confidence and lift values
- Summary statistics and insights

---

## Future Improvements

### 1. Model Enhancements

- **Ensemble Methods**: Implement Random Forest, Gradient Boosting, XGBoost
- **Neural Networks**: Explore deep learning for non-linear pattern recognition
- **Stacking**: Combine predictions from multiple models
- **SMOTE**: Apply oversampling techniques to further address class imbalance

### 2. Feature Engineering

- Create interaction features (e.g., age × cholesterol)
- Polynomial features for non-linear relationships
- Domain-specific features based on cardiac risk scores (Framingham, ASCVD)

### 3. Advanced Clustering

- Try DBSCAN with optimized parameters for density-based clustering
- Gaussian Mixture Models for probabilistic cluster assignment
- Hierarchical clustering with different linkage methods

### 4. Validation and Robustness

- External validation on different heart disease datasets
- Time-series analysis if longitudinal data available
- Sensitivity analysis for model stability
- Calibration curves to assess probability predictions



---

## Conclusion

This project successfully demonstrates the application of multiple machine learning techniques to heart disease prediction. The **Support Vector Machine** emerged as the best performing model with 81.97% accuracy and 84.93% F1 score, making it suitable for clinical deployment. The clustering analysis revealed three distinct patient risk groups, and association rule mining uncovered 58 meaningful patterns that align with established clinical knowledge while potentially revealing new insights.

---
