# Log-Well Facies Classification with Machine Learning

## Introduction
This project was conducted as part of a research initiative under the direct supervision of the faculty dean. I was involved as a member of the research team, where we aimed to investigate how machine learning and deep learning could be applied to the classification of rock facies from well log data. While facies classification has traditionally been addressed through geological expertise and mathematical modeling, our approach demonstrates how modern data-driven methods can complement these practices.  

The study serves both an academic purpose, by exploring methodological rigor and model stability, and a practical purpose, by highlighting how data science can assist in decision-making within the drilling and energy industry.

---

## Dataset
The dataset consists of a single well with 335 depth intervals. The logs include standard features such as sonic travel time (DT), gamma ray (GR), neutron porosity (PHIN), deep resistivity (RESD), and bulk density (RHOB), with the target variable being facies.  

Acquiring well log data is generally challenging due to industry confidentiality and the cost associated with drilling operations. This constraint made the project particularly interesting, as it required us to extract as much insight as possible from a limited dataset while also acknowledging the implications for future scalability.

---

## Exploratory Data Analysis
An initial exploration revealed that none of the features followed a normal distribution. This is significant because many machine learning algorithms assume approximately Gaussian features. To address this, several transformations were applied, including Box-Cox, Yeo-Johnson, and Quantile Transformation. Among these, the quantile transformation proved to be the most effective, producing feature distributions closer to Gaussian and reducing skewness and kurtosis.  

Further inspection identified the presence of outliers in GR, PHIN, and RESD. Rather than discarding these values, which might risk losing important geological signals, we handled them through normalization. A correlation analysis also highlighted meaningful relationships: GR and RESD were strongly negatively correlated, while GR and RHOB showed a strong positive correlation. These relationships aligned with geological expectations and influenced the behavior of some models, especially those sensitive to multicollinearity.

![Feature Distribution Before](images/dist_before.png)  
*Feature distributions before transformation showed significant deviations from normality.*  

![Feature Distribution After Quantile Transform](images/dist_after.png)  
*Quantile transformation improved the distributional properties of all features.*  

![Boxplot of Features](images/boxplot.png)  
*Outliers were present in GR, PHIN, and RESD, which were handled through transformation rather than removal.*  

![Correlation Heatmap](images/corr_heatmap.png)  
*Correlation analysis confirmed strong dependencies between GR, RESD, and RHOB, consistent with geological understanding.*  

---

## Model Development
With the dataset prepared, multiple classification models were benchmarked, including Logistic Regression, K-Nearest Neighbors, Support Vector Machine, Decision Tree, Random Forest, Gradient Boosting, Naive Bayes, AdaBoost, and a Neural Network built with TensorFlow/Keras. Hyperparameter tuning was performed using GridSearchCV with stratified cross-validation to ensure fair comparisons.  

The results showed that some classical machine learning models, such as Random Forest, Gradient Boosting, and SVM, achieved relatively high accuracy on the test set (around 84–85%). However, these models exhibited clear signs of overfitting, with substantial gaps between training, testing, and cross-validation scores. In contrast, the neural network model produced slightly lower peak accuracy but demonstrated greater stability and consistency across different evaluation sets.  

In the context of well log interpretation, where generalizability is more important than achieving the highest possible score on a single dataset, the neural network was selected as the final model. This highlights the trade-off often faced in applied machine learning: stability and robustness are ultimately more valuable than fragile high performance.

![Model Comparison](images/model_comparison.png)  
*Comparison of training, testing, and cross-validation accuracy across models. While tree-based methods achieved high scores, they suffered from overfitting, whereas the neural network remained more stable.*  

![Confusion Matrix - Neural Network](images/confusion_nn.png)  
*The confusion matrix of the final neural network model shows balanced performance across facies classes.*  

---

## Insights and Reflections
The project demonstrated that even with a relatively small dataset, machine learning can provide meaningful support for facies classification. Transformations of feature distributions proved to be a critical preprocessing step, while model comparison revealed the importance of evaluating stability in addition to accuracy.  

From a research perspective, the study highlighted the challenge of working with limited data and the potential improvements that could come from expanding to multi-well datasets. From a practical standpoint, the findings suggest that machine learning can complement geological expertise by offering consistent, data-driven classifications that reduce interpretation time and uncertainty.

---

## Future Work
Future extensions of this project could focus on scaling the methodology to larger, multi-well datasets to improve model generalization. Integrating geological priors into the machine learning pipeline could also enhance interpretability and performance. Another natural direction would be deploying the model as a decision-support tool, such as an interactive dashboard or API, that could assist drilling engineers and geologists in real time.

---

## How to Reproduce
1. Clone the repository:  
   ```bash
   git clone https://github.com/yourusername/logwell-facies-classification.git
   cd logwell-facies-classification

2. Install dependencies:
   ```bash
   pip install -r requirements.txt

3. Open the notebook:
   ```bash
   jupyter notebook notebooks/PPMI_Classification.ipynb	