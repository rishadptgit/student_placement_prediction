# 🎓 Student Placement Prediction

A machine learning project that predicts whether an engineering student will be **Placed** or **Not Placed** from their marks, skills and activities. Five algorithms were compared, and **Logistic Regression performed best with about 82% accuracy**.

**🔗 Live app:** https://studentplacementprediction-3jmnbndjlrfvgwctyjhjhujh.streamlit.app/

<!-- Add a screenshot or demo video here:  ![Demo](demo.png) -->

---

## 📌 Problem Statement

Every year, many engineering students are unsure whether they will get a job, and placement cells find it hard to spot weak students before placement season. Decisions are often based on CGPA alone. This project uses data instead: a model learns from about 20,000 past student records and predicts placement early, so students and colleges can act in time.

## 👥 Who Can Use It

| User | Benefit |
|------|---------|
| Students | Learn early whether they are at risk and which factors (internships, coding, CGPA) matter most |
| Placement cells | Find weak students early and plan extra training or mock interviews |
| Mentors | Guide students with evidence from data |

## 📊 Dataset

- **Size:** 20,600 student records and 20 columns (20,500 after removing 100 duplicates)
- **Inputs (17):** Gender, Branch, College Tier, SSLC %, HSE %, CGPA, Attendance, Backlogs, Internships, Projects, Certifications, Aptitude score, Coding rating, Communication score, Hackathons, Extracurricular level, Mock interviews
- **Target:** `Placement_Status` (Placed / Not Placed), a binary classification problem
- **Class balance:** about 68% Placed and 32% Not Placed

## 🧹 Data Cleaning

- Removed 100 duplicate rows and the `Student_ID` column
- **Dropped `Salary` to prevent data leakage**, since only placed students have a salary
- Standardised inconsistent labels (e.g. `M`, `MALE`, `male`) and merged **29 branch spellings into 8**
- Corrected invalid values (e.g. CGPA entered as 83.6 instead of 8.36, attendance above 100)
- Filled missing values with the median (numeric) or mode (categorical)

## 🔍 Exploratory Data Analysis

- About 2 in 3 students are placed
- Placed students have a higher CGPA on average
- Students with more internships are placed more often

## ⚙️ Methodology

1. Label-encode categorical columns (Placed = 1, Not Placed = 0)
2. Split the data 70% train / 30% test
3. Scale features with `StandardScaler`
4. Train five models and evaluate on the unseen test set using accuracy, precision, recall, F1-score and the confusion matrix

## 🏆 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** | **0.818** | 0.840 | 0.905 | **0.871** |
| Random Forest | 0.807 | 0.833 | 0.897 | 0.864 |
| Naive Bayes | 0.790 | 0.866 | 0.818 | 0.842 |
| KNN | 0.789 | 0.821 | 0.883 | 0.851 |
| Decision Tree | 0.729 | 0.803 | 0.798 | 0.801 |

**Key takeaways**
- Logistic Regression gave the best accuracy and F1-score, so a simple model suits this data well.
- The Decision Tree **overfit** (100% train vs about 73% test accuracy), so it memorised the training data instead of learning the pattern.
- The model finds *Placed* students better than *Not Placed* ones because the data has more placed students.

## ⚠️ Limitations & Future Scope

- Placement also depends on factors not in the data, such as interview performance.
- Planned improvements: balance classes with **SMOTE**, tune hyperparameters, try advanced models (e.g. XGBoost), and add more features.

## 🛠️ Tech Stack

Python · Pandas · NumPy · Scikit-Learn · Matplotlib · Seaborn · Streamlit

## ▶️ Run Locally

```bash
git clone https://github.com/rishadptgit/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
pip install -r requirements.txt
streamlit run app.py
```

## 👤 Author

**Rishad PT** · [LinkedIn](https://linkedin.com/in/rishadpt) · [GitHub](https://github.com/rishadptgit) · rishadpt49@gmail.com
