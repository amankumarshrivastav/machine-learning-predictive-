# ==============================
# SHOPPING BEHAVIOR CLASSIFICATION PROJECT
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

# LOAD DATASET

df = pd.read_csv("C:/Users/Amrit Ranjan/OneDrive/Desktop/sem 5/power BI/dashboard 3rd/shopping_behavior_updated.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# DATA CLEANING
df.drop(columns=['Customer ID'], inplace=True)

# Check missing values
print(df.isnull().sum())

#  ENCODING CATEGORICAL DATA

le = LabelEncoder()

categorical_cols = df.select_dtypes(include='object').columns

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("Encoding Done")

# FEATURE SELECTION

X = df.drop('Frequency of Purchases', axis=1)
y = df['Frequency of Purchases']


# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# FEATURE SCALING

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# LOGISTIC REGRESSION
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

log_acc = accuracy_score(y_test, log_pred)
log_f1 = f1_score(y_test, log_pred, average='macro')

# KNN

knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

knn_acc = accuracy_score(y_test, knn_pred)
knn_f1 = f1_score(y_test, knn_pred, average='macro')

#DECISION TREE
dt = DecisionTreeClassifier(max_depth=6)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred, average='macro')


#RANDOM FOREST

rf = RandomForestClassifier(n_estimators=150, max_depth=8)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred, average='macro')

# NAIVE BAYES
nb = GaussianNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)

nb_acc = accuracy_score(y_test, nb_pred)
nb_f1 = f1_score(y_test, nb_pred, average='macro')

# MODEL COMPARISON
models = ['Logistic', 'KNN', 'Decision Tree', 'Random Forest', 'Naive Bayes']
#accuracies = [log_acc, knn_acc, dt_acc, rf_acc, nb_acc]

plt.figure(figsize=(8,4))
plt.bar(models, accuracies)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()

# BEST MODEL & CONFUSION MATRIX
best_model_index = np.argmax(accuracies)
best_model_name = models[best_model_index]

print("Best Model:", best_model_name)

best_predictions = [log_pred, knn_pred, dt_pred, rf_pred, nb_pred][best_model_index]

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
