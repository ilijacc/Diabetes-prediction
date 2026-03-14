import pandas as pd 
from sklearn.metrics import accuracy_score,mean_absolute_error,confusion_matrix
from sklearn.linear_model import LinearRegression
from xgboost import XGBRFClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

df= pd.read_csv("diabetes.csv")

cols= pd.Series(['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age'])

quoted_cols= cols.apply(lambda x: f'"{x}"')

result= ",".join(quoted_cols)
print(result)

X= df[["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]]
y=df["Outcome"]

num_features= X.columns.tolist()

X_train,X_test,y_train,y_test = train_test_split(
    X,y, random_state=42,test_size=0.8
)

preproces=ColumnTransformer([
    ('num', SimpleImputer(strategy='median'),num_features)
])

pipeline= Pipeline(steps=[
    ('preperoces', preproces),
    ('model', XGBRFClassifier())
])


pipeline= pipeline.fit(X_train,y_train)     

y_pred=pipeline.predict(X_test)

print("Accuracy: ", accuracy_score)
print("MSE: ", mean_absolute_error)

model=pipeline.named_steps['model']

importance= pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_

}).sort_values(by='Importance', ascending=False)

print(importance)

from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

fig=plt.figure(figsize=(10,7))
ax=fig.add_subplot(111,projection='3d')


ax.scatter(
    X_test['Age'],
    X_test['Glucose'],
    c= X_test['Insulin'],
    cmap= 'coolwarm',
    alpha= 0.7
)

ax.set_xlabel("Age")
ax.set_ylabel("Glucose")
ax.set_zlabel("Predicted risk")
ax.set_title("3D dijagram")

plt.show()

import seaborn as sns

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
sns.scatterplot(
    x=X_test['Age'],
    y= y_pred,
    hue=X_test['Glucose']
)

palete='coolwarm'

plt.xlabel("Age")
plt.ylabel("Preiction")
plt.title("Predikcija sa godinama")
plt.show()


# 8. VIZUELIZACIJA: Matrica konfuzije
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Nema Dijabetes', 'Ima Dijabetes'], 
            yticklabels=['Nema Dijabetes', 'Ima Dijabetes'])
plt.ylabel('Stvarna vrednost')
plt.xlabel('Predviđena vrednost')
plt.title('Matrica konfuzije - Rezultati testiranja')
plt.show()

# 1. Uzimamo važnost obeležja iz istreniranog modela unutar pipeline-a
# 'model' je naziv koji smo dali XGBClassifier-u u pipeline-u
importances = pipeline.named_steps['model'].feature_importances_

# 2. Sparujemo procente sa imenima kolona
# num_features je tvoja lista simptoma (ili X.columns)
feature_importance_df = pd.DataFrame({
    'Feature': num_features,
    'Importance': importances * 100  # Pretvaramo u procente
})

# 3. Sortiramo da najvažniji budu na vrhu i uzmemo top 10
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False).head(10)

# 4. Crtanje dijagrama
plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='skyblue')
plt.xlabel('Važnost u procentima (%)')
plt.ylabel('Simptomi')
plt.title('Top 10 najvažnijih simptoma za dijagnozu')
plt.gca().invert_yaxis()  # Da najvažniji bude na vrhu
plt.show()