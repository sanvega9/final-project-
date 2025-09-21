import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

sns.set()
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree

from sklearn.preprocessing import StandardScaler

from matplotlib import pyplot as plt
import plotly.express as px

# Define the fileG
Diabetes_inform = pd.read_csv("diabetes.csv", encoding='ISO-8859-2')

print(Diabetes_inform.head(10))
# Array display to user
Diabetes_Glucose = np.array(pd.read_csv('diabetes.csv')['Glucose'])
print(Diabetes_Glucose)

# display the bar diabetes
count = Diabetes_inform.Outcome.value_counts()
count.plot(kind='bar')
plt.legend()
plt.show()
plt.axes().plot(Diabetes_inform)
plt.show()
# diabetes accuracy
x = Diabetes_inform.drop(columns=['Outcome'])
y = Diabetes_inform['Outcome']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=Diabetes_inform.Outcome,
                                                    random_state=0)
ss = StandardScaler()
x_train = ss.fit_transform(x_train)
x_test = ss.transform(x_test)
print('X_train size: {}, X_test size: {}'.format(x_train.shape, x_test.shape))
scores = cross_val_score(RandomForestClassifier(n_estimators=20, random_state=0), x_train, y_train, cv=5)
print('Average Accuracy : {}%'.format(round(sum(scores) * 100 / len(scores)), 3))
# Display the outcome diabetes patients that has diabetes and who doesn't have diabetes.
sns.countplot(x='Outcome', data=Diabetes_inform)
plt.xlabel('Diabetic')
plt.ylabel('Count')
# YES OR NO question
plt.xticks([0, 1], ['No', 'Yes'])
plt.show()
# His display the graph
Diabetes_inform.hist(figsize=(15, 15))
plt.show()
# display the patient prediction plot
classifier = RandomForestClassifier(n_estimators=20, random_state=0)
classifier.fit(x_train, y_train)
y_pred = classifier.predict(x_test)
patient = confusion_matrix(y_test, y_pred)
print(patient)
plt.figure(figsize=(10, 7))
# Heatmap Confusion matrix for Random Forest Classifier Model - Test Set
p = sns.heatmap(patient, annot=True, cmap="Purples", fmt='g')
plt.title('Confusion matrix for Random Forest Classifier Model - Test Set')
plt.xlabel('Predicted Values')
plt.ylabel('Actual Values')
plt.show()
score_accuracy = round(accuracy_score(y_test, y_pred), 4) * 100
print("Accuracy on test set: {}%".format(score_accuracy))
Diabetes_inform.plot(kind='box', subplots=True, layout=(4, 4), sharex=False, sharey=False, figsize=(12, 12))
plt.show()

# Correlation Heatmap
corr = Diabetes_inform.corr()
f, ax = plt.subplots(figsize=(20, 9))
sns.heatmap(corr, vmax=8, annot=True)
plt.show()

sns.catplot(x="Pregnancies", y="Age", hue="Outcome", kind="box", data=Diabetes_inform)
plt.show()
fig = px.scatter(Diabetes_inform.query("Outcome==1"), x="Glucose", y="BloodPressure", size="Insulin",
                 color="Pregnancies", hover_name="Pregnancies", log_x=True, size_max=60)
fig.show()

fig = px.parallel_categories(Diabetes_inform, color="BloodPressure", color_continuous_scale=px.colors.sequential.deep)
fig.show()



def display_prediction(numeric_result):
    if numeric_result[0] == 0:
        print("\nPredict patient is not positive with diabetes")
    else:
        print("Predict patient its positive with diabetes")


# numeric_result
# feature diabetes
feature = Diabetes_inform[
    ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
# Labels Diabetes
Labels = Diabetes_inform[["Outcome"]]

clf = tree.DecisionTreeClassifier()
clf = clf.fit(feature, Labels)
# Predict from patient not positive with diabetes
result = clf.predict([[1, 85, 66, 29, 0, 26.6, 0.351, 31]])
display_prediction(result)
# Predict from patient its positive with diabetes
result = clf.predict([[0, 118, 84, 47, 230, 45.8, 0.551, 31]])
display_prediction(result)
# Ask the user information analyze if they have diabetes
print("\n\t*** Analyze data sets toward a patient that has diabetes and a patients doesn't have diabetes")
Pregnancies = input("Number of time Pregnant?")
Glucose = input("How much Glucose you have?")
BloodPressure = input("How much Blood pressure you have?")
SkinThickness = input("How much Skin fold thickness?")
Insulin = input("Serum Insulin?")
BMI = input("Body mass index?")
DiabetesPedigreeFunction = input("Diabetes pedigree function?")
Age = input("How old are you?")
# its display the prediction toward the question was answer will predict it
result = clf.predict(
    [[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]])
display_prediction(result)

# current_image = Image.open("20051020_43808_0100_PP.png")

# current_image.show()


def patients_diabetes():
    # csv diabetes_data_upload.csv
    diabetes_data = pd.read_csv('diabetes_data_upload.csv')
    # Display data set
    print(diabetes_data.head())
    # Display data set shape
    print(diabetes_data.shape)

    patients_diabetes()

