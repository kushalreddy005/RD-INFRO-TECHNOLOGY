#Machine Learning Model for Anomaly Detection 

#1.importing libraries-pandas,os
import pandas as pd

#import os
#to return loc of folder where  python is ruuning 
#print(os.getcwd())

#2.to read the dataset
data=pd.read_csv("Dataset/creditcard.csv")
#3.to verify 
print(data.head(10))
#4.to  summarize the data 
print(data.info())
#5.to display shape of data
print(data.shape)
#6.to display column names
print(data.columns)
#7.to check each value if missing and count missing value
print(data.isnull().sum())

#check the distribution of the target var
print(data["Class"].value_counts())
#to seperate features and target var
a=data.drop("Class",axis=1)
b=data["Class"]
#to display the shapr of features and target var
print(a.shape)
print(b.shape)

#import isolation forest model
from sklearn.ensemble import IsolationForest 
#creating the model
model=IsolationForest(
    n_estimators=100,
    contamination=0.0017,
    random_state=42
)
#training the model
model.fit(a)
#predict anomalies
predictions=model.predict(a)
#convert predictions
predictions=[1 if pred==-1 else 0 for pred in predictions]

#importing evaluation metrics
from sklearn.metrics import confusion_matrix,classification_report
#display the confusion matrix
print(confusion_matrix(b,predictions))
#display classification report 
print(classification_report(b,predictions))