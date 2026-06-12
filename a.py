import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import pickle
path=r"D:\PersonalDrives\Kharthik\heardisease app"

st.title("Heart Disease Classification using ML")

txt=st.text_input("Enter your Age")
gender = st.selectbox("Enter your gender",["Male","Female"])
bloodpressure=st.text_input("Enter Blood Pressure")
CholesterolLevel=st.text_input("Enter Cholesterol Level")
ExerciseHabits=st.selectbox("Choose Exercise Habits",["High","Medium","Low"])
Smoking=st.selectbox("Smoking Habit",["Yes","No"])
FamilyHeartDisease=st.selectbox("Family Heart Disease",["Yes","No"])
Diabetes=st.selectbox("Diabetes",["Yes","No"])
BMI=st.text_input("Enter the BMI")
HighBloodPressure=st.selectbox("High Blood Pressure",["Yes","No"])
LowHDLCholesterol=st.selectbox("Low HDL Cholesterol",["Yes","No"])
HighLDLCholesterol=st.selectbox("High LDL Cholesterol",["Yes","No"])
AlcoholConsumption=st.selectbox("Alcohol Consumption",["Low","Medium","High"])
StressLevel=st.selectbox("Stress Level",["Low","Medium","High"])
SleepHours=st.text_input("Sleep Hours")
SugarConsumption=st.selectbox("Sugar Consumption",["Low","Medium","High"])
TriglycerideLevel=st.text_input("Triglyceride Level")
FastingBloodSugar=st.text_input("Fasting Blood Sugar")
CRPLevel=st.text_input("CRP Level")
HomocysteineLevel=st.text_input("Homocysteine Level")
ml=st.selectbox("Choose Machine Learning Model",["LR","kNN","DT","RF","SVM"])
but=st.button("Check Results")

if but:
    #				
    v={}
    v["Age"]=txt
    v["Gender"]=gender
    v["Blood Pressure"]=bloodpressure
    v["Cholesterol Level"]=CholesterolLevel
    v["Exercise Habits"]=ExerciseHabits
    v["Smoking"]=Smoking
    v["Family Heart Disease"]=FamilyHeartDisease
    v["Diabetes"]=Diabetes
    v["BMI"]=BMI
    v["High Blood Pressure"]=HighBloodPressure
    v["Low HDL Cholesterol"]=LowHDLCholesterol
    v["High LDL Cholesterol"]=HighLDLCholesterol
    v["Alcohol Consumption"]=AlcoholConsumption
    v["Stress Level"]=StressLevel
    v["Sleep Hours"]=SleepHours
    v["Sugar Consumption"]=SugarConsumption
    v["Triglyceride Level"]=TriglycerideLevel
    v["Fasting Blood Sugar"]=FastingBloodSugar
    v["CRP Level"]=CRPLevel
    v["Homocysteine Level"]=HomocysteineLevel


    a=pd.read_csv(r"D:\PersonalDrives\Kharthik\heardisease app\heart_disease.csv")
    map_gender={"Male":1,"Female":0}
    map_yesno={"Yes":1,"No":0}
    map_hml={"High":2,"Medium":1,"Low":0}
    a["Gender"]=a["Gender"].map(map_gender).fillna(0)
    a["Exercise Habits"]=a["Exercise Habits"].map(map_hml).fillna(0)
    a["Smoking"]=a["Smoking"].map(map_yesno).fillna(0)
    a["Family Heart Disease"]=a["Family Heart Disease"].map(map_yesno).fillna(0)
    a["Diabetes"]=a["Diabetes"].map(map_yesno).fillna(0)
    a["High Blood Pressure"]=a["High Blood Pressure"].map(map_yesno).fillna(0)
    a["Low HDL Cholesterol"]=a["Low HDL Cholesterol"].map(map_yesno).fillna(0)
    a["High LDL Cholesterol"]=a["High LDL Cholesterol"].map(map_yesno).fillna(0)
    a["Alcohol Consumption"]=a["Alcohol Consumption"].map(map_hml).fillna(0)
    a["Stress Level"]=a["Stress Level"].map(map_hml).fillna(0)
    a["Sugar Consumption"]=a["Sugar Consumption"].map(map_hml).fillna(0)
    a["Heart Disease Status"]=a["Heart Disease Status"].map(map_yesno).fillna(0)


    a=a.fillna(a.mean())

    X=a.iloc[:,:-1].values 
    y=a.iloc[:,-1].values
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test= train_test_split(X,y, train_size=0.8, random_state=0)
    from sklearn.preprocessing import StandardScaler
    sc=StandardScaler()
    X_train=sc.fit_transform(X_train) #fit, transform

    model=ml
    import numpy as np
    import pickle
    path=r"D:\PersonalDrives\Kharthik\heardisease app"
    with open(r"{0}\{1}.pickle".format(path,model),"rb") as f:
        i=pickle.load(f)
    a=pd.DataFrame([v])

    a["Gender"]=a["Gender"].map(map_gender).fillna(0)
    a["Exercise Habits"]=a["Exercise Habits"].map(map_hml).fillna(0)
    a["Smoking"]=a["Smoking"].map(map_yesno).fillna(0)
    a["Family Heart Disease"]=a["Family Heart Disease"].map(map_yesno).fillna(0)
    a["Diabetes"]=a["Diabetes"].map(map_yesno).fillna(0)
    a["High Blood Pressure"]=a["High Blood Pressure"].map(map_yesno).fillna(0)
    a["Low HDL Cholesterol"]=a["Low HDL Cholesterol"].map(map_yesno).fillna(0)
    a["High LDL Cholesterol"]=a["High LDL Cholesterol"].map(map_yesno).fillna(0)
    a["Alcohol Consumption"]=a["Alcohol Consumption"].map(map_hml).fillna(0)
    a["Stress Level"]=a["Stress Level"].map(map_hml).fillna(0)
    a["Sugar Consumption"]=a["Sugar Consumption"].map(map_hml).fillna(0)

    if i.predict(sc.transform(a.iloc[:,:].values))==0:
        st.write("The person is safe from Heart Disease")
    else:
        st.write("The Person is having Heart Disease")