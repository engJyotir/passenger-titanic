import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
model = load_model('model.h5')   
import pickle
st.title("Passenger Survival chance")

pclass = st.slider("Enter the class for the user", 1,3)
sex = st.selectbox("Enter the gender", ['male','female'])
sibsp = st.slider("Enter the pass sib or spouse", 1,8)
parch = st.slider("Enter the pass parent  or child", 1,3)
fare = st.number_input('Enter the fare of passenger')
embarked = st.selectbox("enter the journey it started", ['Southamption','Chebourg','Queenstown'])

data = pd.DataFrame([{'Pclass': pclass, 'Sex': sex,'SibSp': sibsp, 'Parch' : parch, 'Fare' : fare, 'Embarked': embarked}])

with open('label_encoder.pkl','rb') as file:
    label = pickle.load(file)

with open('onehot_encoder.pkl','rb') as file:
    onehot = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

data['Sex'] = label.transform(data['Sex'])

embarked = onehot.transform(data[['Embarked']])
embarked = pd.DataFrame(embarked, columns=onehot.get_feature_names_out())

data = pd.concat([data.drop(columns=['Embarked']),embarked], axis=1)


data[['Pclass','Sex','SibSp','Parch','Fare']] = scaler.transform(data[['Pclass','Sex','SibSp','Parch','Fare']])

y = model.predict(data)
y = y[0][0]
def Chance(y):
    if y>0.5:
        return 'passenger survive'
    else:
        return 'passenger dead'
    
if st.button('predict survival chance'):
    st.write('probab of survival ',y)
    st.write(Chance(y))

