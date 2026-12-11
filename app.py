import streamlit as st 
import pandas as pd 
import joblib 
import numpy as np
 
 #load pre_train mmodel
model=joblib.load('house_model.pkl')
all_features=joblib.load("all_feat.pkl")

st.title("House price prediction App")
st.write("Enter the details of the house to predict its price.")

 #input fields for user to enter house feature
lot_area=st.number_input("Lot Area (in square feet):",min_value=0,value=5000)
overall_qual=st.number_input("Overall Quality(1-10):" ,min_value=1,max_value=10,value=7)
year_built=st.number_input("Years Built:",min_value=1800,max_value=2024,value=2000)
total_bsmt_sf=st.number_input("Total Basment Area (in square feet):",min_value=0,value=1000)

 #Create a dataframe with the input feature 
user_input={
    'Lot Area':lot_area,
    'Overall Qual':overall_qual,
    'Year Built':year_built,
    'Total Bsmt SF':total_bsmt_sf
 }
input_df=pd.DataFrame(np.zeros((1,len(all_features))),columns=all_features)

for key, value in user_input.items():
    if key in input_df.columns:
        input_df[key]=value
    
if st.button("Predict Price"):
    try:
        predicted_price=model.predict(input_df)[0]
        st.success(f"the predict house price is: ${predicted_price:,.2f}")
    except Exception as e:
        st.error(f"An error occurred during prediction : {0}")            