import numpy as np
import pandas as pd
import pickle as pk
import streamlit as st
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "house.pkl")
data_path = os.path.join(BASE_DIR, "rooms.csv")
model=pk.load(open(model_path,'rb'))
dataset= pd.read_csv(data_path )
st.header('🏠House price pridictor for USA')
bedrooms=st.slider('No of Badroom',1,8)
bathrooms=st.slider('No of Bathrooms',1,6)
sqft_living=st.slider('Area of sqft_living',0,7000)
sqft_lot=st.slider('Area of sqft_lot',4000,50000)
floors=st.slider('No of floors',1,4)
# st.slider('waterfront',0,0.25)
view=st.slider('No of view',0,4)
condition=st.slider('condition',1,5)
sqft_above=st.slider('sqft_above',0,5000)
sqft_basement=st.slider('sqft_basement',0,2200)
yr_built=st.slider("yr_built",1999,2026)
yr_renovated=st.slider("yr_renovated",2000,2017)
city=st.selectbox('city',dataset['city'].unique())
statezip=st.selectbox('statezip',dataset['statezip'].unique())
if st.button("predict"):
    input_data_model=pd.DataFrame([[
    bedrooms,bathrooms,sqft_living,sqft_lot,floors,view,condition,sqft_above,sqft_basement,yr_built,yr_renovated,city,statezip
    ]],columns=["bedrooms","bathrooms"	,"sqft_living","sqft_lot","floors","view","condition","sqft_above","sqft_basement","yr_built","yr_renovated","city","statezip"])
    # st.write(input_data_model)

    input_data_model['city'].replace(['Shoreline', 'Seattle', 'Kent', 'Bellevue', 'Redmond',
       'Maple Valley', 'North Bend', 'Lake Forest Park', 'Sammamish',
       'Auburn', 'Des Moines', 'Bothell', 'Federal Way', 'Kirkland',
       'Issaquah', 'Woodinville', 'Normandy Park', 'Fall City', 'Renton',
       'Carnation', 'Snoqualmie', 'Duvall', 'Burien', 'Covington',
       'Inglewood-Finn Hill', 'Kenmore', 'Newcastle', 'Mercer Island',
       'Black Diamond', 'Ravensdale', 'Clyde Hill', 'Algona', 'Skykomish',
       'Tukwila', 'Vashon', 'Yarrow Point', 'SeaTac', 'Medina',
       'Enumclaw', 'Snoqualmie Pass', 'Pacific', 'Beaux Arts Village',
       'Preston', 'Milton'],[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44], inplace=True)
    def clean(value):
      value= value.split(' ')[1]
      return value
    input_data_model['statezip']= input_data_model['statezip'].apply(clean)
    input_data_model['statezip'] = input_data_model['statezip'].astype(int)
    house_price=model.predict(input_data_model)
    house_price_value = abs(house_price[0])  
    st.markdown('The price of the house in USA = '  +str( house_price_value))