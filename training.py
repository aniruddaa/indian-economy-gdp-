#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib 


# In[3]:


#data colle3ction 

economy=pd.read_csv('india_macro_worldbank.csv')


# In[4]:


#data observation

economy


# In[5]:


#find infromation from data


# In[6]:


economy.info()


# In[7]:


economy.shape


# In[8]:


economy.describe() # statastical information 


# In[9]:


economy.isnull().sum()


# In[10]:


economy.duplicated().sum()


# In[11]:


#eda exploratory data anlysis 
economy.groupby('year')['gdp_usd'].sum().plot()


# In[12]:


economy.groupby('year')['gdp_growth'].sum().plot()


# In[13]:


#feture enginering 


# In[14]:


economy['GNP']=economy['gdp_usd']+economy['imports_pct_gdp']-economy['exports_pct_gdp']


# In[15]:


economy.drop(columns=['cpi','unemployment','capital_formation','gov_consumption','current_account'],inplace=True)


# In[16]:


economy


# In[17]:


economy.groupby('year')['GNP'].sum().plot()


# In[18]:


x=economy[['year']]


# In[19]:


y=economy[['gdp_usd']]


# In[20]:


#data split in training and testing 

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,shuffle=False)


# In[21]:


x_train


# In[22]:


x_test


# In[23]:


y_train


# In[24]:


y_test


# In[25]:


#import model and start training

model=LinearRegression()


# 

# In[26]:


model.fit(x_train,y_train)


# In[27]:


model.predict(x_test)


# In[28]:


year=2027


# In[29]:


y_predict=model.predict(x)


# In[30]:


economy


# In[ ]:





# In[33]:


mae=mean_absolute_error(y,y_predict)


# In[35]:


mae


# In[34]:


joblib.dump(model,'economyr.pkl')


# In[ ]:





# In[43]:





# In[42]:





# In[ ]:




