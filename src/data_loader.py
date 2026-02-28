# %%
import pandas as pd
def Data_clean(filepath):
# %%
    data=pd.read_csv(filepath)
    # %%
    data.head()
    # %%
    data['TotalCharges']=pd.to_numeric(data['TotalCharges'],errors='coerce')
    data.dropna(subset=['TotalCharges'],inplace=True)

    # %%
    data.drop(columns=['customerID'],inplace=True)
    data['Churn']=data['Churn'].map({'Yes':1,'No':0})

    # %%

    return data
    # %%
