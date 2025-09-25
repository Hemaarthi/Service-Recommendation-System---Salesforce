# save as make_dataset.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

np.random.seed(42)
n = 2000
industries = ['Finance','Retail','Healthcare','Manufacturing','Technology']
locations = ['Chennai','Bengaluru','Hyderabad','Mumbai','Delhi']
services = ['Consulting','Premium Support','Onboarding','Self-Service','Custom Integration']

df = pd.DataFrame({
    'Industry': np.random.choice(industries, n),
    'Location': np.random.choice(locations, n),
    'NumberOfEmployees': np.random.randint(1,2000, n),
})

# fake rule for target — for demo only; replace with real labels later
def rule(row):
    if row['Industry']=='Technology' and row['NumberOfEmployees']>100: return 'Premium Support'
    if row['Industry']=='Retail' and row['Location']=='Chennai': return 'Onboarding'
    if row['NumberOfEmployees']<10: return 'Self-Service'
    return np.random.choice(services)

df['Service'] = df.apply(rule, axis=1)

df.to_csv('dummy_leads.csv', index=False)
print("Saved dummy_leads.csv (n=%d)"%len(df))
