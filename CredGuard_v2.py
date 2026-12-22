# CredGuard_v1_fix.py - HARDENED & SECURE VERSION
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import os

if not os.path.exists('models'): os.makedirs('models')

def generate_secure_data(n=80000):
    np.random.seed(42)
    # Balanced range for higher mathematical accuracy
    salary = np.random.randint(5000, 2000000, n)
    debt = np.random.randint(0, 1500000, n)
    credit_score = np.random.randint(300, 850, n) # Back to real-world FICO max
    
    amounts = []
    risks = [] 

    for i in range(n):
        # --- NET LIQUIDITY CALCULATION ---
        net_liquid = salary[i] - debt[i]
        dti = debt[i] / salary[i]
        
        # --- HARDENED SECURITY CHECKS ---
        # Rejection if: No leftover money, DTI > 45%, Poor Credit, or Poverty Income
        if net_liquid <= 0 or dti > 0.45 or salary[i] < 15000 or credit_score[i] < 580:
            final_amt = 0
            risk_tier = 2 # High Risk
        else:
            # AI processes on Net Liquidity (New Amount) instead of raw Salary
            # Base capacity is 80% of what's left after debt
            base_capacity = net_liquid * 0.8
            
            # Merit multipliers
            if credit_score[i] >= 740: mult = 1.0
            elif credit_score[i] >= 670: mult = 0.7
            else: mult = 0.3
            
            final_amt = base_capacity * mult
            risk_tier = 0 if credit_score[i] > 740 else 1

        amounts.append(max(0, round(final_amt, 2)))
        risks.append(risk_tier)

    return pd.DataFrame({'salary': salary, 'debt': debt, 'credit_score': credit_score, 'amt': amounts, 'risk': risks})

print("Training Hardened Model 'CredGuard_v1_Fixed'...")
df = generate_secure_data()
X = df[['salary', 'debt', 'credit_score']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pickle.dump(RandomForestRegressor(n_estimators=100, random_state=42).fit(X_scaled, df['amt']), open('models/model_amt.pkl', 'wb'))
pickle.dump(RandomForestClassifier(n_estimators=100, random_state=42).fit(X_scaled, df['risk']), open('models/model_risk.pkl', 'wb'))
pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
print("HARDENED MODEL READY")