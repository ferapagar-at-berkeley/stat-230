import pandas as pd

data = pd.read_csv("treaty.csv")
covs = ["shift_left", "flexible", "regnorm", "gdpgrow","resgdp", "bopgdp", 
    "useimfcr", "surveil", "univers","resvol", "totvol", "tradedep", 
    "military", "termlim", "parli", "lastrest", "lastrest2", "lastrest3"]

Xa = data[covs + ['art8']]
y = data['restrict']

import statsmodels.api as sm

model = sm.Logit(y, sm.add_constant(Xa)).fit()
print(model.summary())