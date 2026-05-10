import statsmodels.api as sm
import pandas as pd

data = pd.read_csv('teengamb.csv')

y = data['gamble']
X = data.drop('gamble', axis=1)

# (a) Regression using sm
X = sm.add_constant(X) 
model = sm.OLS(y, X)
results = model.fit()
print(results.summary())

import numpy as np

# (b) Calculate the percentage of variation explained by the predictors
r_squared = results.rsquared
print(f"Percentage of variation explained by the predictors: {r_squared * 100:.6f}%")



# (c) Identify the observation with the largest residual
residuals = results.resid
max_res_idx = np.argmax(residuals)
print(f"Observation with largest residual: {max_res_idx}, Residual: {residuals[max_res_idx]:.4f}")


# (d) Compute the mean and median of the residuals.
mean_residual = np.mean(residuals)
median_residual = np.median(residuals)
print(f"Mean of residuals: {mean_residual:.4f}")
print(f"Median of residuals: {median_residual:.4f}")

mean_abs_residual = np.mean(np.abs(residuals))
median_abs_residual = np.median(np.abs(residuals))
print(f"Mean of absolute residuals: {mean_abs_residual:.4f}")
print(f"Median of absolute residuals: {median_abs_residual:.4f}")

# (e) Compute the correlation of the residuals with the fitted values.
fitted_values = results.fittedvalues
correlation = np.corrcoef(residuals, fitted_values)[0, 1]
print(f"Correlation of residuals with fitted values: {correlation:.4f}")
corr_abs = np.corrcoef(np.abs(residuals), fitted_values)[0, 1]
print(f"Correlation of absolute residuals with fitted values: {corr_abs:.4f}")
