# =============================================================================
# RCA CIE 2 – Activity 1: Multiple Linear Regression
# Dataset: Medical Insurance Personal Costs (Public GitHub CSV)
# Target: charges (Annual medical bill in USD)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

# -----------------------------------------------------------------------------
# Step 1: Select a dataset
# -----------------------------------------------------------------------------
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url)

print("=== STEP 1: DATASET LOADED ===")
print("Shape:", df.shape)
print(df.head())

# -----------------------------------------------------------------------------
# Step 2: Inspect and clean the data
# -----------------------------------------------------------------------------
print("\n=== STEP 2: DATA INSPECTION & CLEANING ===")
print("Data types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates().copy()

# Convert binary categorical columns to numeric for Multiple Linear Regression
df["smoker_num"] = df["smoker"].map({"yes": 1, "no": 0})
df["sex_num"] = df["sex"].map({"male": 1, "female": 0})

features = ["age", "bmi", "children", "smoker_num", "sex_num"]
target = "charges"

data = df[features + [target]].dropna().copy()
print("Shape after cleaning:", data.shape)

# -----------------------------------------------------------------------------
# Step 3: Visualise the relationships
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for feature, ax in zip(features, axes.ravel()):
    ax.scatter(data[feature], data[target], alpha=0.35, s=15, color="teal")
    ax.set(title=f"{feature} vs {target}", xlabel=feature, ylabel="Charges (USD)")
axes.ravel()[-1].axis("off")
plt.tight_layout()
plt.show()

corr = data.corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Matrix - Medical Insurance")
plt.tight_layout()
plt.show()

print("\nFeature-target correlations:")
print(corr[target].drop(target).sort_values(key=abs, ascending=False))

# -----------------------------------------------------------------------------
# Step 4: Manual calculation worksheet (6 observations, 2 features: age & bmi)
# -----------------------------------------------------------------------------
print("\n=== STEP 4: MANUAL CALCULATION WORKSHEET ===")
sample = data[["age", "bmi", target]].sample(n=6, random_state=7).reset_index(drop=True)
X1 = sample["age"].to_numpy(dtype=float)
X2 = sample["bmi"].to_numpy(dtype=float)
y_small = sample[target].to_numpy(dtype=float)
X_small = np.column_stack([np.ones(len(sample)), X1, X2])

XTX = X_small.T @ X_small
XTy = X_small.T @ y_small
b_manual = np.linalg.solve(XTX, XTy)

print("XTX:\n", XTX)
print("XTy:\n", XTy)
print("Solved coefficients [b0, b1, b2]:", b_manual)

y_small_pred = X_small @ b_manual
sample["Predicted"] = y_small_pred
sample["Residual"] = y_small - y_small_pred
print("\nWorksheet Table:\n", sample)

# -----------------------------------------------------------------------------
# Step 5: Fit the models using scikit-learn (80:20 split)
# -----------------------------------------------------------------------------
print("\n=== STEP 5: FIT MODELS ===")
X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Best single feature from training set
train_corr = X_train.join(y_train).corr()[target].drop(target)
best_feature = train_corr.abs().idxmax()
print("Best single feature:", best_feature)

single_model = LinearRegression().fit(X_train[[best_feature]], y_train)
multi_model = LinearRegression().fit(X_train, y_train)

# Verify manual calculation
verify_model = LinearRegression().fit(sample[["age", "bmi"]], y_small)
lib_coefs = np.array([verify_model.intercept_, *verify_model.coef_])
print("Max diff (Manual vs Library):", np.max(np.abs(b_manual - lib_coefs)))

# -----------------------------------------------------------------------------
# Step 6: Interpret the equation & standardised coefficients
# -----------------------------------------------------------------------------
print("\n=== STEP 6: EQUATION & STANDARDISED COEFFICIENTS ===")
eq = f"charges = {multi_model.intercept_:,.2f}"
for name, coef in zip(features, multi_model.coef_):
    eq += f" + ({coef:,.2f} * {name})"
print(eq)

X_train_std = (X_train - X_train.mean()) / X_train.std(ddof=0)
y_train_std = (y_train - y_train.mean()) / y_train.std(ddof=0)
std_model = LinearRegression().fit(X_train_std, y_train_std)

std_df = pd.DataFrame({
    "Feature": features,
    "Raw Coefficient": multi_model.coef_,
    "Standardised Coefficient": std_model.coef_
})
print(std_df.sort_values("Standardised Coefficient", key=abs, ascending=False))

# -----------------------------------------------------------------------------
# Step 7: Generate and compare predictions
# -----------------------------------------------------------------------------
y_pred_single = single_model.predict(X_test[[best_feature]])
y_pred_multi = multi_model.predict(X_test)

comparison = pd.DataFrame({
    "Actual (USD)": y_test.values,
    "Single-Feature Pred": y_pred_single,
    "Multiple-Feature Pred": y_pred_multi
}).head(10)
print("\n=== STEP 7: SAMPLE PREDICTIONS ===")
print(comparison)

# -----------------------------------------------------------------------------
# Step 8: Evaluate the models
# -----------------------------------------------------------------------------
def regression_metrics(actual, predicted, p):
    n = len(actual)
    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    return [mae, mse, rmse, r2, adj_r2]

metrics = pd.DataFrame(
    [
        regression_metrics(y_test, y_pred_single, 1),
        regression_metrics(y_test, y_pred_multi, len(features))
    ],
    index=["Single-Feature Model", "Multiple-Feature Model"],
    columns=["MAE (USD)", "MSE", "RMSE (USD)", "R2", "Adjusted R2"]
)
print("\n=== STEP 8: EVALUATION METRICS ===")
print(metrics.round(3))

# -----------------------------------------------------------------------------
# Step 9: Residual analysis & VIF
# -----------------------------------------------------------------------------
residuals = y_test - y_pred_multi
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

axes[0].scatter(y_pred_multi, residuals, alpha=0.35, s=15, color="purple")
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set(title="Residuals vs Predicted", xlabel="Predicted", ylabel="Residual")

axes[1].hist(residuals, bins=30, edgecolor="black", color="skyblue")
axes[1].set(title="Residual Histogram", xlabel="Residual", ylabel="Frequency")

axes[2].scatter(y_test, y_pred_multi, alpha=0.35, s=15, color="green")
low, high = min(y_test.min(), y_pred_multi.min()), max(y_test.max(), y_pred_multi.max())
axes[2].plot([low, high], [low, high], "r--")
axes[2].set(title="Predicted vs Actual", xlabel="Actual", ylabel="Predicted")

plt.tight_layout()
plt.show()

vif_data = pd.DataFrame({
    "Feature": features,
    "VIF": [variance_inflation_factor(X_train.to_numpy(), i) for i in range(len(features))]
})
print("\n=== STEP 9: VIF TABLE ===")
print(vif_data.sort_values("VIF", ascending=False).round(2))

# -----------------------------------------------------------------------------
# Step 10: Predict a new example
# -----------------------------------------------------------------------------
new_example = pd.DataFrame([{
    "age": 35, "bmi": 28.5, "children": 2, "smoker_num": 0, "sex_num": 1
}])
pred_val = multi_model.predict(new_example)[0]
print("\n=== STEP 10: NEW EXAMPLE PREDICTION ===")
print(new_example)
print(f"Predicted Annual Medical Charges: ${pred_val:,.2f}")