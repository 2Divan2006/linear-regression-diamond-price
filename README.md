# Task 3: Linear Regression - Diamond Price Prediction

**AI & ML Internship - Task 3.** Simple and multiple linear regression with scikit-learn, pandas and matplotlib, going beyond a basic fit to check the model's assumptions, diagnose multicollinearity and fix a violated assumption.

**Dataset:** the classic *Diamonds* dataset (ggplot2; loaded from the `seaborn-data` repo). 53,940 diamonds with `carat`, `cut`, `color`, `clarity`, `depth`, `table`, `x`, `y`, `z` and the target `price` (USD). It is a good regression test case because price is right-skewed, relationships are curved, and the physical dimensions are almost perfectly correlated.

## Workflow
1. **Preprocess:** removed 146 duplicates and 22 impossible rows (zero dimensions, extreme entry errors), leaving 53,772 rows and no missing values. One-hot encoded `cut`, `color` and `clarity` (baselines: Fair, J, I1 = worst grade, so each coefficient reads "vs the worst grade").
2. **Split:** 80/20 train/test (43,017 / 10,755), `random_state=42`.
3. **Fit** `sklearn.linear_model.LinearRegression` four ways (below).
4. **Evaluate** on the held-out test set with MAE, MSE, RMSE and R², plus 5-fold shuffled cross-validation.
5. **Plot and interpret** the regression line, residuals, Q-Q plots, and coefficients.

## Results (test set, price in USD)

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| 1. Simple: `price ~ carat` | 1,001 | 2.33e6 | 1,528 | 0.850 |
| 2. Multiple: all features incl. x, y, z | 727 | 1.26e6 | 1,122 | 0.919 |
| 3. Multiple: x, y, z dropped (high VIF) | 798 | 1.32e6 | 1,147 | 0.915 |
| 4. **Log-log multiple:** `log(price) ~ log(carat) + cut + color + clarity + depth + table` | **399** | **6.73e5** | **820** | **0.957** (0.982 in log space) |

Model 4's predictions are converted back to dollars with Duan's smearing correction. 5-fold CV R²: Model 3 = 0.916 ± 0.003, Model 4 = 0.983 ± 0.001 (log space), so the results are stable and not a lucky split.

Simple model: `price = -2,271 + 7,785 x carat`. Each extra carat adds about $7,785 on average, but the line misses the curve (see plots), and it even predicts negative prices for very small stones.

## Key findings

**1. Assumption check: plain price regression violates assumptions.** `04_assumption_diagnostics.png` shows curved, fanning-out residuals (non-linearity and heteroscedasticity) and heavy-tailed errors (Q-Q plot). Taking logs of price and carat straightens the relationship, greatly reduces the fanning of the residuals and makes most of the residual distribution close to normal, although a few extreme outliers remain in the tails and some faint structure is still visible in the residual plot. Test MAE roughly halves (798 to 399).

**2. Multicollinearity.** `x`, `y` and `z` (physical dimensions) have VIF of about 565, 599 and 378 and are almost perfectly correlated with `carat` (weight). In Model 2 their coefficients take opposite signs (x = -1,635, y = +1,597, z = -1,902) which is not physically meaningful, a classic sign of unstable coefficients. Dropping them costs only 0.004 R² but makes the coefficients interpretable. Model 2's slightly higher R² should therefore not be preferred. (The remaining high-ish VIFs of 10 to 15 are between dummy variables of the same categorical feature and are expected.)

**3. Coefficient interpretation (Model 4).** All effects are holding the other features fixed.
- **Carat elasticity = 1.88:** a 1% heavier diamond is about 1.9% more expensive, so price grows faster than weight.
- **Clarity is the biggest quality driver:** IF is about +203% vs I1, VS2 +109%, SI1 +80%.
- **Color:** D (best) about +66% vs J (worst); G +42%.
- **Cut matters least:** Ideal about +17.5% vs Fair.
- `depth` and `table` are practically zero (under 0.1% per unit).

## Figures (PNG files in this repo)
| File | Shows |
|---|---|
| `01_eda.png` | Price skew, effect of log transform, price vs carat |
| `02_correlation.png` | Correlation matrix |
| `03_simple_regression_line.png` | Simple regression line (price vs carat) |
| `04_assumption_diagnostics.png` | Residuals, Q-Q and histogram: Model 3 vs Model 4 |
| `05_actual_vs_predicted.png` | Actual vs predicted, Model 3 vs Model 4 |
| `06_loglog_regression_line.png` | Regression line after log transform |
| `07_coefficient_effects.png` | % price effect of each grade |

Full console output of the run: `console_output.txt`.

Tables: `model_comparison.csv`, `coefficients_log_model.csv`, `vif_all_features.csv`, `vif_reduced_features.csv`, `metrics.json`.

## How to run
```bash
pip install -r requirements.txt
python linear_regression.py      # regenerates every figure and table
```

## Limitations
- Linear regression on graded categories assumes additive effects; interactions (e.g. carat x clarity) and tree-based models would likely improve accuracy further.
- The data is observational, so coefficients describe associations in this dataset, not causal effects.
- Smearing corrects retransformation bias on average but is not exact for every price range.

## Interview questions

**1. What assumptions does linear regression make?** Linearity, independent errors, constant error variance (homoscedasticity), approximately normal residuals (for inference), no severe multicollinearity, and no overly influential outliers. In this project, raw price violated linearity and homoscedasticity, and the log transform fixed most of it.

**2. How do you interpret the coefficients?** The expected change in the target per one-unit increase in a feature, holding the others constant; for dummy variables, the difference vs the baseline category. In a log-log model the coefficient on a logged feature is an elasticity (carat = 1.88), and for a dummy `exp(b) - 1` is the % price difference.

**3. What is R² and why does it matter?** The share of target variance explained: 1 - SS_res/SS_tot. Here, 0.957 means the log-log model explains about 96% of price variance on unseen data. It never decreases when features are added, so use test-set or adjusted R². It does not show whether assumptions hold: Model 3 has a respectable 0.915 while its residuals are clearly misbehaved.

**4. When would you prefer MSE over MAE?** When large errors are disproportionately costly, since MSE squares them, and for smooth optimization. MAE is more robust to outliers and is in the target's own units (typical error of $399 is easy to explain). Reporting both, as here, is good practice.

**5. How do you detect multicollinearity?** Correlation matrix, VIF (above about 5 to 10 is a concern), sign-flipping or unstable coefficients, large coefficient changes when features are added or dropped. Here VIF of about 600 for `x`/`y` exposed the problem, confirmed by their opposite-sign coefficients. Fix: drop or combine features, Ridge, or PCA.

**6. Simple vs multiple regression?** Simple uses one predictor (`price ~ carat`, R² 0.850); multiple uses several and estimates each effect while controlling for the others (R² 0.915 to 0.957).

**7. Can linear regression be used for classification?** Technically, by thresholding outputs, but it can output values outside [0, 1], is sensitive to outliers and violates error assumptions. Use logistic regression instead. (Even in this regression task, the linear model produced impossible negative prices, a similar bounded-output issue.)

**8. What happens if assumptions are violated?** Estimates can be biased or inefficient and standard errors, p-values and confidence intervals unreliable. Non-linearity causes systematic error, heteroscedasticity breaks standard errors, and multicollinearity makes coefficients unstable. Remedies: transformations (as with the log here), added terms, robust standard errors, regularization, or a different model.
