# Statistical-Methods-for-Machine-Learning
# Stock Price Time-Series Forecasting & Statistical Modeling (QCOM)

This repository contains the first assignment for the **Statistical Methods of Machine Learning** course. The project focuses on building, evaluating, and comparing statistical regression and dimensionality reduction techniques to forecast the monthly average closing stock price of **Qualcomm Incorporated (QCOM)**, culminating in a recursive multi-step forecast for December 2025 and January 2026.

## Methodology & Workflow

1. **Data Acquisition & Preprocessing (`data_acquisition.ipynb`, `daily_QCOM.csv`):**
   Historical daily trading data for QCOM—including `open`, `high`, `low`, `close`, and trading `volume` starting from November 1995—was retrieved via the Alpha Vantage API. To reduce daily market noise and lower data dimensionality, the daily time series was resampled to monthly averages (`QCOM_monthly.csv`).

2. **Feature Engineering (`QCOM_monthly_with_lags.csv`):**
   Because stock prices exhibit strong temporal autocorrelation, lagged features of order $t-1$ and $t-2$ were engineered across all five base variables (`open`, `high`, `low`, `close`, `volume`). After dropping the initial rows containing missing lag values, the final dataset consists of 14 input features predicting the current monthly `close` price.

3. **Train / Validation Split:**
   To preserve chronological order and prevent data leakage, the dataset was split temporally into a training set covering all historical months up to **December 2024** (300 monthly observations) and a validation set covering the available months of **2025** (11 monthly observations through November 2025).

4. **Regression & Regularization Models:**
   * **Baseline Linear Regression:** Fitted on the 14 lagged and contemporaneous features, establishing a strong baseline validation Mean Squared Error (MSE) of **0.0823**.
   * **Polynomial Regression & Regularization:** Polynomial feature expansions of degrees 1 through 3 were evaluated alongside **Ridge ($L_2$)** ($\alpha \in \{0.01, 0.1, 1, 10, 100\}$) and **Lasso ($L_1$)** ($\alpha \in \{0.001, 0.01, 0.1, 1\}$) regularization. Higher-degree polynomials (degrees 2 and 3) introduced severe overfitting due to feature explosion, Ridge matched the linear stability without outperforming the baseline, and aggressive Lasso penalties degraded accuracy by discarding informative predictors.

5. **Dimensionality Reduction & Feature Selection:**
   * **Principal Component Analysis (PCA):** Projecting the feature space onto 3 principal components yielded an MSE of **4199.81**, confirming that unsupervised variance-maximizing transformations disrupt scale-sensitive and temporal relationships in unscaled financial time series.
   * **Correlation-Based Feature Selection (CFS):** Selecting the top 5 features most correlated with the target variable improved validation MSE to **0.0662**.
   * **Wrapper Method (RFECV):** Recursive Feature Elimination with 5-fold cross-validation achieved the lowest validation MSE of **0.0654**, demonstrating that a compact, targeted subset of features outperforms the full multicollinear feature set.

6. **Recursive Forecasting (December 2025 & January 2026):**
   An autoregressive linear model trained on the full historical series using `close_lag1` and `close_lag2` was applied to generate out-of-sample forecasts. December 2025 was predicted directly from the last two observed monthly closes, and January 2026 was estimated recursively by feeding the December 2025 prediction back into the model as $t-1$:
   * **December 2025 Predicted Close:** `$155.23`
   * **January 2026 Predicted Close:** `$144.23`
