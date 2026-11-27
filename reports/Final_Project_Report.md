# Predicting Hourly Bike-Sharing Demand

**Saint Cloud State University — CSCI 441-54**

**Instructor: Maninder Singh — Group 5 — Fall 2026**

**Project repository:** https://github.com/kirankadariya/CSCI-441-541_Project

## Project Team Members

- Kiran Kadariya: selected and processed the dataset; defined the experimental variables
- Karun K C: designed the experiment procedure and chronological data split
- Abdul Kabba: selected and configured the baseline, regression, and deep-learning models
- Ethan Lane: selected the evaluation metrics and analyzed the model results

## Introduction

Bike-sharing operators need to anticipate how many bicycles riders will rent at different times. Demand varies by hour, weekday, season, and weather, so a forecast can help operators plan maintenance and system capacity. This project predicts the total number of hourly rentals in Washington, D.C., using the UCI Bike Sharing Dataset. The original proposal compared conventional machine-learning methods. In response to instructor feedback that the project needed a deep-learning component, this final study adds a multilayer perceptron (MLP) and compares it with Linear Regression and Random Forest Regression.

The analysis addresses three research questions:

1. Which of Linear Regression, Random Forest, and a deep MLP predicts hourly rentals most accurately, measured by mean absolute error (MAE) and root mean squared error (RMSE)?
2. Does adding weather information improve predictions over calendar and time information alone?
3. Does the validation-selected model make larger errors during peak-demand hours than during non-peak hours?

The target is system-wide hourly rental count. This is a forecasting comparison, not a station-level availability or causal analysis. We use only information recorded for each hour and do not use the numbers of casual and registered riders as predictors because those components sum to the target.

## Background

Bike-sharing records pair demand with calendar and weather context. Fanaee-T and Gama (2014) introduced the UCI data in event-labeling research, highlighting contextual signals in mobility patterns. Although their work is not a regression benchmark, it motivates studying environmental and temporal information in this dataset.

Deep learning is also used for bike-demand forecasting. Alfian et al. (2026) evaluated an MLP for multi-step hourly forecasts on Seoul data, using recent counts and timestamps and comparing it with conventional algorithms. Their work motivates testing a neural network here, but its city, inputs, and forecast setup differ. We therefore compare the MLP and conventional regressors on identical features and chronological periods rather than assuming neural networks perform better.

## Experiment Design

We use the `hour.csv` file from the UCI Bike Sharing Dataset (Fanaee-T, 2013), containing 17,379 hourly observations from Washington, D.C., in 2011 and 2012. The response is `cnt`, total rentals. Calendar predictors are season, year, month, hour, holiday, weekday, and working-day status. The weather feature set adds weather situation, normalized temperature, perceived temperature, humidity, and wind speed. We exclude `instant` as an identifier and exclude `casual` and `registered` to prevent target leakage. The downloaded data had no missing values in the fields used.

The records are sorted chronologically and divided into 70% training, 15% validation, and 15% testing periods: 12,165 training rows, 2,607 validation rows, and 2,607 test rows. The validation period is used to select the model-and-feature combination with the lowest RMSE. After selection, each of the six pre-specified combinations is refit on the training and validation periods and evaluated on the latest, untouched test period.

The calendar-only Linear Regression model is the baseline. We compare Linear Regression, a Random Forest with 100 trees, and a feed-forward MLP using two hidden layers of 64 and 32 ReLU units. The MLP uses the Adam optimizer, a learning rate of 0.001, a batch size of 200, L2 regularization of 0.0001, and a maximum of 300 training iterations. A fixed random seed of 42 makes the stochastic models reproducible. Categorical predictors are one-hot encoded; weather measurements are standardized within each training fit. The MLP target is also standardized using only its fit period and inverse-transformed for predictions. Negative predictions are clipped to zero because rental counts cannot be negative. The preprocessing is fit within each training pipeline.

MAE summarizes the typical absolute error in rentals per hour. RMSE gives larger errors more weight. For the peak-hour analysis, we calculate mean rentals for each hour of day using training data only and define peak hours as those at or above the 75th percentile of these 24 hourly means. We report test MAE and RMSE separately for peak and non-peak observations for the model selected on validation. Experiments use Python 3.13.12, pandas 3.0.6, NumPy 2.5.3, and scikit-learn 1.9.1; the comparison script is included in the repository.

## Experiment Procedure

We downloaded `hour.csv` from UCI, checked required columns and missing values, and kept its chronological order. Each model pipeline learned preprocessing from training data and produced validation predictions. Validation RMSE selected a combination without using test results. We refit all six combinations on training plus validation data, evaluated each once on the test period, and compared the selected model's peak and non-peak test errors. The script writes metrics to `results/model_comparison.csv`.

## Results and Discussions

Table 1 reports held-out test performance. Lower MAE and RMSE indicate better predictions.

| Model | Features | Test MAE | Test RMSE |
|---|---|---:|---:|
| Linear Regression | Calendar only | 101.17 | 138.11 |
| Linear Regression | Calendar + weather | 94.54 | 129.54 |
| Random Forest | Calendar only | 63.87 | 99.95 |
| Random Forest | Calendar + weather | 54.61 | 81.88 |
| Deep MLP | Calendar only | 59.86 | 90.29 |
| Deep MLP | Calendar + weather | 44.31 | 66.52 |

**RQ1.** Validation selected the Deep MLP with calendar and weather features (RMSE 77.21). On the untouched test period, it achieved an MAE of 44.31 rentals and an RMSE of 66.52 rentals per hour, the lowest values on both metrics among the six comparisons. The result shows that this MLP generalized best in this split; it does not establish that neural networks always outperform conventional methods. The dataset is small and tabular, so tree-based regression also provides a competitive comparison.

**RQ2.** Weather features reduced test MAE and RMSE for all three models. Relative to calendar-only inputs, test MAE/RMSE fell by 6.6%/6.2% for Linear Regression, 14.5%/18.1% for Random Forest, and 26.0%/26.3% for the MLP. However, the Random Forest with weather had a higher validation RMSE (126.22) than its calendar-only version (88.68), despite its lower test error. This split-specific difference means the apparent weather benefit should be interpreted cautiously. The results describe predictive performance and do not show that weather causes changes in rentals.

**RQ3.** Training-derived peak hours were 8 a.m. and 1 p.m., and 4–7 p.m. For the validation-selected MLP with weather, peak-hour test MAE/RMSE were 75.32/101.53, compared with 33.88/49.47 during non-peak hours. Errors were about twice as large during peak periods, suggesting the model has more difficulty when demand is high. This comparison is descriptive of the historical test period, not all operating conditions.

## Conclusions

This study extends the proposal by evaluating a two-hidden-layer MLP alongside Linear Regression and Random Forest Regression. The MLP with weather produced the lowest test errors, and adding weather reduced test errors for each model, although validation and test comparisons were not fully consistent for Random Forest. The chronological holdout design keeps later observations separate from model fitting. Peak-hour errors were about twice non-peak errors, identifying a potential operational weakness.

The findings should be interpreted within the study's limits. The data cover one city and two historical years, and the models use contemporaneous calendar and weather attributes rather than lagged rental counts, public events, or current system information. The MLP is a feed-forward model, not a recurrent sequence model. Future work could test additional years and cities, incorporate carefully available lagged demand, and evaluate whether improvements persist under rolling-origin validation. The results are not evidence that any model will perform the same in a present-day bike-share system.

## References

Alfian, G., Saputra, Y. M., Ramadhani, W. D., Atmaji, F. T., Farooq, U., Benes, F., Fitriyani, N. L., & Syafrudin, M. (2026). Multi-step-ahead forecasting of bike-sharing demand using multilayer perceptron model with additional timestamp features. *PeerJ Computer Science, 12*, e3472. https://doi.org/10.7717/peerj-cs.3472

Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence, 2*, 113–127. https://doi.org/10.1007/s13748-013-0040-3

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
