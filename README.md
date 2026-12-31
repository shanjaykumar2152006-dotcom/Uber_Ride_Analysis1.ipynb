# Uber Ride Analysis

An end-to-end data science project I built to analyze ride demand, peak hours, and fare patterns, and to test a basic machine learning model for forecasting hourly ride counts.

## What I Used
- Python (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`)
- Jupyter Notebook (`Uber_Ride_Analysis1 (2).ipynb`)

## Dataset & Cleaning
I worked with `uber_rides.csv`—a 10,000-row dataset spanning 6 months (`pickup_datetime`, `distance_km`, `fare_amount`, `surge_multiplier`, `passenger_count`, `payment_type`). Since I didn't have a clean CSV locally, I generated synthetic data with realistic morning/evening commute spikes and injected a few missing values and bad entries so I could practice proper cleaning.

Before plotting anything, I:
- Dropped duplicate rows and records missing `pickup_datetime`, `fare_amount`, or `distance_km`
- Converted timestamps to datetime and pulled out `hour`, `day_of_week`, `month`, and `fare_per_km`
- Removed negative fares and extreme distance outliers

That left **9,939 clean rows** for the analysis.

## What I Found
- **Peak hour:** 8:00 AM (with another noticeable jump in the evening commute window)
- **Busiest day:** Thursday
- **Average fare:** $19.24 (range: $3.00 – $129.71)
- **Average distance:** 7.65 km
- **Average surge:** 1.21x (up to 1.80x during peak hours)

### Saved Charts
- `output1.png` – Bar chart of ride volume by hour of day
  ![Peak Hours](output1.png)
- `output2.png` – Heatmap comparing demand across days and hours
  ![Demand Heatmap](output2.png)
- `output3.png` – Daily ride trend with a 7-day moving average
  ![Daily Demand Trend](output3.png)
- `output4.png` – Scatter plot of fare vs. distance colored by surge multiplier
  ![Fare vs Distance](output4.png)
- `output5.png` – Actual vs. predicted hourly demand from the model
  ![Actual vs Predicted Demand](output5.png)

## Demand Forecasting Model
I aggregated the data by `(month, day_num, hour)` and trained a **Random Forest Regressor** using `month`, `day_num`, `hour`, and `avg_surge` to predict `ride_count`.

- **MAE:** 2.62 rides
- **RMSE:** 3.58 rides
- **R²:** 0.644

An R² of 0.644 means the model picks up the main time-based demand pattern well, while leaving room for external factors like weather and events that aren't in this dataset.

## How to Run
1. Install libraries: `pip install pandas numpy matplotlib seaborn scikit-learn`
2. Open `Uber_Ride_Analysis1 (2).ipynb` in Jupyter Notebook
3. Click **Kernel → Restart & Run All** to reproduce the stats, charts, and model output

## Next Steps / Improvements
- Swap in a real city dataset with pickup/drop-off coordinates to map high-demand zones
- Add weather and holiday features to improve forecasting accuracy
- Compare Random Forest against XGBoost or Prophet
