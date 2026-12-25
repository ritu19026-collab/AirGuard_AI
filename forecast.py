
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np



def prepare_data(city_df):

    data = city_df[["Date", "AQI"]].copy()

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")

    data = data.dropna()

    data = (
        data.groupby("Date")["AQI"]
        .mean()
        .sort_index()
    )

    # Create continuous daily date index
    daily_dates = pd.date_range(
        start=data.index.min(),
        end=data.index.max(),
        freq="D"
    )

    data = data.reindex(daily_dates)

    # Fill missing daily AQI values
    data = data.interpolate(method="time").ffill().bfill()

    data.index.name = "Date"

    return data.reset_index()


def arima_forecast(city_df, days=30):

    data = prepare_data(city_df)

    if len(data) < 30:
        raise ValueError("At least 30 days of AQI data are required.")

    series = data.set_index("Date")["AQI"].asfreq("D")

    model = ARIMA(series, order=(5, 1, 0))
    fitted_model = model.fit()

    forecast = fitted_model.forecast(steps=days)

    future_dates = pd.date_range(
        start=series.index.max() + pd.Timedelta(days=1),
        periods=days,
        freq="D"
    )

    result = pd.DataFrame({
        "Date": future_dates,
        "Predicted_AQI": forecast.values
    })

    return result


def prophet_forecast(city_df, days=30):

    data = prepare_data(city_df)

    if len(data) < 30:
        raise ValueError("At least 30 days of AQI data are required.")

    prophet_data = data.rename(
        columns={
            "Date": "ds",
            "AQI": "y"
        }
    )

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    model.fit(prophet_data)

    future = model.make_future_dataframe(
        periods=days,
        freq="D"
    )

    prediction = model.predict(future)

    result = prediction[["ds", "yhat"]].tail(days).copy()

    result.rename(
        columns={
            "ds": "Date",
            "yhat": "Predicted_AQI"
        },
        inplace=True
    )

    return result
def evaluate_models(city_df):

    data = prepare_data(city_df)

    if len(data) < 60:
        raise ValueError("At least 60 days of data are required.")

    train = data.iloc[:-30].copy()
    test = data.iloc[-30:].copy()

    # ARIMA Evaluation
    train_series = train.set_index("Date")["AQI"].asfreq("D")

    arima_model = ARIMA(train_series, order=(5, 1, 0))
    arima_fit = arima_model.fit()

    arima_pred = arima_fit.forecast(steps=30).values

    # Prophet Evaluation
    prophet_train = train.rename(
        columns={"Date": "ds", "AQI": "y"}
    )

    prophet_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    prophet_model.fit(prophet_train)

    future = prophet_model.make_future_dataframe(
        periods=30,
        freq="D"
    )

    prophet_result = prophet_model.predict(future)

    prophet_pred = prophet_result["yhat"].tail(30).values

    actual = test["AQI"].values

    results = {}

    for name, predictions in [
        ("ARIMA", arima_pred),
        ("Prophet", prophet_pred)
    ]:

        mae = mean_absolute_error(actual, predictions)

        rmse = np.sqrt(
            mean_squared_error(actual, predictions)
        )

        non_zero = actual != 0

        mape = (
            np.mean(
                np.abs(
                    (actual[non_zero] - predictions[non_zero])
                    / actual[non_zero]
                )
            ) * 100
            if non_zero.any() else np.nan
        )

        results[name] = {
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape
        }

    return results
