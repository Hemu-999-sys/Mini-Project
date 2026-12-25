import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# 1. Data Ingestion Module
def load_data(num_records=1000):

    np.random.seed(42)

    timestamps = pd.to_datetime(
        pd.date_range(
            start='2023-01-01',
            periods=num_records,
            freq='H'
        )
    )

    pump_efficiency = (
        np.random.uniform(0.7, 0.95, num_records)
        + np.sin(np.arange(num_records) / 100) * 0.05
    )

    material_stress = (
        np.random.uniform(50, 150, num_records)
        + np.cos(np.arange(num_records) / 50) * 20
    )

    operational_hours = np.arange(num_records) * 0.5

    # Introduce anomalies
    pump_efficiency[500:510] = np.random.uniform(0.4, 0.6, 10)
    material_stress[700:710] = np.random.uniform(200, 250, 10)

    data = pd.DataFrame({
        'timestamp': timestamps,
        'pump_efficiency': pump_efficiency,
        'material_stress': material_stress,
        'operational_hours': operational_hours
    })

    return data


# 2. Data Processing Module
def preprocess_data(df):

    df = df.dropna()

    scaler = MinMaxScaler()

    df[['pump_efficiency',
        'material_stress',
        'operational_hours']] = scaler.fit_transform(
        df[['pump_efficiency',
            'material_stress',
            'operational_hours']]
    )

    df['stress_moving_avg'] = (
        df['material_stress']
        .rolling(window=10)
        .mean()
    )

    df['efficiency_decay'] = (
        df['pump_efficiency']
        .diff()
        .fillna(0)
    )

    df = df.fillna(0)

    return df


# 3. AI Prediction Module
def build_dnn_model(input_dim):

    model = Sequential()

    model.add(Dense(64, activation='relu',
                    input_shape=(input_dim,)))

    model.add(Dense(32, activation='relu'))

    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def predict_failure(df):

    df['failure_label'] = (
        (df['pump_efficiency'] < 0.5) |
        (df['material_stress'] > 0.8)
    ).astype(int)

    features = df[
        [
            'pump_efficiency',
            'material_stress',
            'operational_hours',
            'stress_moving_avg',
            'efficiency_decay'
        ]
    ].values

    labels = df['failure_label'].values

    model = build_dnn_model(features.shape[1])

    model.fit(
        features,
        labels,
        epochs=10,
        batch_size=32,
        verbose=0
    )

    df['failure_probability'] = (
        model.predict(features).flatten()
    )

    return df


# 4. Dashboard Module
def create_dashboard(df):

    st.set_page_config(layout="wide")

    st.title(
        "Titanium Artificial Heart Performance Dashboard"
    )

    st.subheader("Current Performance Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Latest Pump Efficiency",
            f"{df['pump_efficiency'].iloc[-1]:.2f}"
        )

    with col2:
        st.metric(
            "Latest Material Stress",
            f"{df['material_stress'].iloc[-1]:.2f}"
        )

    with col3:
        st.metric(
            "Latest Failure Probability",
            f"{df['failure_probability'].iloc[-1]:.2%}"
        )

    if df['failure_probability'].iloc[-1] > 0.8:
        st.error(
            "High probability of device failure!"
        )

    elif df['failure_probability'].iloc[-1] > 0.6:
        st.warning(
            "Elevated risk of malfunction."
        )

    st.subheader("Pump Efficiency Trend")

    fig_efficiency = px.line(
        df,
        x='timestamp',
        y='pump_efficiency',
        title='Pump Efficiency Over Time'
    )

    st.plotly_chart(fig_efficiency,
                    use_container_width=True)

    st.subheader("Material Stress Trend")

    fig_stress = px.line(
        df,
        x='timestamp',
        y='material_stress',
        title='Material Stress Over Time'
    )

    st.plotly_chart(fig_stress,
                    use_container_width=True)

    st.subheader("Failure Probability Trend")

    fig_failure = px.line(
        df,
        x='timestamp',
        y='failure_probability',
        title='Predicted Failure Probability Over Time'
    )

    st.plotly_chart(fig_failure,
                    use_container_width=True)


# 5. Main Module
def main():

    st.write("Loading and processing data...")

    raw_data = load_data()

    processed_data = preprocess_data(
        raw_data.copy()
    )

    final_data = predict_failure(
        processed_data.copy()
    )

    create_dashboard(final_data)

    st.write("Dashboard ready!")


if __name__ == "__main__":
    main()