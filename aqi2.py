
import streamlit as st
import pandas as pd
from dataload import load_aqi_data
from forecast import arima_forecast, prophet_forecast, evaluate_models
from chatbot import chatbot_response, get_suggested_questions
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
def generate_aqi_pdf(city_df, city_name):

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4

    pdf.setTitle(f"{city_name} AQI Report")

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(50, height - 60, "AirGuard AI")

    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(50, height - 100, "AQI Analysis Report")

    pdf.setFont("Helvetica", 11)

    avg_aqi = city_df["AQI"].mean()
    max_aqi = city_df["AQI"].max()
    min_aqi = city_df["AQI"].min()

    details = [
        f"City: {city_name}",
        f"Total Records: {len(city_df)}",
        f"Average AQI: {avg_aqi:.2f}",
        f"Maximum AQI: {max_aqi:.2f}",
        f"Minimum AQI: {min_aqi:.2f}",
    ]

    y = height - 140

    for detail in details:
        pdf.drawString(50, y, detail)
        y -= 25

    pdf.drawString(
        50, y - 15,
        "Report based on historical AQI dataset."
    )

    pdf.save()
    buffer.seek(0)

    return buffer

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Page Configuration
st.set_page_config(
    page_title="AirGuard AI",
    page_icon="🌍",
    layout="wide"
)
if "quiz_score" not in st.session_state:
    st.session_state.quiz_score = 0

if "quiz_attempts" not in st.session_state:
    st.session_state.quiz_attempts = 0

# Main Heading
st.title("🌍 AirGuard AI")
st.subheader("AI-Powered Air Quality Monitoring & Forecasting System")

st.markdown("---")

# Sidebar
df = load_aqi_data()
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Home",
        "AQI Dashboard",
        "City Analysis",
        "AQI Forecast",
        "AI Assistant",
        "About Project"
    ]
)

# Home Page

if page == "Home":

    st.title("🌍 AirGuard AI")
    st.subheader("Intelligent Air Quality Monitoring & Forecasting")

    st.markdown("""
    Welcome to **AirGuard AI** — an intelligent platform
    for analyzing historical air quality data, understanding
    pollution trends and forecasting future AQI.
    """)

    st.divider()

    # Main Statistics
    st.subheader("📊 Air Quality Overview")

    col1, col2, col3, col4 = st.columns(4)

    total_records = len(df)
    total_cities = df["City"].nunique()
    average_aqi = df["AQI"].mean()
    highest_aqi = df["AQI"].max()

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Total Cities", total_cities)
    col3.metric("Average AQI", round(average_aqi, 2))
    col4.metric("Maximum AQI", round(highest_aqi, 2))

    st.divider()

    # City Analysis
    st.subheader("🏙️ Top 5 Cities by Average AQI")

    city_avg = (
        df.groupby("City")["AQI"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )

    st.bar_chart(city_avg)

    st.divider()

    # Monthly Trend
    st.subheader("📈 Monthly Air Quality Trend")

    monthly_data = df.copy()

    monthly_data["Month"] = (
        monthly_data["Date"].dt.to_period("M").astype(str)
    )

    monthly_avg = (
        monthly_data.groupby("Month")["AQI"]
        .mean()
        .sort_index()
    )

    st.line_chart(monthly_avg)

    st.divider()

    # Project Features
    st.subheader("🚀 Explore AirGuard AI")

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **📊 AQI Dashboard**

        Explore air quality trends and city comparisons.
        """)

        st.info("""
        **🏙️ City Analysis**

        Analyze individual city air quality statistics.
        """)

    with col2:
        st.info("""
        **🔮 AQI Forecasting**

        Explore ARIMA and Prophet based predictions.
        """)

        st.info("""
        **🤖 AI Assistant**

        Ask questions about air quality and pollution.
        """)

    st.divider()

    st.caption(
        "AirGuard AI | AI & Data Science Project | "
        "Historical Dataset Based Analysis"
    )


elif page == "AQI Dashboard":

    st.title("📊 AQI Analysis Dashboard")
    st.write("Explore air quality data across Indian cities.")

    # Overall AQI
    col1, col2, col3 = st.columns(3)

    col1.metric("Average AQI", round(df["AQI"].mean(), 2))
    col2.metric("Maximum AQI", round(df["AQI"].max(), 2))
    col3.metric("Minimum AQI", round(df["AQI"].min(), 2))

    st.divider()

    # City Selection
    cities = sorted(df["City"].dropna().unique())

    selected_city = st.selectbox(
        "Select City",
        cities
    )

    city_df = df[df["City"] == selected_city].copy()

    # Daily AQI Trend
    st.subheader(f"Daily AQI Trend - {selected_city}")

    daily_aqi = (
        city_df.groupby("Date")["AQI"]
        .mean()
        .reset_index()
    )

    st.line_chart(
        daily_aqi.set_index("Date")["AQI"]
    )

    # City Comparison
    st.subheader("City-wise Average AQI")

    city_avg = (
        df.groupby("City")["AQI"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    st.bar_chart(city_avg)

    # AQI Distribution
    st.subheader("AQI Category Distribution")

    def get_category(aqi):
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Satisfactory"
        elif aqi <= 200:
            return "Moderate"
        elif aqi <= 300:
            return "Poor"
        elif aqi <= 400:
            return "Very Poor"
        else:
            return "Severe"

    df["Category"] = df["AQI"].apply(get_category)

    st.bar_chart(df["Category"].value_counts())
elif page == "City Analysis":

    st.title("🏙️ City-wise AQI Analysis")

    cities = sorted(df["City"].dropna().unique())

    selected_city = st.selectbox(
        "Choose a City",
        cities,
        key="analysis_city"
    )

    city_df = df[df["City"] == selected_city].copy()

    avg_aqi = city_df["AQI"].mean()
    max_aqi = city_df["AQI"].max()
    min_aqi = city_df["AQI"].min()

    col1, col2, col3 = st.columns(3)

    col1.metric("Average AQI", round(avg_aqi, 2))
    col2.metric("Maximum AQI", round(max_aqi, 2))
    col3.metric("Minimum AQI", round(min_aqi, 2))

    st.subheader("Monthly AQI Trend")

    city_df["Month"] = city_df["Date"].dt.to_period("M").astype(str)

    monthly_aqi = city_df.groupby("Month")["AQI"].mean()

    st.line_chart(monthly_aqi)

    st.subheader("Air Quality Status")

    if avg_aqi <= 50:
        st.success("Good Air Quality")
    elif avg_aqi <= 100:
        st.success("Satisfactory Air Quality")
    elif avg_aqi <= 200:
        st.info("Moderate Air Quality")
    elif avg_aqi <= 300:
        st.warning("Poor Air Quality")
    elif avg_aqi <= 400:
        st.error("Very Poor Air Quality")
    else:
        st.error("Severe Air Quality")

    st.write("Total Records:", len(city_df))   
    st.divider()

    st.subheader("📥 Download AQI Report")

    csv_data = city_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        
        label="⬇️ Download CSV Report",
        data=csv_data,
        file_name=f"{selected_city}_AQI_Report.csv",
        mime="text/csv"
    )
    pdf_data = generate_aqi_pdf(city_df, selected_city)

    st.download_button(
        label="⬇️ Download PDF Report",
        data=pdf_data,
        file_name=f"{selected_city}_AQI_Report.pdf",
        mime="application/pdf"
    )

    st.divider()

    st.subheader("🩺 AQI Health Advisory")

    if avg_aqi <= 50:
        st.success(
            "Good: Air quality is satisfactory. "
            "No special precautions are generally needed."
        )

    elif avg_aqi <= 100:
        st.success(
            "Satisfactory: Air quality is acceptable. "
            "Sensitive individuals should stay aware."
        )

    elif avg_aqi <= 200:
        st.info(
            "Moderate: People with respiratory or heart "
            "conditions should be cautious during outdoor activity."
        )

    elif avg_aqi <= 300:
        st.warning(
            "Poor: Reduce prolonged outdoor exposure, "
            "especially if you are sensitive to air pollution."
        )

    elif avg_aqi <= 400:
        st.error(
            "Very Poor: Avoid prolonged outdoor exposure "
            "and follow local health advisories."
        )

    else:
        st.error(
            "Severe: Minimize outdoor exposure and follow "
            "official health and pollution advisories."
        )

elif page == "AQI Forecast":

    st.title("🔮 AQI Forecasting System")
    st.write("Predict future air quality using ARIMA and Prophet.")

    cities = sorted(df["City"].dropna().unique())

    selected_city = st.selectbox(
        "Select City for Forecast",
        cities,
        key="forecast_city"
    )

    days = st.slider(
        "Forecast Days",
        min_value=7,
        max_value=30,
        value=30
    )

    city_df = df[df["City"] == selected_city].copy()

    if st.button("Generate AQI Forecast"):

        try:
            with st.spinner("Generating ARIMA Forecast..."):
                arima_result = arima_forecast(city_df, days)

            st.subheader("ARIMA Forecast")
            st.line_chart(
                arima_result.set_index("Date")["Predicted_AQI"]
            )

            with st.spinner("Generating Prophet Forecast..."):
                prophet_result = prophet_forecast(city_df, days)

            st.subheader("Prophet Forecast")
            st.line_chart(
                prophet_result.set_index("Date")["Predicted_AQI"]
            )

            st.success("Forecast generated successfully!")

            st.subheader("Forecast Data")
            st.write("ARIMA Predictions")
            st.dataframe(arima_result)

            st.write("Prophet Predictions")
            st.dataframe(prophet_result)

        except Exception as e:
            st.error(f"Forecast Error: {e}")


    st.divider()

    st.subheader("📊 Model Evaluation")

    st.write(
        "Compare ARIMA and Prophet using historical AQI data."
    )

    if st.button("Evaluate Models"):

        try:
            with st.spinner("Evaluating Models..."):
                evaluation = evaluate_models(city_df)

            st.subheader("Model Comparison Table")

            comparison_df = pd.DataFrame(evaluation).T

            st.dataframe(
                comparison_df.style.highlight_min(
                    subset=["MAE", "RMSE", "MAPE"],
                    color="lightgreen"
                ),
                use_container_width=True
            )

            st.subheader("Model Error Comparison")

            st.bar_chart(comparison_df)

            for model_name, metrics in evaluation.items():
                st.markdown(f"### {model_name}")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "MAE",
                    f"{metrics['MAE']:.2f}"
                )

                col2.metric(
                    "RMSE",
                    f"{metrics['RMSE']:.2f}"
                )

                col3.metric(
                    "MAPE",
                    f"{metrics['MAPE']:.2f}%"
                )

            st.success("Model Evaluation Completed!")

        except Exception as e:
            st.error(f"Evaluation Error: {e}")






elif page == "AI Assistant":

    st.title("🤖 AirGuard AI Assistant")
    st.caption("Your personal AQI information assistant")

    # 1. Suggested Questions
    st.subheader("💡 Suggested Questions")

    suggestions = get_suggested_questions()

    for i, q in enumerate(suggestions):
        if st.button(q, key=f"suggest_{i}"):
            st.session_state.chat_history.append(
                {"role": "user", "content": q}
            )

            response = chatbot_response(q, df)

            st.session_state.chat_history.append(
                {"role": "assistant", "content": response}
            )

            st.rerun()

    st.divider()

    # 2. Interactive Q&A
    st.subheader("🎯 Interactive Q&A")

    quiz_data = {
        "What does AQI measure?": [
            "Air quality", "Water quality",
            "Soil quality", "Noise level"
        ],
        "Which pollutant is commonly monitored in AQI?": [
            "PM2.5", "Sugar", "Protein", "Calcium"
        ],
        "What does a higher AQI indicate?": [
            "Better air quality", "Poorer air quality",
            "No pollution", "Pure oxygen"
        ],
        "Which action helps reduce air pollution?": [
            "Planting trees", "Burning waste",
            "Using more private vehicles", "Burning leaves"
        ]
    }

    correct_answers = {
        "What does AQI measure?": "Air quality",
        "Which pollutant is commonly monitored in AQI?": "PM2.5",
        "What does a higher AQI indicate?": "Poorer air quality",
        "Which action helps reduce air pollution?": "Planting trees"
    }

    selected_question = st.selectbox(
        "Choose a question:",
        list(quiz_data.keys())
    )

    selected_option = st.radio(
        "Select your answer:",
        quiz_data[selected_question]
    )

    if st.button("Submit Answer"):

        st.session_state.quiz_attempts += 1

        if selected_option == correct_answers[selected_question]:
            st.session_state.quiz_score += 1
            st.success("Correct answer! 🎉")
        else:
            st.error("Incorrect answer!")

        st.info(
            "Correct Answer: " +
            correct_answers[selected_question]
        )

    # 3. Quiz Performance
    st.divider()
    st.subheader("📊 Quiz Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Attempts", st.session_state.quiz_attempts)

    with col2:
        st.metric("Correct Answers", st.session_state.quiz_score)

    with col3:
        if st.session_state.quiz_attempts > 0:
            accuracy = (
                st.session_state.quiz_score /
                st.session_state.quiz_attempts
            ) * 100
        else:
            accuracy = 0

        st.metric("Accuracy", f"{accuracy:.1f}%")

    if st.button("🔄 Reset Quiz Score"):
        st.session_state.quiz_score = 0
        st.session_state.quiz_attempts = 0
        st.rerun()

    st.divider()

    # 4. Chat Assistant
    st.subheader("💬 Chat with AirGuard AI")

    col1, col2 = st.columns([4, 1])

    with col2:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask something about AQI...")

    if question:
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )

        response = chatbot_response(question, df)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": response}
        )

        st.rerun()


elif page == "About Project":

    st.title("🌍 About AirGuard AI")

    st.write("""
    AirGuard AI is an AQI Analysis and Forecasting
    Dashboard designed to analyze air pollution
    across different cities in India.
    """)

    st.divider()

    st.subheader("🎯 Project Objective")

    st.write("""
    The main objective is to analyze historical air
    quality data, identify pollution patterns, compare
    cities and forecast future AQI levels.
    """)

    st.subheader("⚙️ Key Features")

    st.markdown("""
    - AQI Dashboard
    - City-wise AQI Analysis
    - Historical Trend Visualization
    - 30-Day AQI Forecasting
    - ARIMA and Prophet Models
    - Model Evaluation
    - AI Assistant
    - Interactive MCQ Quiz
    - Quiz Score Tracking
    - Health Advisory
    - CSV and PDF Reports
    """)

    st.subheader("🛠️ Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas and NumPy
    - Plotly
    - ARIMA
    - Prophet
    - Scikit-learn
    - ReportLab
    """)

    st.subheader("📊 Dataset")

    st.write("""
    Historical air quality dataset of Indian cities
    used for analysis and forecasting.
    """)

    st.subheader("💡 Project Vision")

    st.write("""
    Our vision is to make air quality information
    easy to understand through data visualization,
    forecasting and interactive insights.
    """)

    st.divider()

    st.caption("AirGuard AI | AQI Analysis & Forecasting")


elif page == "About Project":

    st.title("🌍 About AirGuard AI")

    st.write("""
    AirGuard AI is an AQI Analysis and Forecasting
    Dashboard designed to analyze air pollution
    across different cities in India.
    """)

    st.divider()

    st.subheader("🎯 Project Objective")

    st.write("""
    The main objective is to analyze historical air
    quality data, identify pollution patterns, compare
    cities and forecast future AQI levels.
    """)

    st.subheader("⚙️ Key Features")

    st.markdown("""
    - AQI Dashboard
    - City-wise AQI Analysis
    - Historical Trend Visualization
    - 30-Day AQI Forecasting
    - ARIMA and Prophet Models
    - Model Evaluation
    - AI Assistant
    - Interactive MCQ Quiz
    - Quiz Score Tracking
    - Health Advisory
    - CSV and PDF Reports
    """)

    st.subheader("🛠️ Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas and NumPy
    - Plotly
    - ARIMA
    - Prophet
    - Scikit-learn
    - ReportLab
    """)

    st.subheader("📊 Dataset")

    st.write("""
    Historical air quality dataset of Indian cities
    used for analysis and forecasting.
    """)

    st.subheader("💡 Project Vision")

    st.write("""
    Our vision is to make air quality information
    easy to understand through data visualization,
    forecasting and interactive insights.
    """)

    st.divider()

    st.caption("AirGuard AI | AQI Analysis & Forecasting")
