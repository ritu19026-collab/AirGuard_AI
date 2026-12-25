
import pandas as pd


def get_aqi_category(aqi):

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


def chatbot_response(question, df):

    question = question.lower().strip()

    if df is None or df.empty:
        return "AQI dataset is not available."

    # Highest AQI city
    if "highest" in question or "most polluted" in question:

        city_data = df.groupby("City")["AQI"].mean()

        city = city_data.idxmax()
        value = city_data.max()

        return (
            f"{city} has the highest average AQI "
            f"of {value:.2f}. Category: "
            f"{get_aqi_category(value)}."
        )

    # Lowest AQI city
    elif "lowest" in question or "cleanest" in question:

        city_data = df.groupby("City")["AQI"].mean()

        city = city_data.idxmin()
        value = city_data.min()

        return (
            f"{city} has the lowest average AQI "
            f"of {value:.2f}. Category: "
            f"{get_aqi_category(value)}."
        )

    # Average AQI
    elif "average" in question:

        avg = df["AQI"].mean()

        return f"Overall average AQI is {avg:.2f}."

    # AQI meaning
    elif "what is aqi" in question or "meaning of aqi" in question:

        return (
            "AQI stands for Air Quality Index. "
            "It indicates how clean or polluted the air is."
        )

    # Pollution advice
    elif "reduce pollution" in question or "protect" in question:

        return (
            "Check official local air-quality updates, "
            "reduce exposure during poor-air-quality periods, "
            "and follow public-health guidance."
        )

    # City-specific AQI
    else:

        for city in df["City"].dropna().unique():

            if city.lower() in question:

                city_data = df[df["City"] == city]

                avg = city_data["AQI"].mean()

                category = get_aqi_category(avg)

                return (
                    f"Average AQI of {city} is {avg:.2f}. "
                    f"Category: {category}."
                )

        return (
            "Sorry, I could not understand your question. "
            "Try asking about a city's AQI, highest AQI, "
            "lowest AQI or average AQI."
        )


def get_suggested_questions():

    questions = [
        "What is AQI?",
        "Which city has the highest AQI?",
        "Which city has the lowest AQI?",
        "What are the causes of air pollution?",
        "How can we reduce air pollution?",
        "Explain AQI categories",
        "Which city has the best air quality?"
    ]

    return questions
