from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Cargar archivos del modelo
modelo = joblib.load("models/modelo_seoul.pkl")
scaler = joblib.load("models/scaler.pkl")
pca = joblib.load("models/pca.pkl")

# Columnas usadas antes del escalado
columnas_originales = [
    "Hour",
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
    "Seasons",
    "Holiday",
    "Functioning Day"
]


@app.route("/")
def inicio():
    valores = {
        "hour": "",
        "temperature": "",
        "humidity": "",
        "wind_speed": "",
        "visibility": "",
        "dew_point": "",
        "solar_radiation": "",
        "rainfall": "",
        "snowfall": "",
        "seasons": "Winter",
        "holiday": "No Holiday",
        "functioning_day": "Yes"
    }

    return render_template(
        "index.html",
        resultado=None,
        error=None,
        valores=valores
    )


@app.route("/predecir", methods=["POST"])
def predecir():
    valores = {
        "hour": request.form.get("hour", ""),
        "temperature": request.form.get("temperature", ""),
        "humidity": request.form.get("humidity", ""),
        "wind_speed": request.form.get("wind_speed", ""),
        "visibility": request.form.get("visibility", ""),
        "dew_point": request.form.get("dew_point", ""),
        "solar_radiation": request.form.get("solar_radiation", ""),
        "rainfall": request.form.get("rainfall", ""),
        "snowfall": request.form.get("snowfall", ""),
        "seasons": request.form.get("seasons", "Winter"),
        "holiday": request.form.get("holiday", "No Holiday"),
        "functioning_day": request.form.get("functioning_day", "Yes")
    }

    try:
        hour = int(valores["hour"])
        temperature = float(valores["temperature"])
        humidity = float(valores["humidity"])
        wind_speed = float(valores["wind_speed"])
        visibility = float(valores["visibility"])
        dew_point = float(valores["dew_point"])
        solar_radiation = float(valores["solar_radiation"])
        rainfall = float(valores["rainfall"])
        snowfall = float(valores["snowfall"])

        seasons = valores["seasons"]
        holiday = valores["holiday"]
        functioning_day = valores["functioning_day"]

        # Validaciones básicas
        if hour < 0 or hour > 23:
            return render_template(
                "index.html",
                resultado=None,
                error="La hora debe estar entre 0 y 23.",
                valores=valores
            )

        if humidity < 0 or humidity > 100:
            return render_template(
                "index.html",
                resultado=None,
                error="La humedad debe estar entre 0 y 100.",
                valores=valores
            )

        if wind_speed < 0:
            return render_template(
                "index.html",
                resultado=None,
                error="La velocidad del viento no puede ser negativa.",
                valores=valores
            )

        if visibility < 0:
            return render_template(
                "index.html",
                resultado=None,
                error="La visibilidad no puede ser negativa.",
                valores=valores
            )

        if solar_radiation < 0:
            return render_template(
                "index.html",
                resultado=None,
                error="La radiación solar no puede ser negativa.",
                valores=valores
            )

        if rainfall < 0:
            return render_template(
                "index.html",
                resultado=None,
                error="La lluvia no puede ser negativa.",
                valores=valores
            )

        if snowfall < 0:
            return render_template(
                "index.html",
                resultado=None,
                error="La nieve no puede ser negativa.",
                valores=valores
            )

        # Codificación ordinal igual que en la libreta
        mapa_seasons = {
            "Spring": 0,
            "Summer": 1,
            "Autumn": 2,
            "Winter": 3
        }

        mapa_holiday = {
            "No Holiday": 0,
            "Holiday": 1
        }

        mapa_functioning = {
            "No": 0,
            "Yes": 1
        }

        datos = pd.DataFrame([[
            hour,
            temperature,
            humidity,
            wind_speed,
            visibility,
            dew_point,
            solar_radiation,
            rainfall,
            snowfall,
            mapa_seasons[seasons],
            mapa_holiday[holiday],
            mapa_functioning[functioning_day]
        ]], columns=columnas_originales)

        # Escalado
        datos_escalados = scaler.transform(datos)

        # PCA
        datos_pca = pca.transform(datos_escalados)

        # Predicción
        prediccion = modelo.predict(datos_pca)[0]

        if prediccion < 0:
            prediccion = 0

        resultado = round(prediccion)

        return render_template(
            "index.html",
            resultado=resultado,
            error=None,
            valores=valores
        )

    except Exception as e:
        return render_template(
            "index.html",
            resultado=None,
            error=f"Error al realizar la predicción: {str(e)}",
            valores=valores
        )


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=puerto, debug=True)