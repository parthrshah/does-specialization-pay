"""
custom_weather_mcp_server.py
============================
Custom MCP server for OpenWeather 
"""
import os

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Weather MCP Server")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
TIMEOUT = 20  # seconds


@mcp.tool()
def get_current_weather(city: str):
    """Current weather for a city. Tip: use 'City,CountryCode' e.g. 'Florence,IT'."""
    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"},
            timeout=TIMEOUT,
        )
        data = response.json()
    except Exception as e:
        return {"city": city, "error": f"request failed: {e}"}

    if response.status_code != 200:
        return {"city": city, "error": data.get("message", "unknown error")}

    return {
        "city": data["name"],
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"],
    }


@mcp.tool()
def get_forecast(city: str):
    """5-day forecast, one entry per day (closest to 12:00)."""
    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/forecast",
            params={"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"},
            timeout=TIMEOUT,
        )
        data = response.json()
    except Exception as e:
        return {"city": city, "error": f"request failed: {e}"}

    if response.status_code != 200 or "list" not in data:
        return {"city": city, "error": data.get("message", "unknown error")}

    forecast = []
    for item in data["list"]:
        # The API returns 3-hour steps; keep the midday entry of each day
        if item["dt_txt"].endswith("12:00:00"):
            forecast.append({
                "date": item["dt_txt"][:10],
                "temperature_c": item["main"]["temp"],
                "weather": item["weather"][0]["description"],
            })
    return {"city": city, "forecast": forecast[:5]}


if __name__ == "__main__":
    mcp.run()
