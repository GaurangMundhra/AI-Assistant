from datetime import datetime
from unicodedata import name
import requests

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    # Placeholder implementation for getting weather information
    # In a real implementation, you would call a weather API here
    url = f"http://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    return response.text

def get_my_city():
    return "Pune, India"

#TOOLS = [{},{},{}]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current date and time in the format YYYY-MM-DD HH:MM:SS",
            "parameters": {
                "type": "object",
                "properties": {
                }
            }
        }

    },
    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "Returns the current weather information for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get weather information for."
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_my_city",
            "description": "Returns the city of the user.",
            "parameters": {
                "type": "object",
                "properties": {
                }
            }
        }
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "get_my_city": get_my_city
}