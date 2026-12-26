from datetime import datetime
import json
import requests

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    # Placeholder implementation for getting weather information
    # In a real implementation, you would call a weather API here
    url = f"http://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status()  # Raise an exception for HTTP errors
    return response.text

def get_my_city():
    return "Pune, India"


def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}

    try:
        func_args = json.loads(tool_call.function.arguments)

        print(f"[DEBUG] Executing tool: {func_name} with arguments: {func_args}")

        fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(func_name)

        if fn is None:
            raise ValueError(f"Unknown tool: {func_name}")

        result = fn(**func_args)

    except Exception as e:
        result = f"Error executing function {func_name}: {str(e)}"

    print(f"[DEBUG] Tool {func_name} returned: {result}")

    return str(result)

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