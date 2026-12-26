
import os

START_SEQUENCE = "\033[94m"
END_SEQUENCE = "\033[0m"
def log(text):
    if os.getenv("DEBUG", "False").lower() == "true":
        print(f"[DEBUG] {START_SEQUENCE}{text}{END_SEQUENCE}")