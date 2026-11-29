import os
import dspy
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key was not loaded!")

print("API key loaded successfully.")
print("Connecting to Gemini...")

lm = dspy.LM(
    model="gemini/gemini-3.5-flash",
    api_key=api_key,
    timeout=90
)

dspy.configure(lm=lm)

try:
    response = lm(
        "Reply with exactly: Gemini connection successful."
    )

    print("\nGemini response:")
    print(response)

except Exception as e:
    print("\nGemini request failed:")
    print(type(e).__name__, str(e))
