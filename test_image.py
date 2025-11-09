from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv('LITELLM_API_KEY'), base_url=os.getenv('LITELLM_API_BASE'))

try:
    result = client.images.generate(
        model="openai/dall-e-3",
        prompt="test",
        size="1024x1024"
    )
    print("Image generation successful")
    print("Result:", result)
except Exception as e:
    print("Error:", e)
