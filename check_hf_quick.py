
import os
from dotenv import load_dotenv

# Load .env token
load_dotenv()
token_env = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
token_dotenv = None
# Parse .env manually for comparison
try:
    with open(".env", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip().startswith("HUGGINGFACEHUB_API_TOKEN="):
                token_dotenv = line.strip().split("=", 1)[1]
except Exception:
    pass

def mask(token):
    if not token:
        return "<none>"
    return token[:8] + "..." + token[-4:]

print(f"Shell env token:     {mask(token_env)}")
print(f".env file token:     {mask(token_dotenv)}")

# The value used by huggingface_hub is from os.environ (shell env wins)
token_used = token_env or token_dotenv
print(f"Token actually used: {mask(token_used)}")

if not token_used:
    print("No token found in environment or .env.\nSet HUGGINGFACEHUB_API_TOKEN in your .env or environment.")
else:
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        info = api.whoami(token=token_used)
        print("whoami result:", info)
    except Exception as e:
        print("Error calling HfApi().whoami():", repr(e))
