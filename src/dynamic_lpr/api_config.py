"""Load local API settings only when an Agent is requested."""
import os
from pathlib import Path
from dotenv import load_dotenv
from .model_policy import ModelPolicy

def api_policy():
    load_dotenv(Path.cwd()/".env", override=False)
    endpoint=os.getenv("LPR_API_ENDPOINT","https://api.deepseek.com/chat/completions").strip()
    model=os.getenv("LPR_API_MODEL","").strip()
    key=os.getenv("LPR_API_KEY","").strip()
    if not endpoint or not model or not key:
        raise ValueError("Configure LPR_API_ENDPOINT, LPR_API_MODEL and LPR_API_KEY in .env")
    return ModelPolicy(endpoint,model,key)
