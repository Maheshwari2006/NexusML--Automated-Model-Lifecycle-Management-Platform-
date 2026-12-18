"""ASGI entry point:  uvicorn app:app --reload"""
from backend.api.main import create_app

app = create_app()
