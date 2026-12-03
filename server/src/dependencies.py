from typing import Annotated

from fastapi import Depends, Request

from src.models import ModelManager


def get_manager(request: Request) -> ModelManager:
    return request.app.state.models


Manager = Annotated[ModelManager, Depends(get_manager)]
