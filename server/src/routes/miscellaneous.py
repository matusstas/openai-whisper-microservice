import torch
from fastapi import APIRouter

router = APIRouter(tags=["Miscellaneous"])


@router.get("/cuda")
async def check_cuda() -> bool:
    """
    Check whether a GPU with CUDA support is available on the current system. Return boolean value.
    """
    return torch.cuda.is_available()
