import whisper
from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["Language"])

LANGUAGES = dict(sorted(whisper.tokenizer.LANGUAGES.items()))


@router.get("/languages")
async def get_available_languages() -> dict[str, str]:
    """
    Return all available languages.
    """
    return LANGUAGES


@router.get("/language/{language_code}", responses={404: {"description": "Language not found"}})
async def get_language(language_code: str) -> str:
    """
    Return an english language name.
    """
    if language_code not in LANGUAGES:
        raise HTTPException(status_code=404, detail="Language not found")
    return LANGUAGES[language_code]
