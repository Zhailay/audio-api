from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import torch
import uuid
import os

app = FastAPI()

# CORS для Node.js сервера
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Загружаем модель TTS Silero
model, example_text = torch.hub.load(
    repo_or_dir='snakers4/silero-models',
    model='silero_tts',
    language='ru',      # для русского
    speaker='baya_v2'   # корректный голос из списка
)

# Папка для хранения сгенерированного аудио (общая с Node.js)
AUDIO_DIR = "../shared_audio"
os.makedirs(AUDIO_DIR, exist_ok=True)


class TTSRequest(BaseModel):
    text: str


@app.post("/synthesize/")
async def synthesize(request: TTSRequest):
    """
    Генерация аудио из текста
    """
    # Генерируем уникальное имя файла
    file_id = str(uuid.uuid4())
    file_path = os.path.join(AUDIO_DIR, f"{file_id}.wav")

    # Применяем TTS - используем правильный API Silero
    # texts должен быть списком, audio_pathes тоже должен быть списком
    # speaker не нужен, так как он был указан при загрузке модели
    # Для v2 модели используем 8000 или 16000 Hz (v2 поддерживает только эти частоты)
    # 16000 Hz - wideband quality, лучшее для v2
    model.save_wav(texts=[request.text], sample_rate=16000, audio_pathes=[file_path])

    print(f"✓ Аудио сгенерировано: {file_id}.wav (16000 Hz)")

    return {"file_id": file_id, "file_path": file_path}


@app.get("/audio/{file_id}.wav")
async def get_audio(file_id: str):
    """
    Отдаёт сгенерированный WAV-файл
    """
    file_path = os.path.join(AUDIO_DIR, f"{file_id}.wav")
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="audio/wav")
    return {"error": "File not found"}
