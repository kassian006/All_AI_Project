from fastapi import FastAPI, HTTPException, UploadFile, File, APIRouter, Depends
import torch
import torchaudio
import  uvicorn
from torchaudio import transforms
import torch.nn as nn
import torch.nn.functional as F
import io
import soundfile as sf
from pathlib import Path
from all_app.db.database import SessionLocal
from all_app.db.models import Emotion
from sqlalchemy.orm import Session
import streamlit as st
from streamlit_option_menu import option_menu


class Emotional(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((64, 64)),

        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((32, 32)),

        nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((16, 16)),

        nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8)),
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 * 8 * 8, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, len(emotion))
    )

  def forward(self, x):
    #  x = x.unsqueeze(1)
     x = self.first(x)
     x = self.second(x)
     return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BASE_DIR = Path(__file__).resolve().parent.parent.parent

label_speech = BASE_DIR / 'label_emotion.pth'
model_speech = BASE_DIR / 'model_emotion.pth'

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

transform = transforms.MelSpectrogram(
    sample_rate=48000,
    n_mels=64
)

max_len = 500

emotion = torch.load(label_speech)
index_to_label = {ind : lab for ind, lab in enumerate(emotion)}
model = Emotional()
model.load_state_dict(torch.load(model_speech, map_location=device))
model.to(device)
model.eval()


def change_audio(waveform, sr):
    if sr != 48000:
        waveform = torchaudio.transforms.Resample(sr, 48000)(waveform)

    if transform:
        spec = transform(waveform)
    else:
        spec = waveform

    if spec.shape[-1] > max_len:
        spec = spec[:, :, :max_len]
    elif spec.shape[-1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[-1]))

    return spec

router = APIRouter(prefix="/emotion", tags=["Emotion"])


def emotion_streamlit():
    st.set_page_config(page_title="🎭 Define Emotion", page_icon="🎧", layout="centered")

    # --- Заголовок ---
    st.markdown("<h1 style='text-align:center;color:#ff9ff3'>😁😄😭😂😕 Define Emotion</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#cccccc;'>Распознавание эмоций по голосу 🎙️</p>",
                unsafe_allow_html=True)

    # --- Меню выбора режима ---
    selected = option_menu(
        None,
        ["📁 Загрузить файл", "🎤 Диктовать эмоцию"],
        icons=["upload", "mic"],
        menu_icon="cast",
        default_index=0,
        orientation="horizontal",
        styles={
            "container": {"padding": "0!important", "background-color": "#1a1a2e"},
            "icon": {"color": "#ff9ff3", "font-size": "20px"},
            "nav-link": {
                "color": "white",
                "font-size": "16px",
                "text-align": "center",
                "margin": "5px",
                "border-radius": "10px",
                "transition": "0.3s",
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg, #ff758c, #ff7eb3)",
                "color": "white",
                "box-shadow": "0 0 10px #ff7eb366",
            },
        },
    )

    # --- Режим: загрузка файла ---
    if selected == "📁 Загрузить файл":
        st.subheader("📁 Загрузите аудиофайл (.wav)")
        file = st.file_uploader("Выберите аудиофайл", type=["wav"])

        if not file:
            st.info("Пожалуйста, загрузите аудиофайл для анализа эмоций 🎵")
        else:
            st.audio(file)
            if st.button("🚀 Распознать эмоцию"):
                with st.spinner("Анализируем эмоции... 🧠"):
                    try:
                        data = file.read()
                        if not data:
                            raise HTTPException(status_code=400, detail="Пустой файл")

                        # --- Обработка аудио ---
                        wf, sr = sf.read(io.BytesIO(data), dtype="float32")
                        wf = torch.tensor(wf, dtype=torch.float32)
                        if wf.ndim == 1:
                            wf = wf.unsqueeze(0)
                        elif wf.ndim == 2:
                            wf = wf.mean(dim=1).unsqueeze(0)

                        # --- Предобработка и предсказание ---
                        spec = change_audio(wf, sr).unsqueeze(0).to(device)
                        with torch.no_grad():
                            y_pred = model(spec)
                            pred_ind = torch.argmax(y_pred, dim=1).item()
                            pred_class = index_to_label[pred_ind]

                        # --- Сохранение в БД ---
                        db: Session = next(get_db())
                        emotion_db = Emotion(audio=file.name, label=pred_class)
                        db.add(emotion_db)
                        db.commit()
                        db.refresh(emotion_db)

                        # --- Вывод результата ---
                        st.success(f"🎭 Распознанная эмоция: **{pred_class}**")
                        st.balloons()

                    except Exception as e:
                        st.error(f"Ошибка: {str(e)}")

    # --- Режим: запись эмоции ---
    elif selected == "🎤 Диктовать эмоцию":
        st.subheader("🎤 Запишите голос с эмоцией")
        st.info("Скажите что-нибудь с выражением — радостно, грустно, злобно или удивлённо 😄😢😡😲")

        audio_value = st.audio_input("Запись эмоции", sample_rate=48000)

        if audio_value:
            st.audio(audio_value)
            if st.button("🚀 Распознать эмоцию по голосу"):
                with st.spinner("Распознаём эмоцию... 🎧"):
                    try:
                        audio_bytes = audio_value.read()
                        wf, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
                        wf = torch.tensor(wf, dtype=torch.float32)
                        if wf.ndim == 1:
                            wf = wf.unsqueeze(0)
                        elif wf.ndim == 2:
                            wf = wf.mean(dim=1).unsqueeze(0)

                        spec = change_audio(wf, sr).unsqueeze(0).to(device)
                        with torch.no_grad():
                            y_pred = model(spec)
                            pred_ind = torch.argmax(y_pred, dim=1).item()
                            pred_class = index_to_label[pred_ind]

                        st.success(f"😁 Распознанная эмоция: **{pred_class}**")
                        st.snow()

                    except Exception as e:
                        st.error(f"Ошибка: {str(e)}")

# @router.post('/predict/')
# async def predict_audio(file: UploadFile = File(...), db: Session = Depends(get_db)):
#     try:
#         data = await file.read()
#         if not data:
#             raise HTTPException(status_code=400, detail='Пустой файл')
#
#         wf, sr = sf.read(io.BytesIO(data), dtype='float32')
#         wf = torch.tensor(wf, dtype=torch.float32)
#
#         if wf.ndim == 1:
#             wf = wf.unsqueeze(0)
#         elif wf.ndim == 2:
#             wf = wf.mean(dim=1).unsqueeze(0)
#
#         spec = change_audio(wf, sr)
#         spec = spec.unsqueeze(0).to(device)
#
#         with torch.no_grad():
#             y_pred = model(spec)
#             pred_ind = torch.argmax(y_pred, dim=1).item()
#             pred_class = index_to_label[pred_ind]
#         emotion_db = Emotion(
#             audio=file.filename,
#             label=pred_class
#         )
#
#         db.add(emotion_db)
#         db.commit()
#         db.refresh(emotion_db)
#
#         return {'answer_class': pred_class}
#
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

# if __name__ == '__main__':
#     uvicorn.run(audio_app, host='127.0.0.1', port=8000 )
#
