from fastapi import FastAPI, HTTPException, UploadFile, File, APIRouter, Depends
import uvicorn
import torch
import torchaudio
import torch.nn as nn
import torch.optim as op
import torch.optim as optim
from torchaudio import transforms
import torch.nn.functional as F
import io
import soundfile as sf
from pathlib import Path
from all_app.db.database import SessionLocal
from all_app.db.models import Urban
from sqlalchemy.orm import Session
from streamlit_option_menu import option_menu
import streamlit as st


class Urban_Music(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((64, 64)),

        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((32, 32)),

        nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((16, 16)),

        nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8)),
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512*8*8, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, len(classes))
    )

  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x


BASE_DIR = Path(__file__).resolve().parent.parent.parent

label_urban = BASE_DIR / 'label_urban.pth'
model_urban = BASE_DIR / 'model_urban.pth'

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
transform = transforms.MelSpectrogram(
    sample_rate = 22050,
    n_mels = 64
)
max_len = 500

classes = torch.load(label_urban)
index_to_label = {ind : lab for ind, lab in enumerate(classes)}
model = Urban_Music()
model.load_state_dict(torch.load(model_urban, map_location=device))
model.to(device)
model.eval()

def change_audio(waveform, sr):
    if sr != 22050:
        waveform = torchaudio.transforms.Resample(sr, 22050)(waveform)

    if transform:
        spec = transform(waveform)
    else:
        spec = waveform

    if spec.shape[-1] > max_len:
        spec = spec[:, :, :max_len]
    elif spec.shape[-1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[-1]))

    return spec.squeeze(0)

router = APIRouter(prefix="/urban", tags=["Urban"])

def urban_streamlit():
    st.set_page_config(page_title="🌏 Define Urban", page_icon="🏙️", layout="centered")

    # --- Заголовок ---
    st.markdown("<h1 style='text-align:center;color:#00d4ff'>🌏 Define Urban</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center;color:#cccccc;'>Загрузите аудио или запишите шум — и получите распознанный тип звука 🏙️</p>",
        unsafe_allow_html=True)

    # --- Меню выбора режима ---
    selected = option_menu(
        None,
        ["📁 Загрузить файл", "🎤 Диктовать шум"],
        icons=["upload", "mic"],
        menu_icon="cast",
        default_index=0,
        orientation="horizontal",
        styles={
            "container": {"padding": "0!important", "background-color": "#0f2027"},
            "icon": {"color": "#00d4ff", "font-size": "20px"},
            "nav-link": {
                "color": "white",
                "font-size": "16px",
                "text-align": "center",
                "margin": "5px",
                "border-radius": "10px",
                "transition": "0.3s",
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg, #00c6ff, #0072ff)",
                "color": "white",
                "box-shadow": "0 0 10px #0072ff88",
            },
        },
    )

    # --- Режим: загрузка файла ---
    if selected == "📁 Загрузить файл":
        st.subheader("📁 Загрузите аудиофайл (.wav)")
        file = st.file_uploader("Выберите аудиофайл", type=["wav"])

        if not file:
            st.warning("Пожалуйста, загрузите аудиофайл")
        else:
            st.audio(file)
            if st.button("🚀 Распознать шум"):
                with st.spinner("Анализируем шум... 🔊"):
                    try:
                        data = file.read()
                        if not data:
                            raise HTTPException(status_code=400, detail="Пустой файл")

                        wf, sr = sf.read(io.BytesIO(data), dtype="float32")
                        if wf.ndim == 2:
                            wf = wf.mean(axis=1)  # преобразование в моно
                        wf = torch.tensor(wf).unsqueeze(0)

                        # --- Преобразование и предсказание ---
                        spec = change_audio(wf, sr).unsqueeze(0).to(device)
                        with torch.no_grad():
                            y_pred = model(spec)
                            pred_ind = torch.argmax(y_pred, dim=1).item()
                            pred_class = index_to_label[pred_ind]

                        # --- Сохранение результата в БД ---
                        db: Session = next(get_db())
                        urban_db = Urban(audio=file.name, label=pred_class)
                        db.add(urban_db)
                        db.commit()
                        db.refresh(urban_db)

                        st.success(f"🏙️ Распознан шум: **{pred_class}**")
                        st.balloons()

                    except Exception as e:
                        st.error(f"Ошибка: {str(e)}")

    # --- Режим: запись звука ---
    elif selected == "🎤 Диктовать шум":
        st.subheader("🎤 Запишите окружающий звук")
        st.info("Нажмите, чтобы записать окружающий шум (транспорт, улица, дождь и т.п.)")

        audio_value = st.audio_input("Запись звука", sample_rate=48000)

        if audio_value:
            st.audio(audio_value)
            if st.button("🚀 Распознать"):
                with st.spinner("Распознаём шум... 🌆"):
                    try:
                        audio_bytes = audio_value.read()
                        wf, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
                        if wf.ndim == 2:
                            wf = wf.mean(axis=1)
                        wf = torch.tensor(wf).unsqueeze(0)

                        spec = change_audio(wf, sr).unsqueeze(0).to(device)
                        with torch.no_grad():
                            y_pred = model(spec)
                            pred_ind = torch.argmax(y_pred, dim=1).item()
                            pred_class = index_to_label[pred_ind]

                        st.success(f"🌇 Распознан шум: **{pred_class}**")
                        st.snow()

                    except Exception as e:
                        st.error(f"Ошибка: {str(e)}")
#
# @router.post('/predict/')
# async def predict_audio(file: UploadFile = File(...), db: Session = Depends(get_db)):
#     try:
#         data = await file.read()
#         if not data:
#             raise HTTPException(status_code=400, detail='Пустой файл')
#         wf, sr = sf.read(io.BytesIO(data), dtype='float32')
#         if wf.ndim == 2:
#             wf = wf.mean(axis=1)
#         wf = torch.tensor(wf).unsqueeze(0)
#         spec = change_audio(wf, sr).unsqueeze(0).to(device)
#         with torch.no_grad():
#             y_pred = model(spec)
#             pred_ind = torch.argmax(y_pred, dim=1).item()
#             pred_class = index_to_label[pred_ind]
#         urban_db = Urban(
#             audio=file.filename,
#             label=pred_class
#         )
#
#         db.add(urban_db)
#         db.commit()
#         db.refresh(urban_db)
#
#         return {'answer_class': pred_class}
#
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# if __name__ == '__main__':
#     uvicorn.run(audio_app, host='127.0.0.1', port=8000 )