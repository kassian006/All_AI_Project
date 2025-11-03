import io
import torch
from fastapi import Depends, HTTPException, APIRouter, UploadFile, File
from all_app.db.database import SessionLocal
import os
from pathlib import Path
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from all_app.db.models import Mnist
from sqlalchemy.orm import Session
import streamlit as st
from streamlit_option_menu import option_menu
from streamlit_drawable_canvas import st_canvas


router = APIRouter(prefix='/mnist', tags=['MNIST'])

class ImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


model = ImageCNN()

BASE_DIR = Path(__file__).resolve().parent.parent.parent

model_mnist = BASE_DIR / 'model_mnist.pth'

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.load_state_dict(torch.load(model_mnist, map_location=device))
model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

def mnist_streamlit():
    st.set_page_config(page_title="🧠 Define Numbers (MNIST)", layout="centered")
    st.markdown("<h1 style='text-align:center;color:#00d4ff'>🧠 Define Numbers (MNIST)</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center;color:#cccccc;'>Распознавание рукописных цифр из изображений или рисунков ✏️</p>",
        unsafe_allow_html=True)

    # ---------- Меню ----------
    selected = option_menu(
        None,
        ["📁 Загрузить файл", "✏️ Нарисовать цифру", "📜 История"],
        icons=["upload", "edit", "clock-history"],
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
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg, #00c6ff, #0072ff)",
                "color": "white",
                "box-shadow": "0 0 10px #0072ff88",
            },
        },
    )

    # ---------- 1. Загрузка изображения ----------
    if selected == "📁 Загрузить файл":
        st.subheader("📁 Загрузите изображение с цифрой")
        file = st.file_uploader("Выберите файл", type=["png", "jpg", "jpeg", "svg"])

        if not file:
            st.info("Загрузите изображение с цифрой")
        else:
            st.image(file)
            if st.button("🚀 Распознать"):
                with st.spinner("Распознаём цифру... 🔢"):
                    try:
                        image_data = file.read()
                        img = Image.open(io.BytesIO(image_data)).convert("L")
                        image_tensor = transform(img).unsqueeze(0).to(device)

                        with torch.no_grad():
                            y_pred = model(image_tensor)
                            predicted = y_pred.argmax(dim=1).item()

                        # Сохраняем в БД
                        db: Session = next(get_db())
                        mnist_db = Mnist(image=file.name, label=str(predicted))
                        db.add(mnist_db)
                        db.commit()
                        db.refresh(mnist_db)

                        st.success(f"✅ Распознанная цифра: **{predicted}**")
                        st.balloons()

                    except Exception as e:
                        st.error(f"Ошибка: {str(e)}")

    # ---------- 2. Рисование ----------
    elif selected == "✏️ Нарисовать цифру":
        st.subheader("✏️ Нарисуйте цифру ниже:")
        canvas_result = st_canvas(
            fill_color="black",
            stroke_width=10,
            stroke_color="white",
            background_color="black",
            width=200,
            height=200,
            drawing_mode="freedraw",
            key="canvas",
        )

        if st.button("🚀 Распознать рисунок"):
            if canvas_result.image_data is not None:
                with st.spinner("Анализ рисунка... ✍️"):
                    try:
                        # Преобразуем изображение с canvas
                        img = Image.fromarray((canvas_result.image_data[:, :, 0]).astype("uint8"))
                        img = img.convert("L")
                        image_tensor = transform(img).unsqueeze(0).to(device)

                        with torch.no_grad():
                            y_pred = model(image_tensor)
                            predicted = y_pred.argmax(dim=1).item()

                        db: Session = next(get_db())
                        mnist_db = Mnist(image="drawn_digit.png", label=str(predicted))
                        db.add(mnist_db)
                        db.commit()
                        db.refresh(mnist_db)

                        st.success(f"🧮 Распознанная цифра: **{predicted}**")
                        st.snow()

                    except Exception as e:
                        st.error(f"Ошибка: {str(e)}")
            else:
                st.warning("✏️ Сначала нарисуйте цифру!")

    # ---------- 3. История ----------
    elif selected == "📜 История":
        st.subheader("📜 История распознаваний")
        db: Session = next(get_db())
        history = db.query(Mnist).order_by(Mnist.id.desc()).limit(10).all()

        if not history:
            st.info("История пока пуста 🕒")
        else:
            for item in history:
                st.markdown(f"""
                <div style='background:#1a1a2e;padding:10px;border-radius:10px;margin-bottom:10px;'>
                    <b>🗂 Файл:</b> {item.image}<br>
                    <b>🔢 Цифра:</b> <span style='color:#00d4ff'>{item.label}</span>
                </div>
                """, unsafe_allow_html=True)

#
# @router.post('/predict')
# async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
#     try:
#         image_data = await file.read()
#         img = Image.open(io.BytesIO(image_data))
#         image_tensor = transform(img).unsqueeze(0).to(device)
#
#         with torch.no_grad():
#             y_pred = model(image_tensor)
#             predicted = y_pred.argmax(dim=1).item()
#         mnist_db = Mnist(
#             image=file.filename,
#             label=[predicted]
#         )
#
#         db.add(mnist_db)
#         db.commit()
#         db.refresh(mnist_db)
#
#         return {'answer_class': predicted}
#
#     except Exception as e:
#         return {'Error': str(e)}
