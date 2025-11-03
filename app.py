# import streamlit as st
# import requests
# import numpy as np
# from PIL import Image
# import io
#
# # Базовый URL вашего API
# API_BASE = "http://127.0.0.1:8001"
#
#
# # Функция для вызова API
# @st.cache_data
# def predict_api(endpoint, data):
#     url = f"{API_BASE}/{endpoint}"
#     try:
#         response = requests.post(url, files=data if 'file' in data else data)
#         return response.json() if response.status_code == 200 else {"error": response.text}
#     except Exception as e:
#         return {"error": str(e)}
#
#
# # Стилизация для тёмной темы
# st.markdown("""
# <style>
# .stApp { background-color: #000; color: #fff; }
# .css-1d391kg { background-color: #000; }
# </style>
# """, unsafe_allow_html=True)
#
# # Боковое меню
# st.set_page_config(page_title="ML App", layout="wide")
# menu = st.sidebar.radio(
#     "Выберите модель:",
#     options=["MNIST", "Fashion", "CIFAR100", "Speech", "Emotion", "Urban", "GTZAN", "News"]
# )
#
# # Главная страница
# if menu == "MNIST":
#     st.header("MNIST: Распознавание рукописных цифр")
#     st.write("Загрузите изображение (28x28 пикселей, ч/б).")
#
#     uploaded_file = st.file_uploader("Загрузите изображение", type=["png", "jpg"])
#     if uploaded_file:
#         image = Image.open(uploaded_file)
#         st.image(image, caption="Загруженное изображение", width=200)
#
#         img_array = np.array(image.resize((28, 28)).convert('L')) / 255.0
#         img_bytes = io.BytesIO()
#         Image.fromarray((img_array * 255).astype(np.uint8)).save(img_bytes, format='PNG')
#         files = {'image': ('image.png', img_bytes.getvalue(), 'image/png')}
#
#         if st.button("Предсказать"):
#             result = predict_api("mnist/predict", files)
#             st.json(result)
#
# elif menu == "Fashion":
#     st.header("Fashion MNIST: Классификация одежды")
#     st.write("Загрузите изображение одежды (28x28 пикселей).")
#
#     uploaded_file = st.file_uploader("Загрузите изображение", type=["png", "jpg"])
#     if uploaded_file:
#         image = Image.open(uploaded_file)
#         st.image(image, width=200)
#
#         img_array = np.array(image.resize((28, 28)).convert('L')) / 255.0
#         img_bytes = io.BytesIO()
#         Image.fromarray((img_array * 255).astype(np.uint8)).save(img_bytes, format='PNG')
#         files = {'image': ('image.png', img_bytes.getvalue(), 'image/png')}
#
#         if st.button("Предсказать"):
#             result = predict_api("fashion/predict", files)
#             st.json(result)
#
# elif menu == "CIFAR100":
#     st.header("CIFAR-100: Классификация изображений")
#     st.write("Загрузите цветное изображение (32x32 пикселя).")
#
#     uploaded_file = st.file_uploader("Загрузите изображение", type=["png", "jpg"])
#     if uploaded_file:
#         image = Image.open(uploaded_file)
#         st.image(image, width=200)
#
#         img_array = np.array(image.resize((32, 32))) / 255.0
#         img_bytes = io.BytesIO()
#         Image.fromarray((img_array * 255).astype(np.uint8)).save(img_bytes, format='PNG')
#         files = {'image': ('image.png', img_bytes.getvalue(), 'image/png')}
#
#         if st.button("Предсказать"):
#             result = predict_api("cifar100/predict", files)
#             st.json(result)
#
# elif menu == "Speech":
#     st.header("Speech: Распознавание речи")
#     st.write("Загрузите аудио-файл (WAV или MP3).")
#
#     uploaded_file = st.file_uploader("Загрузите аудио", type=["wav", "mp3"])
#     if uploaded_file:
#         st.audio(uploaded_file)
#
#         files = {'audio': uploaded_file}
#         if st.button("Транскрибировать"):
#             result = predict_api("speech/predict", files)
#             st.write("Распознанный текст:", result.get("text", "Ошибка"))
#
# elif menu == "Emotion":
#     st.header("Emotion: Анализ эмоций по голосу")
#     st.write("Загрузите аудио с речью.")
#
#     uploaded_file = st.file_uploader("Загрузите аудио", type=["wav", "mp3"])
#     if uploaded_file:
#         st.audio(uploaded_file)
#
#         files = {'audio': uploaded_file}
#         if st.button("Анализировать эмоции"):
#             result = predict_api("emotion/predict", files)
#             st.json(result)
#
# elif menu == "Urban":
#     st.header("Urban: Анализ аудио (Urban Sound)")
#     st.write("Загрузите аудио-файл (WAV или MP3).")
#
#     uploaded_file = st.file_uploader("Загрузите аудио", type=["wav", "mp3"])
#     if uploaded_file:
#         st.audio(uploaded_file)
#
#         files = {'audio': uploaded_file}
#         if st.button("Анализировать"):
#             result = predict_api("urban/predict", files)
#             st.json(result)
#
# elif menu == "GTZAN":
#     st.header("GTZAN: Классификация жанров музыки")
#     st.write("Загрузите аудио-файл (WAV или MP3).")
#
#     uploaded_file = st.file_uploader("Загрузите аудио", type=["wav", "mp3"])
#     if uploaded_file:
#         st.audio(uploaded_file)
#
#         files = {'audio': uploaded_file}
#         if st.button("Предсказать жанр"):
#             result = predict_api("gtzan/predict", files)
#             st.json(result)
#
# elif menu == "News":
#     st.header("News: Анализ текста новостей")
#     st.write("Введите текст новости или загрузите файл.")
#
#     text_input = st.text_area("Введите текст")
#     uploaded_file = st.file_uploader("Загрузите текстовый файл", type=["txt"])
#
#     if text_input or uploaded_file:
#         data = {"text": text_input} if text_input else {"text": uploaded_file.read().decode("utf-8")}
#         if st.button("Анализировать"):
#             result = predict_api("news/predict", data)
#             st.json(result)
#
# # Футер
# st.sidebar.markdown("---")
# st.sidebar.markdown("ML App v0.1")