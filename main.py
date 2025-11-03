from fastapi import FastAPI
import uvicorn
from all_app.image.endpoints import cifar100, fashion, mnist, my_images
from all_app.audio.endpoints import emotion, urban, gtzan, speech, my_audios
from all_app.text.endpoints import news, my_code
import streamlit as st

all_app = FastAPI(title="All-in-One ML API")

all_app.include_router(mnist.router)
all_app.include_router(fashion.router)
all_app.include_router(cifar100.router)
all_app.include_router(my_images.router)

all_app.include_router(speech.router)
all_app.include_router(emotion.router)
all_app.include_router(urban.router)
all_app.include_router(gtzan.router)
all_app.include_router(my_audios.router)

all_app.include_router(news.router)
all_app.include_router(my_code.router)

st.title('All-in-One ML API')
with st.sidebar:
    st.header('Models')
    menu = st.radio('Choice', ['MNIST', 'FASHION', 'CIFAR100', 'My_Images', 'SPEECH', 'EMOTION', 'URBAN',
                        'GTZAN', 'My_Audio',  'NEWS', 'My_Code'])
if menu == 'MNIST':
    mnist.mnist_streamlit()

if menu == 'FASHION':
    fashion.fashion_streamlit()

if menu == 'CIFAR100':
    cifar100.cifar100_streamlit()

if menu == 'My_Images':
    my_images.my_images_streamlit()

if menu == 'SPEECH':
    speech.speech_streamlit()

if menu == 'EMOTION':
    emotion.emotion_streamlit()

if menu == 'URBAN':
    urban.urban_streamlit()

if menu == 'GTZAN':
    gtzan.gtzan_streamlit()

if menu == 'My_Audio':
    my_audios.my_audio_streamlit()

if menu == 'NEWS':
    news.news_streamlit()

if menu == 'My_Code':
    my_code.my_code_streamlit()

# if __name__ == "__main__":
#     uvicorn.run(all_app, host="127.0.0.1", port=8001)
