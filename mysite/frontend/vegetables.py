import streamlit as st
import requests

def check_vegetables():
    api_url = 'http://127.0.0.1:8000/vegetables_predict/'

    st.title('Vegetables Клавсификация')

    upload_image = st.file_uploader('Загрузите изоброжение', type=['png', 'jpg', 'jpeg'])

    if not upload_image:
        st.info('Загрузите изображение')
    else:
        st.image(upload_image)


    if st.button('Predict'):
        response = requests.post(api_url, files={'image': upload_image}, timeout=10)
        if response.status_code == 200:
            res = response.json()
            st.success(res)

        else:
            st.error(f'Ошибка, {response.status_code}')