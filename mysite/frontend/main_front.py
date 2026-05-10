import streamlit as st
from mnst_front import check_mnst
from cifar10_front import cifar10_check
from flowers_front import flowers_check
from vegetables import check_vegetables


with st.sidebar:
    name =st.radio('Pytorch model', ['Info', 'Mnst', 'Cifar10', 'Flowers', 'Vegetables'])

if name == 'Info':
    st.title('Welcome')
    st.text('MNIST - Это хорошо известный набор данных, содержащий изображения рукописных цифр.')
    st.text('Cifar10 - Это набор цветных изображений объектов, используемый для обучения компьютера распознаванию изображений.')
    st.text('Flower - Распознает цветы')
    st.text('Vegetables - Распознает овощи')

elif name == 'Mnst':
    check_mnst()

elif name == 'Cifar10':
    cifar10_check()

elif name == 'Flowers':
    flowers_check()

elif name == 'Vegetables':
    check_vegetables()