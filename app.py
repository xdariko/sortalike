import pickle

import streamlit as st

from retrieval import (
    GALLERY_DIR,
    IMAGE_EXTENSIONS,
    INDEX_PATH,
    VOCABULARY_PATH,
    encode_image,
    load_search,
    read_image,
    search_images,
)


@st.cache_resource
def cached_search(vocabulary_mtime, index_mtime):
    # При изменении словаря или индекса Streamlit обновит кэш.
    return load_search(VOCABULARY_PATH, INDEX_PATH, GALLERY_DIR)


st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
st.title("Поиск похожих изображений")

try:
    vocabulary, paths, neighbors = cached_search(
        VOCABULARY_PATH.stat().st_mtime_ns,
        INDEX_PATH.stat().st_mtime_ns,
    )
except FileNotFoundError:
    st.info("Подготовьте словарь и каталог командами `python prepare.py train` и `python prepare.py index`.")
    st.stop()
except (OSError, TypeError, ValueError, EOFError, pickle.UnpicklingError) as error:
    st.error(f"Не удалось загрузить каталог. {error}")
    st.stop()

with st.form("search"):
    uploaded_file = st.file_uploader("Загрузите изображение", type=IMAGE_EXTENSIONS)
    count = st.number_input(
        "Число результатов", min_value=1, max_value=len(paths), value=min(5, len(paths))
    )
    submitted = st.form_submit_button("Найти", type="primary")

if not submitted:
    st.stop()
if uploaded_file is None:
    st.info("Сначала загрузите изображение.")
    st.stop()

image = read_image(uploaded_file)
if image is None:
    st.error("Не удалось открыть файл как изображение.")
    st.stop()

st.subheader("Ваше изображение")
st.image(image, width=320)
vector = encode_image(image, vocabulary)
if vector is None:
    st.info("На изображении мало деталей для поиска. Попробуйте загрузить другое.")
    st.stop()

results = search_images(neighbors, paths, vector, count)
if len(results) < count:
    st.warning(f"Доступно изображений: {len(results)} из {count}.")
if results:
    st.subheader("Похожие изображения")
    thumbnails = [thumbnail for _, _, thumbnail in results]
    captions = [f"{path.name} · {distance:.3f}" for path, distance, _ in results]
    st.image(thumbnails, caption=captions, width=200)
