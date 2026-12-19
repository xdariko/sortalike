import csv
import hashlib
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "data" / "train"
GALLERY_DIR = ROOT / "data" / "gallery"
VOCABULARY_PATH = ROOT / "artifacts" / "vocabulary.pkl"
INDEX_PATH = ROOT / "artifacts" / "index.csv"
IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp", "tiff")
INDEX_COLUMNS = ("id", "path", "vector")


def read_image(source):
    try:
        with Image.open(source, formats=("PNG", "JPEG", "WEBP", "TIFF")) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def extract_descriptors(image):
    """Описываем окрестность каждой ключевой точки 128 числами."""
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    _, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is not None and descriptors.size:
        return descriptors
    return None


def encode_image(image, vocabulary):
    """Строим нормированную гистограмму визуальных слов."""
    descriptors = extract_descriptors(image)
    if descriptors is None:
        return None

    words = vocabulary.predict(descriptors)
    histogram = np.bincount(words, minlength=vocabulary.n_clusters).astype(np.float32)
    return histogram / np.linalg.norm(histogram)


def load_vocabulary(path):
    with path.open("rb") as file:
        vocabulary = pickle.load(file)

    if not isinstance(vocabulary, KMeans) or not hasattr(vocabulary, "cluster_centers_"):
        raise ValueError("Некорректный словарь SIFT. Обучите его заново командой python prepare.py train.")
    return vocabulary


def vocabulary_id(vocabulary):
    """По центрам кластеров проверяем, каким словарём собран индекс."""
    return hashlib.sha256(vocabulary.cluster_centers_.tobytes()).hexdigest()[:16]


def load_catalog(path, gallery_dir, vocabulary):
    paths = []
    vectors = []
    ids = set()
    prefix = f"{vocabulary_id(vocabulary)}:"
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(INDEX_COLUMNS):
            raise ValueError("В каталоге должны быть столбцы id, path и vector.")
        for row in reader:
            image_id = row["id"]
            if not image_id or not image_id.startswith(prefix):
                raise ValueError("Каталог собран с другим словарём. Пересоберите каталог.")
            if image_id in ids or not row["path"] or not row["vector"]:
                raise ValueError(f"Некорректная запись каталога ({image_id}).")
            vector = np.array(json.loads(row["vector"]), dtype=np.float32)
            if vector.shape != (vocabulary.n_clusters,) or not np.isclose(np.linalg.norm(vector), 1.0):
                raise ValueError(f"Некорректный вектор в каталоге ({image_id}).")
            ids.add(image_id)
            paths.append(gallery_dir / row["path"])
            vectors.append(vector)

    if not vectors:
        raise ValueError("Каталог пуст. Добавьте изображения и пересоберите каталог.")
    return paths, np.stack(vectors)


def load_search(vocabulary_path, index_path, gallery_dir):
    vocabulary = load_vocabulary(vocabulary_path)
    paths, vectors = load_catalog(index_path, gallery_dir, vocabulary)
    neighbors = NearestNeighbors(metric="cosine").fit(vectors)
    return vocabulary, paths, neighbors


def search_images(neighbors, paths, query_vector, count):
    """Возвращаем ближайшие фотографии в порядке роста расстояния."""
    count = min(count, len(paths))
    if count < 1:
        return []

    distances, positions = neighbors.kneighbors(query_vector.reshape(1, -1), n_neighbors=count)
    results = []
    for distance, position in zip(distances[0], positions[0]):
        path = paths[position]
        image = read_image(path)
        if image is not None:
            results.append((path, float(distance), image))
    return results
