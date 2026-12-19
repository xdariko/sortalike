import argparse
import csv
import io
import json
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.cluster import KMeans

from retrieval import (
    GALLERY_DIR,
    IMAGE_EXTENSIONS,
    INDEX_COLUMNS,
    INDEX_PATH,
    TRAIN_DIR,
    VOCABULARY_PATH,
    encode_image,
    extract_descriptors,
    load_vocabulary,
    read_image,
    vocabulary_id,
)


SEED = 42
CLUSTERS = 512
MAX_DESCRIPTORS = 200_000
GALLERY_SIZE = 1500


def image_paths(directory):
    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix[1:].lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"В папке {directory} нет изображений.")
    return paths


def write_artifact(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            file.write(content)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def train_vocabulary(directory, output):
    """Группируем дескрипторы SIFT в визуальные слова."""
    paths = image_paths(directory)
    blocks = []
    for path in paths:
        image = read_image(path)
        if image is None:
            continue
        descriptors = extract_descriptors(image)
        if descriptors is not None:
            blocks.append(descriptors)

    descriptor_count = sum(len(block) for block in blocks)
    print(f"Изображений с признаками: {len(blocks)}. Пропущено: {len(paths) - len(blocks)}.")
    print(f"Собрано дескрипторов: {descriptor_count}.")
    if min(descriptor_count, MAX_DESCRIPTORS) < CLUSTERS:
        raise ValueError(f"Для {CLUSTERS} кластеров нужно не меньше {CLUSTERS} дескрипторов.")

    descriptors = np.concatenate(blocks)
    if len(descriptors) > MAX_DESCRIPTORS:
        rng = np.random.default_rng(SEED)
        selection = rng.choice(len(descriptors), size=MAX_DESCRIPTORS, replace=False)
        descriptors = descriptors[selection]

    print(f"Обучение K-Means на {len(descriptors)} дескрипторах, кластеров: {CLUSTERS}.")
    vocabulary = KMeans(n_clusters=CLUSTERS, n_init=1, random_state=SEED).fit(descriptors)
    write_artifact(output, pickle.dumps(vocabulary))
    print(f"Словарь сохранён в {output}.")


def build_index(directory, vocabulary_path, output):
    """Сохраняем путь и гистограмму каждого снимка галереи."""
    vocabulary = load_vocabulary(vocabulary_path)
    prefix = vocabulary_id(vocabulary)
    paths = image_paths(directory)
    if len(paths) > GALLERY_SIZE:
        rng = np.random.default_rng(SEED)
        paths = [paths[position] for position in rng.permutation(len(paths))]

    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(INDEX_COLUMNS)
    indexed = 0
    skipped = 0
    for path in paths:
        image = read_image(path)
        vector = encode_image(image, vocabulary) if image is not None else None
        if vector is None:
            skipped += 1
            continue

        indexed += 1
        relative_path = path.relative_to(directory).as_posix()
        writer.writerow((f"{prefix}:{indexed}", relative_path, json.dumps(vector.tolist())))
        if indexed == GALLERY_SIZE:
            break

    if not indexed:
        raise ValueError("В базе нет изображений с дескрипторами SIFT.")
    write_artifact(output, table.getvalue().encode("utf-8"))
    print(f"Проиндексировано: {indexed}. Пропущено: {skipped}. Каталог сохранён в {output}.")


def main():
    parser = argparse.ArgumentParser(description="Подготовка поиска похожих изображений")
    parser.add_argument(
        "command",
        choices=("train", "index"),
        help="train обучает словарь, index строит каталог",
    )
    args = parser.parse_args()

    try:
        if args.command == "train":
            train_vocabulary(TRAIN_DIR, VOCABULARY_PATH)
        else:
            build_index(GALLERY_DIR, VOCABULARY_PATH, INDEX_PATH)
    except (OSError, TypeError, ValueError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
