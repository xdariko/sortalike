import argparse
import re
import tarfile
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


DATA_DIR = Path(__file__).resolve().parent / "data"
COCO_IMAGES = PurePosixPath("coco128/images/train2017")
VOC_ROOT = PurePosixPath("VOCdevkit/VOC2012")


def copy_images(images, open_image, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, member in images.items():
        with open_image(member) as source:
            data = source.read()
        destination = directory / name
        try:
            file = destination.open("xb")
        except FileExistsError:
            if destination.read_bytes() != data:
                raise ValueError(f"Файл {destination} уже существует с другим содержимым.") from None
        else:
            try:
                with file:
                    file.write(data)
            except OSError:
                destination.unlink(missing_ok=True)
                raise


def prepare_data(coco_path, voc_path, data_dir):
    with ZipFile(coco_path) as coco, tarfile.open(voc_path) as voc:
        coco_images = {}
        for member in coco.namelist():
            path = PurePosixPath(member)
            if path.parent == COCO_IMAGES and re.fullmatch(r"[0-9]{12}\.jpg", path.name):
                coco_images[path.name] = member
        if not coco_images:
            raise ValueError(f"В COCO128 нет фотографий в {COCO_IMAGES}.")

        voc_members = {PurePosixPath(member.name): member for member in voc if member.isfile()}
        train_list = VOC_ROOT / "ImageSets/Main/train.txt"
        if train_list not in voc_members:
            raise ValueError(f"В Pascal VOC нет списка {train_list}.")
        with voc.extractfile(voc_members[train_list]) as source:
            train_ids = set(source.read().decode("utf-8").split())
        if not train_ids or any(not re.fullmatch(r"[0-9]{4}_[0-9]{6}", item) for item in train_ids):
            raise ValueError("В train.txt Pascal VOC ожидаются идентификаторы вида 2007_000001.")

        train_names = {f"{item}.jpg" for item in train_ids}
        voc_images = {
            path.name: member for path, member in voc_members.items()
            if path.parent == VOC_ROOT / "JPEGImages" and path.name in train_names
        }
        missing = train_names - voc_images.keys()
        if missing:
            raise ValueError(f"В Pascal VOC отсутствуют изображения из train.txt, например {min(missing)}.")

        copy_images(coco_images, coco.open, data_dir / "train")
        copy_images(voc_images, voc.extractfile, data_dir / "gallery")
        print(f"В data/train подготовлено {len(coco_images)} изображений COCO128.")
        print(f"В data/gallery подготовлено {len(voc_images)} изображений Pascal VOC из train.")


def main():
    parser = argparse.ArgumentParser(description="Подготовка COCO128 и Pascal VOC из локальных архивов")
    parser.add_argument("coco_archive", type=Path, help="Архив coco128.zip")
    parser.add_argument("voc_archive", type=Path, help="Архив VOCtrainval_11-May-2012.tar")
    args = parser.parse_args()
    try:
        prepare_data(args.coco_archive, args.voc_archive, DATA_DIR)
    except (OSError, ValueError, BadZipFile, tarfile.TarError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
