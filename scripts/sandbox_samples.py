"""Создать примеры в отдельной папке. Большой файл и сами данные в Git не попадают."""
from pathlib import Path

from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris


def export_samples(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for name, loader in [("iris", load_iris), ("breast_cancer", load_breast_cancer),
                         ("diabetes", load_diabetes)]:
        loader(as_frame=True).frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8")
    (folder / "empty.csv").write_bytes(b"")
    (folder / "not_csv.csv").write_bytes(b"%PDF-1.7\n\x00\x02")
    (folder / "too_big.csv").write_bytes(b"x,y\n" + b"1,2\n" * 1_310_720)
    (folder / "constant.csv").write_bytes(b"x,target\n" + b"".join(
        f"{i},1\n".encode() for i in range(20)
    ))
    (folder / "cities.csv").write_bytes(
        ("Город;Площадь;Комнаты;Цена\n" + "".join(
            f"{'Тула' if i % 2 else 'Омск'};{i + 25};{'' if i % 6 == 0 else 1 + i % 3};{100 + i * 7}\n"
            for i in range(30)
        )).encode("cp1251")
    )


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "sandbox_samples"
    export_samples(path)
    print(f"Примеры CSV сохранены в {path}")
