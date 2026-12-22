"""Создать локальный .env ровно один раз."""
from pathlib import Path
import secrets

root = Path(__file__).resolve().parents[1]
sample = (root / ".env.example").read_text(encoding="utf-8")
try:
    with (root / ".env").open("x", encoding="utf-8") as file:
        file.write(sample.replace("replace_with_generated_key", secrets.token_hex(40))
                   .replace("replace_with_generated_password", secrets.token_hex(24)))
    print("Создан .env")
except FileExistsError:
    print("Существующий .env оставлен без изменений.")
