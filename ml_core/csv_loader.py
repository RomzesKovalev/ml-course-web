"""Проверка CSV до сохранения. Модуль не зависит от Django."""
import csv
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 50


class CSVValidationError(ValueError):
    pass


def _decode(content):
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise CSVValidationError("Сохраните CSV в кодировке UTF-8 или Windows-1251.")


def _records(text, delimiter):
    reader = csv.reader(StringIO(text, newline=""), delimiter=delimiter, strict=True)
    for row in reader:
        if row:
            yield row


def _structure(text, delimiter):
    rows = _records(text, delimiter)
    header = [name.strip() for name in next(rows, [])]
    if len(header) < 2:
        raise CSVValidationError("Не удалось определить разделитель. Нужны запятая или точка с запятой и минимум два столбца.")
    if len(header) > MAX_COLUMNS:
        raise CSVValidationError("В файле больше 50 столбцов.")
    if not all(header) or len(set(header)) != len(header):
        raise CSVValidationError("У каждого столбца должно быть своё непустое название.")
    if any(len(name) > 255 for name in header):
        raise CSVValidationError("Сократите названия столбцов до 255 символов.")
    count = 0
    for count, row in enumerate(rows, 1):
        if count > MAX_ROWS:
            raise CSVValidationError("В файле больше 50 000 строк.")
        if len(row) != len(header):
            raise CSVValidationError(f"В записи {count} неверное число полей. Проверьте разделители.")
    if not count:
        raise CSVValidationError("После заголовка нет данных.")
    return header, count


def load_csv(file, encoding, delimiter):
    # Django FieldFile и BytesIO должны одинаково обрабатывать Windows-1251.
    raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise CSVValidationError("Файл больше 5 МБ.")
    try:
        df = pd.read_csv(StringIO(raw.decode(encoding)), sep=delimiter, low_memory=False,
                         compression=None, nrows=MAX_ROWS + 1)
    except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
        raise CSVValidationError("Не удалось прочитать таблицу. Проверьте формат CSV.") from exc
    df.columns = df.columns.str.strip()
    return df


def validate_csv(filename, content):
    if Path(filename).suffix.lower() != ".csv":
        raise CSVValidationError("Выберите файл с расширением .csv.")
    if len(content) > MAX_BYTES:
        raise CSVValidationError("Файл больше 5 МБ.")
    if any(b < 32 and b not in (9, 10, 13) for b in content):
        raise CSVValidationError("Обнаружены двоичные данные. Нужен текстовый CSV.")
    text, encoding = _decode(content)
    if not text.strip():
        raise CSVValidationError("Файл пуст.")
    first = next(iter(StringIO(text.lstrip("\r\n"), newline="")), "")
    # Сначала проверяем наиболее вероятный вариант, затем второй.
    errors = []
    for sep in sorted((",", ";"), key=first.count, reverse=True):
        try:
            header, count = _structure(text, sep)
            df = load_csv(BytesIO(content), encoding, sep)
            if list(df.columns) != header or len(df) != count:
                raise CSVValidationError("Проверьте заголовок и строки CSV.")
            if df.dropna(how="all").empty:
                raise CSVValidationError("В таблице нет заполненных значений.")
            return dict(dataframe=df, encoding=encoding, delimiter=sep, row_count=count,
                        column_count=len(header), file_size=len(content))
        except csv.Error:
            errors.append("Ошибка формата CSV. Проверьте кавычки и длину полей.")
        except CSVValidationError as exc:
            errors.append(str(exc))
    raise CSVValidationError(errors[0])
