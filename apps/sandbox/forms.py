from decimal import Decimal

from django import forms

from ml_core.csv_loader import MAX_BYTES, CSVValidationError, validate_csv
from ml_core.training import MODELS


class CSVUploadForm(forms.Form):
    file = forms.FileField(
        label="Файл CSV",
        widget=forms.FileInput(attrs={"accept": ".csv", "class": "form-control"}),
        error_messages={"empty": "Файл пуст.", "required": "Выберите CSV-файл."},
    )

    def clean_file(self):
        file = self.cleaned_data["file"]
        if file.size > MAX_BYTES:
            raise forms.ValidationError("Файл больше 5 МБ.")
        try:
            self.csv_result = validate_csv(file.name, file.read(MAX_BYTES + 1))
        except CSVValidationError as exc:
            raise forms.ValidationError(str(exc)) from exc
        finally:
            file.seek(0)
        return file


class TrainingForm(forms.Form):
    target_column = forms.ChoiceField(label="Целевой столбец")
    task_type = forms.ChoiceField(label="Тип задачи", choices=[
        ("classification", "Классификация"), ("regression", "Регрессия")
    ])
    model_name = forms.ChoiceField(label="Модель")
    test_size = forms.DecimalField(
        label="Доля тестовой выборки", min_value=Decimal("0.1"), max_value=Decimal("0.5"), decimal_places=2,
        initial=Decimal("0.2"), widget=forms.NumberInput(attrs={
            "type": "range", "min": "0.1", "max": "0.5", "step": "0.01", "class": "form-range"
        }),
    )

    def __init__(self, suggestions, *args, **kwargs):
        super().__init__(*args, **kwargs)
        target = "target" if "target" in suggestions else list(suggestions)[-1]
        task = suggestions[target]
        self.initial.update(target_column=target, task_type=task, model_name=next(iter(MODELS[task])))
        self.fields["target_column"].choices = [(name, name) for name in suggestions]
        self.fields["model_name"].choices = [(name, name) for group in MODELS.values() for name in group]
        for key in ("target_column", "task_type", "model_name"):
            self.fields[key].widget.attrs["class"] = "form-select"

    def clean_test_size(self):
        return float(self.cleaned_data["test_size"])

    def clean(self):
        values = super().clean()
        task = values.get("task_type")
        model = values.get("model_name")
        if task and model and model not in MODELS[task]:
            self.add_error("model_name", "Модель не подходит к выбранному типу задачи.")
        return values
