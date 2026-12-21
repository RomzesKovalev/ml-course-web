from django import forms

from ml_core.csv_loader import MAX_BYTES, CSVValidationError, validate_csv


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
