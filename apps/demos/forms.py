from django import forms


class GradientDescentForm(forms.Form):
    learning_rate = forms.FloatField(
        min_value=0.0001,
        max_value=1.0,
        initial=0.03,
        label="Скорость обучения",
    )

    iterations = forms.IntegerField(
        min_value=10,
        max_value=500,
        initial=100,
        label="Количество итераций",
    )

    initial_w = forms.FloatField(
        min_value=-1.0,
        max_value=4.0,
        initial=0.0,
        label="Начальный вес w",
    )

    initial_b = forms.FloatField(
        min_value=-2.0,
        max_value=4.0,
        initial=0.0,
        label="Начальное смещение b",
    )

class ClassificationThresholdForm(forms.Form):
    threshold = forms.FloatField(
        min_value=0.0,
        max_value=1.0,
        initial=0.5,
        label="Порог классификации",
    )