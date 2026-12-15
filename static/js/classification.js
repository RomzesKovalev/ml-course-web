document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("classification-form");
    const slider = document.getElementById("threshold-slider");
    const thresholdValue = document.getElementById("threshold-value");
    const resetButton = document.getElementById("reset-classification");

    const chartIds = {
        confusion_matrix: "confusion-matrix-chart",
        roc: "roc-chart",
        threshold: "threshold-chart"
    };

    const config = {
        responsive: true,
        displaylogo: false
    };

    function updateLabel() {
        thresholdValue.textContent = Number(slider.value).toFixed(2);
    }

    slider.addEventListener("input", updateLabel);

    resetButton.addEventListener("click", function () {
        slider.value = 0.5;
        updateLabel();
        htmx.trigger(form, "submit");
    });

    function renderFigures() {
        const dataElement = document.getElementById(
            "classification-figures-data"
        );

        if (!dataElement) {
            return;
        }

        const figures = JSON.parse(dataElement.textContent);

        Object.entries(chartIds).forEach(function ([name, id]) {
            const figure = figures[name];
            const chart = document.getElementById(id);

            if (!figure || !chart) {
                return;
            }

            const layout = {
                ...figure.layout,
                autosize: true,
                width: chart.clientWidth,
                height: chart.clientHeight
            };

            if (chart.data) {
                Plotly.react(
                    chart,
                    figure.data,
                    layout,
                    config
                );
            } else {
                Plotly.newPlot(
                    chart,
                    figure.data,
                    layout,
                    config
                );
            }
        });
    }

    document.body.addEventListener("htmx:beforeSwap", function (event) {
        if (event.detail.target.id !== "classification-result") {
            return;
        }

        if (event.detail.xhr.status === 400) {
            event.detail.shouldSwap = true;
            event.detail.isError = false;
        }
    });

    document.body.addEventListener("htmx:afterSettle", function (event) {
        if (event.detail.target.id === "classification-result") {
            renderFigures();
        }
    });

    updateLabel();
    renderFigures();
});