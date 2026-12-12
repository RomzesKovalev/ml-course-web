document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("gradient-form");

    const learningRateSlider = document.getElementById(
        "learning-rate-slider"
    );

    const learningRateInput = document.getElementById(
        "learning-rate-input"
    );

    const iterationsSlider = document.getElementById(
        "iterations-slider"
    );

    const initialWSlider = document.getElementById(
        "initial-w-slider"
    );

    const initialBSlider = document.getElementById(
        "initial-b-slider"
    );

    const resetButton = document.getElementById(
        "reset-gradient"
    );

    function updateLabels() {
        const learningRate = Math.pow(
            10,
            Number(learningRateSlider.value)
        );

        learningRateInput.value = learningRate.toFixed(8);

        document.getElementById(
            "learning-rate-value"
        ).textContent = Number(
            learningRate.toFixed(6)
        ).toString();

        document.getElementById(
            "iterations-value"
        ).textContent = iterationsSlider.value;

        document.getElementById(
            "initial-w-value"
        ).textContent = Number(
            initialWSlider.value
        ).toFixed(1);

        document.getElementById(
            "initial-b-value"
        ).textContent = Number(
            initialBSlider.value
        ).toFixed(1);
    }

    form.addEventListener("input", updateLabels, true);

    resetButton.addEventListener("click", function () {
        learningRateSlider.value = Math.log10(0.03);
        iterationsSlider.value = 100;
        initialWSlider.value = 0;
        initialBSlider.value = 0;

        updateLabels();

        htmx.trigger(form, "submit");
    });

    document.body.addEventListener(
        "htmx:beforeSwap",
        function (event) {
            if (
                event.detail.target.id === "gradient-result"
                && event.detail.xhr.status === 400
            ) {
                event.detail.shouldSwap = true;
                event.detail.isError = false;
            }
        }
    );

    document.body.addEventListener(
        "htmx:beforeSwap",
        function (event) {
            if (event.detail.target.id !== "gradient-result") {
                return;
            }

            if (!event.detail.shouldSwap) {
                return;
            }

            [
                "regression-chart",
                "loss-chart",
                "trajectory-chart"
            ].forEach(function (id) {
                const chart = document.getElementById(id);

                if (chart && chart.data) {
                    Plotly.purge(chart);
                }
            });
        }
    );

    function renderFigures() {
        const dataElement = document.getElementById(
            "gradient-figures-data"
        );

        if (!dataElement) {
            return;
        }

        const figures = JSON.parse(
            dataElement.textContent
        );

        const chartIds = {
            regression: "regression-chart",
            loss: "loss-chart",
            trajectory: "trajectory-chart"
        };

        Object.entries(chartIds).forEach(
            function ([name, id]) {
                const figure = figures[name];
                const chart = document.getElementById(id);

                if (!figure || !chart) {
                    return;
                }

                Plotly.newPlot(
                    chart,
                    figure.data,
                    figure.layout,
                    {
                        responsive: true,
                        displaylogo: false
                    }
                );
            }
        );
    }

    document.body.addEventListener(
        "htmx:afterSwap",
        function (event) {
            if (event.detail.target.id === "gradient-result") {
                renderFigures();
            }
        }
    );

    updateLabels();
    renderFigures();
});