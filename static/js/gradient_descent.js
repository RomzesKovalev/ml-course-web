document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("gradient-form");
    const learningRate = document.getElementById("learning-rate");
    const iterations = document.getElementById("iterations");
    const resetButton = document.getElementById("reset-button");
    const errorBox = document.getElementById("calculation-error");

    const chartConfig = {
        responsive: true,
        displaylogo: false
    };

    function updateLabels() {
        document.getElementById("learning-rate-value").textContent =
            Number(learningRate.value).toFixed(3);

        document.getElementById("iterations-value").textContent =
            iterations.value;
    }

    function updateTrajectory(data) {
        const surface = data.loss_surface;

        const contours = {
            x: surface.w_values,
            y: surface.b_values,
            z: surface.losses,
            type: "contour",
            colorscale: "Viridis",
            reversescale: true,
            colorbar: {
                title: {text: "MSE"}
            },
            contours: {
                coloring: "heatmap",
                showlines: true
            },
            name: "Функция потерь"
        };

        const trajectory = {
            x: data.weight_history,
            y: data.bias_history,
            mode: "lines+markers",
            type: "scatter",
            name: "Траектория",
            line: {
                color: "#dc3545",
                width: 3
            },
            marker: {
                size: 5,
                color: "#dc3545"
            }
        };

        const start = {
            x: [data.weight_history[0]],
            y: [data.bias_history[0]],
            mode: "markers",
            type: "scatter",
            name: "Начальная точка",
            marker: {
                color: "#198754",
                size: 12
            }
        };

        const finish = {
            x: [data.w],
            y: [data.b],
            mode: "markers",
            type: "scatter",
            name: "Конечная точка",
            marker: {
                color: "#dc3545",
                size: 12
            }
        };

        const optimum = {
            x: [surface.optimal_w],
            y: [surface.optimal_b],
            mode: "markers",
            type: "scatter",
            name: "Оптимальные параметры",
            marker: {
                color: "#ffc107",
                size: 16,
                symbol: "star"
            }
        };

        Plotly.react(
            "trajectory-chart",
            [
                contours,
                trajectory,
                start,
                finish,
                optimum
            ],
            {
                xaxis: {
                    title: {text: "Вес w"},
                    range: [-1, 4]
                },
                yaxis: {
                    title: {text: "Смещение b"},
                    range: [-2, 4]
                },
                margin: {
                    t: 20,
                    r: 30,
                    b: 80,
                    l: 70
                },
                legend: {
                    orientation: "h",
                    y: -0.2
                },
                autosize: true
            },
            chartConfig
        );
    }

    function updateResults(data) {
        updateTrajectory(data);

        document.getElementById("mse-value").textContent =
            data.mse.toFixed(4);

        document.getElementById("weight-value").textContent =
            data.w.toFixed(4);

        document.getElementById("bias-value").textContent =
            data.b.toFixed(4);

        document.getElementById("completed-value").textContent =
            data.completed_iterations;

        document.getElementById("divergence-warning")
            .classList.toggle("d-none", !data.diverged);

        errorBox.classList.add("d-none");

        const observations = {
            x: data.x,
            y: data.y,
            mode: "markers",
            type: "scatter",
            name: "Исходные данные",
            marker: {
                color: "#0d6efd",
                size: 8
            }
        };

        const prediction = {
            x: data.x,
            y: data.predictions,
            mode: "lines",
            type: "scatter",
            name: "Линия регрессии",
            line: {
                color: "#dc3545",
                width: 3
            }
        };

        Plotly.react(
            "regression-chart",
            [observations, prediction],
            {
                xaxis: {title: {text: "Признак X"}},
                yaxis: {title: {text: "Значение Y"}},
                margin: {t: 20, r: 20, b: 60, l: 70},
                legend: {orientation: "h"},
                autosize: true
            },
            chartConfig
        );

        const loss = {
            x: data.loss_history.map((_, index) => index),
            y: data.loss_history,
            mode: "lines",
            type: "scatter",
            name: "MSE",
            line: {
                color: "#198754",
                width: 3
            }
        };

        Plotly.react(
            "loss-chart",
            [loss],
            {
                xaxis: {title: {text: "Итерация"}},
                yaxis: {
                    title: {text: "Ошибка MSE"},
                    type: "log"
                },
                margin: {t: 20, r: 20, b: 60, l: 70},
                autosize: true
            },
            chartConfig
        );
    }

    learningRate.addEventListener("input", updateLabels);
    iterations.addEventListener("input", updateLabels);

    form.addEventListener("htmx:afterRequest", function (event) {
        if (event.detail.successful) {
            try {
                const data = JSON.parse(event.detail.xhr.responseText);
                updateResults(data);
            } catch (error) {
                errorBox.classList.remove("d-none");
                console.error(error);
            }
        } else if (event.detail.xhr.status !== 0) {
            errorBox.classList.remove("d-none");
        }
    });

    resetButton.addEventListener("click", function () {
        learningRate.value = "0.03";
        iterations.value = "100";

        updateLabels();
        form.requestSubmit();
    });

    updateLabels();
    form.requestSubmit();
});