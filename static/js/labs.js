(() => {
    const form = document.querySelector("#lab-form");
    const step = document.querySelector("#id_step");
    const result = document.querySelector("#lab-result");
    function labels() {
        form.querySelectorAll("output").forEach(out => {
            out.value = document.getElementById(out.htmlFor[0]).value;
        });
    }
    function draw() {
        const state = result.querySelector(".lab-values");
        if (!state) return;
        if (step) {
            step.value = state.dataset.step;
            for (const button of form.querySelectorAll("button[data-step]")) {
                button.disabled = state.dataset.finished === "yes" && button.dataset.step !== "0";
            }
        }
        const graphs = JSON.parse(document.getElementById("lab-graphs").textContent);
        graphs.forEach((g, i) => Plotly.newPlot("graph-" + i, g.data, g.layout,
            {responsive: true, displaylogo: false}));
    }
    form.addEventListener("input", () => {
        if (step) step.value = 0;
        labels();
    });
    form.addEventListener("submit", e => {
        if (!step) return;
        const action = e.submitter?.dataset.step || "0";
        step.value = action === "next" ? +result.querySelector(".lab-values").dataset.step + 1 : action;
    }, true);
    result.addEventListener("htmx:afterSettle", draw);
    form.addEventListener("htmx:responseError", () => {
        document.querySelector("#pending").textContent = "Не удалось обновить график. Повторите запрос.";
        document.querySelector("#pending").classList.remove("htmx-indicator");
    });
    labels();
    draw();
})();
