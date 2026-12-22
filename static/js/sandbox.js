(() => {
    const byId = id => document.getElementById(id);
    const { suggestions, models } = JSON.parse(byId("options").textContent);
    const target = byId("id_target_column");
    const task = byId("id_task_type");
    const model = byId("id_model_name");
    const slider = byId("id_test_size");

    function chooseModels() {
        const previous = model.value;
        const names = models[task.value] || [];
        model.replaceChildren(...names.map(name => new Option(name, name)));
        if (names.includes(previous)) model.value = previous;
    }
    target.addEventListener("change", () => {
        task.value = suggestions[target.value];
        chooseModels();
    });
    task.addEventListener("change", chooseModels);
    chooseModels();
    slider.oninput = () => { byId("part").textContent = Math.round(Number(slider.value) * 100) + "%"; };
    slider.oninput();
    byId("training").addEventListener("submit", () => {
        byId("busy").textContent = "Обучение модели…";
        byId("training").querySelector("button").disabled = true;
    });
    window.addEventListener("pageshow", () => {
        byId("training").querySelector("button").disabled = false;
        byId("busy").textContent = "";
    });

    const charts = JSON.parse(byId("charts").textContent);
    function draw(id, fig) {
        const box = byId(id);
        if (!box || !fig) return;
        if (!window.Plotly) {
            box.textContent = "График недоступен. Проверьте подключение к интернету.";
            return;
        }
        const layout = {
            ...fig.layout, autosize: true, font: {family: "system-ui", color: "#263956"},
            margin: {t: 65, l: 56, b: 55, r: 12},
            title: {...fig.layout.title, font: {size: 17}, x: 0.02},
        };
        for (const axis of ["xaxis", "yaxis"]) {
            Object.assign(layout[axis], {automargin: true, gridcolor: "#e5ebf5"});
        }
        if (id === "corr") {
            const size = fig.data[0].x.length;
            box.style.minWidth = Math.max(440, 26 * size) + "px";
            box.style.height = Math.max(390, 24 * size + 220) + "px";
            layout.xaxis.tickangle = -35;
        }
        Plotly.react(box, fig.data, layout, {responsive: true, displaylogo: false});
    }
    const select = byId("hist-column");
    if (select) {
        select.onchange = () => draw("hist", charts.histograms[select.value]);
        select.onchange();
    }
    draw("corr", charts.correlation);
})();
