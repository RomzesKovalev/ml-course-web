const input = document.getElementById("id_file");
function updateFileName() {
    document.getElementById("filename").textContent = input.files[0]?.name || "Файл не выбран";
}
input.addEventListener("change", updateFileName);
window.addEventListener("pageshow", updateFileName);
