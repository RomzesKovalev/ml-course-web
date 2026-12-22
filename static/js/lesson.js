const outline = document.getElementById("outline");
const headings = document.querySelectorAll(".lesson-content h2");
if (headings.length > 1) {
    outline.hidden = false;
    const sections = document.getElementById("sections");
    headings.forEach((heading, i) => {
        heading.id = "section-" + (i + 1);
        const link = document.createElement("a");
        link.href = "#" + heading.id;
        link.textContent = heading.textContent;
        sections.append(link);
    });
    function updateSection() {
        let active = 0;
        headings.forEach((heading, i) => {
            if (heading.getBoundingClientRect().top <= 90) active = i;
        });
        if (sections.children[active].hasAttribute("aria-current")) return;
        sections.querySelector("[aria-current]")?.removeAttribute("aria-current");
        sections.children[active].setAttribute("aria-current", "location");
    }
    updateSection();
    window.addEventListener("scroll", updateSection, {passive: true});
}
document.querySelectorAll(".lesson-content table").forEach(table => {
    const wrap = document.createElement("div");
    wrap.className = "table-responsive";
    table.before(wrap);
    wrap.append(table);
});
