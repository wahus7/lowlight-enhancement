// Local SVG icons: the workbench is usable offline without a CDN.
"use strict";
window.lucide = {
  createIcons() {
    const paths = {
      upload: '<path d="M12 16V3m-5 5 5-5 5 5M4 16v5h16v-5"/>',
      download: '<path d="M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5"/>',
      moon: '<path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z"/>',
      'sun-moon': '<circle cx="12" cy="12" r="5"/><path d="M12 1v2m0 18v2M1 12h2m18 0h2M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2"/>',
      'columns-2': '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M12 3v18"/>',
      'refresh-cw': '<path d="M20 7a9 9 0 1 0 1 8M20 2v6h-6"/>',
      'image-plus': '<rect x="3" y="5" width="16" height="16" rx="2"/><circle cx="8" cy="10" r="1"/><path d="m3 17 5-5 7 9m-3-3 4-4 3 3M20 1v6m-3-3h6"/>',
      x: '<path d="m6 6 12 12M6 18 18 6"/>',
      'move-horizontal': '<path d="M3 12h18m-4-4 4 4-4 4M7 8l-4 4 4 4"/>',
    };
    document.querySelectorAll("i[data-lucide]").forEach((icon) => {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      for (const [key, value] of Object.entries({ viewBox: "0 0 24 24", width: "24", height: "24", fill: "none", stroke: "currentColor", "stroke-width": "2", "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" })) {
        svg.setAttribute(key, value);
      }
      if (icon.className) svg.setAttribute("class", icon.className);
      svg.innerHTML = paths[icon.dataset.lucide] || paths["image-plus"];
      icon.replaceWith(svg);
    });
  },
};
