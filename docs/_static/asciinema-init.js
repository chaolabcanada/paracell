/* Lazy-mount self-hosted asciinema-player instances inside Paracell Sphinx docs. */
(() => {
  const mountPlayer = (el) => {
    if (el.dataset.mounted === "true") return;
    const src = el.dataset.castSrc;
    if (!src || typeof window.AsciinemaPlayer === "undefined") return;
    el.dataset.mounted = "true";
    const opts = {
      fit: "width",
      theme: "dracula",
      idleTimeLimit: 2,
      preload: true,
      terminalFontFamily:
        "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
    };
    if (el.dataset.poster) {
      opts.poster = el.dataset.poster;
    }
    if (el.dataset.rows) {
      opts.rows = Number(el.dataset.rows);
    }
    window.AsciinemaPlayer.create(src, el, opts);
  };

  const init = () => {
    const targets = document.querySelectorAll("[data-cast-src]");
    if (!targets.length) return;

    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              mountPlayer(entry.target);
              observer.unobserve(entry.target);
            }
          });
        },
        { rootMargin: "250px 0px" }
      );
      targets.forEach((el) => observer.observe(el));
    } else {
      targets.forEach(mountPlayer);
    }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
