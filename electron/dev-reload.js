const fs = require("fs");
const path = require("path");

function debounce(fn, delay = 180) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}

function watchPath(target, onChange) {
  if (!fs.existsSync(target)) {
    return null;
  }
  return fs.watch(target, { recursive: true }, (_event, filename) => {
    if (!filename) {
      return;
    }
    const file = String(filename);
    if (!/\.(html|css|js)$/.test(file)) {
      return;
    }
    onChange(file);
  });
}

function enableDevReload({ app, getWindow, rootDir }) {
  const rendererDir = path.join(rootDir, "electron", "renderer");
  const mainFiles = [
    path.join(rootDir, "electron", "main.js"),
    path.join(rootDir, "electron", "preload.js"),
    path.join(rootDir, "electron", "dev-reload.js"),
  ];

  const reloadRenderer = debounce((file) => {
    const win = getWindow();
    if (!win || win.isDestroyed()) {
      return;
    }
    console.log(`[hot-reload] renderer changed: ${file}`);
    win.webContents.reloadIgnoringCache();
  });

  const relaunchApp = debounce((file) => {
    console.log(`[hot-reload] app process changed: ${path.basename(file)}`);
    app.relaunch();
    app.exit(0);
  }, 300);

  watchPath(rendererDir, reloadRenderer);
  for (const file of mainFiles) {
    fs.watch(file, () => relaunchApp(file));
  }

  console.log("[hot-reload] enabled");
}

module.exports = { enableDevReload };
