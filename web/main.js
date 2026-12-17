// Startup failures must remain visible even when the WebAssembly module cannot load.
async function launch() {
  let stage = "crypto";
  try {
    if (!window.isSecureContext || !window.crypto?.subtle) throw new Error(stage);
    stage = "storage";
    const { held } = await import("./key.js");
    await held();
    stage = "wasm";
    const { default: start } = await import("./gramscii_network_web.js");
    await start();
    document.getElementById("startup").remove();
  } catch (error) {
    document.getElementById("loading").hidden = true;
    document.getElementById(stage).hidden = false;
    console.error(stage, error);
  }
}
launch();
