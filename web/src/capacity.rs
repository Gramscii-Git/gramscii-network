//! What this phone could hold, measured in the browser rather than declared: the storage the browser grants this
//! page, the memory the phone says it has, the WebAssembly memory the browser lets a page take, and its GPU.

use js_sys::{Object, Reflect};
use serde::Serialize;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;

const PAGE: u64 = 64 << 10; // bytes in a WebAssembly memory page
const STEP: u32 = 4096; // pages grown at a time: 256 MiB
const MOST: u32 = 65536; // pages a 32-bit WebAssembly memory may hold: 4 GiB

#[derive(Clone, Default, Serialize)]
pub struct Capacity {
    pub version: String,
    pub storage: Option<u64>,
    pub memory: Option<f64>,
    pub wasm_memory: Option<u64>,
    pub gpu: Option<String>,
}

fn get(object: &JsValue, key: &str) -> Option<JsValue> {
    Reflect::get(object, &key.into()).ok().filter(|value| !value.is_undefined() && !value.is_null())
}

async fn resolve(promise: JsValue) -> Option<JsValue> {
    JsFuture::from(promise.dyn_into::<js_sys::Promise>().ok()?).await.ok()
}

async fn storage(navigator: &JsValue) -> Option<u64> {
    let manager = get(navigator, "storage")?;
    let estimate: js_sys::Function = get(&manager, "estimate")?.dyn_into().ok()?;
    let answer = resolve(estimate.call0(&manager).ok()?).await?;
    get(&answer, "quota")?.as_f64().map(|quota| quota as u64)
}

/// The WebAssembly memory the browser grants, grown a step at a time until it refuses, then let go.
fn wasm_memory() -> Option<u64> {
    let descriptor = Object::new();
    Reflect::set(&descriptor, &"initial".into(), &1.into()).ok()?;
    Reflect::set(&descriptor, &"maximum".into(), &MOST.into()).ok()?;
    let memory = js_sys::WebAssembly::Memory::new(&descriptor).ok()?;
    let grow: js_sys::Function = get(&memory, "grow")?.dyn_into().ok()?;
    let mut pages: u32 = 1;
    while pages + STEP <= MOST && grow.call1(&memory, &STEP.into()).is_ok() {
        pages += STEP;
    }
    Some(u64::from(pages) * PAGE)
}

async fn gpu(navigator: &JsValue) -> Option<String> {
    let gpu = get(navigator, "gpu")?;
    let request: js_sys::Function = get(&gpu, "requestAdapter")?.dyn_into().ok()?;
    let adapter = resolve(request.call0(&gpu).ok()?).await?;
    let info = get(&adapter, "info");
    let named = |key| info.as_ref().and_then(|info| get(info, key)).and_then(|value| value.as_string());
    let parts: Vec<String> =
        [named("vendor"), named("architecture")].into_iter().flatten().filter(|p| !p.is_empty()).collect();
    Some(if parts.is_empty() { "WebGPU".to_string() } else { parts.join(" ") })
}

pub async fn measure() -> Capacity {
    let Some(navigator) = web_sys::window().map(|window| JsValue::from(window.navigator())) else {
        return Capacity::default();
    };
    Capacity {
        version: env!("CARGO_PKG_VERSION").to_string(),
        storage: storage(&navigator).await,
        memory: get(&navigator, "deviceMemory").and_then(|value| value.as_f64()),
        wasm_memory: wasm_memory(),
        gpu: gpu(&navigator).await,
    }
}
