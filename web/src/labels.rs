//! The phone app reads its interface text from the bundled language file.

use serde::Deserialize;
use std::sync::LazyLock;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Labels<'a> {
    pub brand: &'a str,
    pub secure: &'a str,
    pub join: &'a str,
    pub step: &'a str,
    pub intro: &'a str,
    pub name: &'a str,
    pub hint: &'a str,
    pub pair: &'a str,
    pub opening: &'a str,
    pub missing: &'a str,
    pub compare: &'a str,
    pub confirm: &'a str,
    pub privacy: &'a str,
    pub closed: &'a str,
    pub unreachable: &'a str,
    pub declined: &'a str,
    pub in_use: &'a str,
    pub key: &'a str,
    pub storage: &'a str,
    pub lost: &'a str,
    pub remove_failed: &'a str,
    pub empty_reply: &'a str,
    pub forget: &'a str,
    pub computers: &'a str,
    pub phones: &'a str,
    pub details: &'a str,
    pub capacity: &'a str,
    pub measuring: &'a str,
    pub sharing: &'a str,
    pub paused: &'a str,
    pub ready: &'a str,
    pub empty: &'a str,
    pub unknown: &'a str,
    pub disk: &'a str,
    pub memory: &'a str,
    pub wasm: &'a str,
    pub gpu: &'a str,
    pub chat: &'a str,
    pub model: &'a str,
    pub none: &'a str,
    pub message: &'a str,
    pub send: &'a str,
    pub new_chat: &'a str,
    pub connecting: &'a str,
    pub online: &'a str,
    pub offline: &'a str,
    pub interrupted: &'a str,
    pub model_gone: &'a str,
}

pub static TEXT: LazyLock<Labels<'static>> = LazyLock::new(|| {
    let source = include_str!("../en.json");
    serde_json::from_str(source).expect("Invalid phone interface labels")
});

#[test]
fn phone_labels_are_complete() {
    LazyLock::force(&TEXT);
    let entries: serde_json::Value = serde_json::from_str(include_str!("../en.json")).unwrap();
    assert!(entries.as_object().unwrap().values().all(|v| !v.as_str().unwrap().trim().is_empty()));
}
