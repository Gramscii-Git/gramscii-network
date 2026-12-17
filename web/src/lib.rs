//! gramscii-network on a phone: a web app the phone's browser runs, served by a computer of the network. The phone
//! pairs with six digits like a computer, is declared in the manifest as a phone, never holds the network's key, and
//! through the computer that served it sees the network, asks its models and reports what it could hold.

mod capacity;
mod door;
mod labels;
mod pairing;
mod phone;
mod views;

use leptos::prelude::*;
use wasm_bindgen::prelude::wasm_bindgen;

use phone::Phone;

#[component]
fn App() -> impl IntoView {
    let saved = match Phone::load() {
        Ok(saved) => saved,
        Err(message) => return view! {<main><section role="alert">{message}</section></main>}.into_any(),
    };
    let (phone, set_phone) = signal(saved);
    (move || match phone.get() {
        Some(phone) => view! { <views::network::Network phone set_phone/> }.into_any(),
        None => view! { <views::pairing::Pairing set_phone/> }.into_any(),
    })
    .into_any()
}

#[wasm_bindgen(start)]
pub fn start() {
    leptos::mount::mount_to_body(App);
}
