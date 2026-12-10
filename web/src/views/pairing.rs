//! Pairing this phone: its name, the six digits to compare with the computer's, and what went wrong if anything.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::{Value, json};
use x25519_dalek::StaticSecret;

use crate::door;
use crate::pairing::Offer;
use crate::phone::Phone;

fn random() -> Result<[u8; 32], String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|_| "this browser gives no random numbers".to_string())?;
    Ok(bytes)
}

fn decoded(value: &Value) -> Result<Vec<u8>, String> {
    STANDARD.decode(value.as_str().unwrap_or_default()).map_err(|_| "the computer's answer is not base64".to_string())
}

async fn pair(name: String, show: WriteSignal<Option<String>>) -> Result<Phone, String> {
    let key = Phone::new_key();
    let request = json!({"key": Phone::public_pem(&key), "name": name, "kind": "phone"}).to_string();
    let offer = Offer::new(StaticSecret::from(random()?), random()?, request);
    let commit = json!({"commitment": STANDARD.encode(offer.commitment)});
    let answer = door::call("POST", "/pair/commit", Some(&commit), None).await?;
    let other: [u8; 32] = decoded(&answer["public"])?.try_into().map_err(|_| "the computer's key is not 32 bytes")?;
    let agreement = offer.agree(other);
    show.set(Some(agreement.digits.clone()));
    let reveal = json!({
        "public": STANDARD.encode(offer.public),
        "nonce": STANDARD.encode(offer.nonce),
        "request": offer.request,
    });
    let sealed = door::call("POST", "/pair/reveal", Some(&reveal), None).await?;
    let opened = agreement.open(&decoded(&sealed["nonce"])?, &decoded(&sealed["box"])?)?;
    let bundle: Value = serde_json::from_slice(&opened).map_err(|_| "the computer's answer is not JSON")?;
    let field = |key: &str| bundle[key].as_str().map(String::from).ok_or(format!("the answer lacks {key}"));
    let phone = Phone::paired(&key, field("device")?, name, field("network")?);
    phone.save()?;
    Ok(phone)
}

#[component]
pub fn Pairing(set_phone: WriteSignal<Option<Phone>>) -> impl IntoView {
    let (name, set_name) = signal(String::new());
    let (digits, set_digits) = signal(None::<String>);
    let (problem, set_problem) = signal(None::<String>);
    let (busy, set_busy) = signal(false);
    let start = move |_| {
        let chosen = name.get().trim().to_string();
        if chosen.is_empty() {
            set_problem.set(Some("Give this phone a name, as the computer will show it.".to_string()));
            return;
        }
        set_busy.set(true);
        set_problem.set(None);
        set_digits.set(None);
        spawn_local(async move {
            match pair(chosen, set_digits).await {
                Ok(phone) => set_phone.set(Some(phone)),
                Err(refusal) => {
                    set_problem.set(Some(refusal));
                    set_digits.set(None);
                }
            }
            set_busy.set(false);
        });
    };
    view! {
        <main class="pairing">
            <h1>"Join a network"</h1>
            <p>"On a computer of the network, run " <code>"gramscii-network invite"</code> ", then pair here."</p>
            <label>
                "This phone's name"
                <input
                    type="text"
                    maxlength="64"
                    placeholder="Anna's phone"
                    prop:value=name
                    on:input:target=move |event| set_name.set(event.target().value())
                />
            </label>
            <button disabled=busy on:click=start>"Pair"</button>
            {move || digits.get().map(|digits| view! {
                <p class="digits">{digits}</p>
                <p>"Check that the computer shows the same code, and confirm there."</p>
            })}
            {move || problem.get().map(|problem| view! { <p class="problem">{problem}</p> })}
        </main>
    }
}
