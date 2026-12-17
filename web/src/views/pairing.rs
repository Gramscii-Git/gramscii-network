//! Pairing this phone: its name, the six digits to compare with the computer's, and what went wrong if anything.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::{Value, json};
use x25519_dalek::StaticSecret;

use crate::door;
use crate::labels::TEXT;
use crate::pairing::Offer;
use crate::phone::{Key, Phone};

fn random() -> Result<[u8; 32], String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|_| "this browser gives no random numbers".to_string())?;
    Ok(bytes)
}

fn decoded(value: &Value) -> Result<Vec<u8>, String> {
    STANDARD.decode(value.as_str().unwrap_or_default()).map_err(|_| "the computer's answer is not base64".to_string())
}

fn diagnosis(error: door::Refusal) -> String {
    match error.kind.as_str() {
        "closed" => TEXT.closed.to_string(),
        "unreachable" => TEXT.unreachable.to_string(),
        "refused" => TEXT.declined.to_string(),
        "in_use" => TEXT.in_use.to_string(),
        _ => error.message,
    }
}

async fn pair(name: String, show: WriteSignal<Option<String>>) -> Result<Phone, String> {
    let key = Key::generate().await?;
    let request = json!({"key": key.public_pem, "name": name, "kind": "phone"}).to_string();
    let offer = Offer::new(StaticSecret::from(random()?), random()?, request);
    let commit = json!({"commitment": STANDARD.encode(offer.commitment)});
    let answer = door::call("POST", "/pair/commit", Some(&commit), None).await.map_err(diagnosis)?;
    let other: [u8; 32] = decoded(&answer["public"])?.try_into().map_err(|_| "the computer's key is not 32 bytes")?;
    let agreement = offer.agree(other);
    show.set(Some(agreement.digits.clone()));
    let reveal = json!({
        "public": STANDARD.encode(offer.public),
        "nonce": STANDARD.encode(offer.nonce),
        "request": offer.request,
    });
    let sealed = door::call("POST", "/pair/reveal", Some(&reveal), None).await.map_err(diagnosis)?;
    let opened = agreement.open(&decoded(&sealed["nonce"])?, &decoded(&sealed["box"])?)?;
    let bundle: Value = serde_json::from_slice(&opened).map_err(|_| "the computer's answer is not JSON")?;
    let field = |key: &str| bundle[key].as_str().map(String::from).ok_or(format!("the answer lacks {key}"));
    Phone::paired(key, field("device")?, name, field("network")?).await
}

#[component]
pub fn Pairing(set_phone: WriteSignal<Option<Phone>>) -> impl IntoView {
    let (name, set_name) = signal(String::new());
    let (digits, set_digits) = signal(None::<String>);
    let (problem, set_problem) = signal(None::<String>);
    let (busy, set_busy) = signal(false);
    let start = move |event: leptos::ev::SubmitEvent| {
        event.prevent_default();
        if busy.get_untracked() {
            return;
        }
        let chosen = name.get().trim().to_string();
        if chosen.is_empty() {
            set_problem.set(Some(TEXT.missing.to_string()));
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
            <header><strong>{TEXT.brand}</strong><span class="badge">{TEXT.secure}</span></header>
            <div class="orbit" aria-hidden="true"><i></i><i></i><i></i><b>"✳"</b></div>
            <div class="intro"><small>{TEXT.step}</small><h1>{TEXT.join}</h1></div>
            <section aria-live="polite">
                {move || match digits.get() {
                    Some(code) => view! {
                        <h2>{TEXT.compare}</h2><p class="digits">{code}</p><p>{TEXT.confirm}</p>
                    }.into_any(),
                    None => view! {
                        <form on:submit=start>
                            <p>{TEXT.intro}</p>
                            <label>{TEXT.name}
                                <input maxlength="64" autocomplete="off" disabled=busy placeholder=TEXT.hint
                                    prop:value=name on:input:target=move |event| set_name.set(event.target().value())/>
                            </label>
                            <button disabled=busy>{move || if busy.get() { TEXT.opening } else { TEXT.pair }}</button>
                        </form>
                    }.into_any(),
                }}
                {move || problem.get().map(|message| view! { <p class="problem" role="alert">{message}</p> })}
            </section>
            <p class="privacy">{TEXT.privacy}</p>
        </main>
    }
}

#[test]
fn a_closed_invitation_and_a_network_failure_have_distinct_instructions() {
    for (kind, expected) in [
        ("closed", TEXT.closed),
        ("unreachable", TEXT.unreachable),
        ("in_use", TEXT.in_use),
        ("refused", TEXT.declined),
    ] {
        assert_eq!(diagnosis(door::Refusal { kind: kind.into(), message: String::new() }), expected);
    }
}
