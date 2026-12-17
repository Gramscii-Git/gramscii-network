//! The network as this phone sees it: the computers and what they hold, the phones online, what this phone could
//! hold, and the conversation with the network's models.

use std::time::Duration;

use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::Value;

use crate::capacity::{self, Capacity};
use crate::door::{self, Refusal, Session};
use crate::labels::TEXT;
use crate::phone::Phone;
use crate::views::chat::Chat;

const EVERY: Duration = Duration::from_secs(20); // how often the phone reports itself and reads the network again

fn gb(bytes: Option<u64>) -> String {
    bytes.map_or(TEXT.unknown.to_string(), |bytes| format!("{:.1} GB", bytes as f64 / 1e9))
}

/// Reports this phone and reads the network and its models. A session the computer no longer knows, as after it
/// restarted, is replaced at once by a new one.
async fn round(
    phone: &Phone,
    session: RwSignal<Option<Session>>,
    measured: &Capacity,
) -> Result<(Value, Value), Refusal> {
    let report = serde_json::to_value(measured).expect("a capacity serializes");
    let current = match session.get_untracked() {
        Some(current) => current,
        None => door::open(phone).await?,
    };
    let current = match door::call("POST", "/phone/report", Some(&report), Some(&current)).await {
        Ok(_) => current,
        Err(refusal) if refusal.kind == "unauthorized" => {
            let opened = door::open(phone).await?;
            door::call("POST", "/phone/report", Some(&report), Some(&opened)).await?;
            opened
        }
        Err(refusal) => return Err(refusal),
    };
    session.set(Some(current.clone()));
    let network = door::call("GET", "/phone/network", None, Some(&current)).await?;
    let models = door::call("GET", "/phone/v1/models", None, Some(&current)).await?;
    Ok((network, models))
}

#[component]
pub fn Network(phone: Phone, set_phone: WriteSignal<Option<Phone>>) -> impl IntoView {
    let session = RwSignal::new(None::<Session>);
    let (network, set_network) = signal(Value::Null);
    let (models, set_models) = signal(Vec::<String>::new());
    let (measured, set_measured) = signal(None::<Capacity>);
    let (problem, set_problem) = signal(None::<Refusal>);
    let refresh = {
        let phone = phone.clone();
        move || {
            let phone = phone.clone();
            spawn_local(async move {
                let held = match measured.get_untracked() {
                    Some(held) => held,
                    None => {
                        let held = capacity::measure().await;
                        set_measured.set(Some(held.clone()));
                        held
                    }
                };
                match round(&phone, session, &held).await {
                    Ok((seen, offered)) => {
                        let names = offered["data"].as_array().into_iter().flatten();
                        set_models.set(names.filter_map(|model| model["id"].as_str().map(String::from)).collect());
                        set_network.set(seen);
                        set_problem.set(None);
                    }
                    Err(refusal) => {
                        session.set(None);
                        set_problem.set(Some(refusal));
                    }
                }
            });
        }
    };
    refresh();
    let interval = set_interval_with_handle(refresh, EVERY).expect("Cannot schedule phone reports");
    on_cleanup(move || interval.clear());
    let (removing, set_removing) = signal(false);
    let forget = move |_| {
        set_removing.set(true);
        spawn_local(async move {
            match Phone::forget().await {
                Ok(()) => set_phone.set(None),
                Err(message) => {
                    set_problem.set(Some(Refusal { kind: "no_key".into(), message: message.into() }));
                    set_removing.set(false);
                }
            }
        });
    };
    let computers = move || {
        let devices = network.get()["devices"].as_array().cloned().unwrap_or_default();
        devices.into_iter().map(|device| {
            let ready: Vec<&str> = device["ready"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            let ready = if ready.is_empty() { TEXT.empty.to_string() } else { ready.join(", ") };
            let lends = if device["lending"].as_bool().unwrap_or(false) { TEXT.sharing } else { TEXT.paused };
            view! {
                <li>
                    <strong>{device["name"].as_str().unwrap_or("?").to_string()}</strong>
                    <span>{format!("{} · {} · {lends}", device["accelerator"].as_str().unwrap_or("?"), gb(device["memory"].as_u64()))}</span>
                    <span>{format!("{} · {ready}",TEXT.ready)}</span>
                </li>
            }
        }).collect_view()
    };
    let phones = move || {
        let online = network.get()["phones"].as_array().cloned().unwrap_or_default();
        online
            .into_iter()
            .map(|other| view! { <li>{other["name"].as_str().unwrap_or("?").to_string()}</li> })
            .collect_view()
    };
    let name = phone.name.clone();
    let title = phone.network.clone();
    view! {
        <main class="network">
            <header><strong>{TEXT.brand}</strong>
                <span class="badge" class:offline=move || problem.get().is_some()>
                    {move || if problem.get().is_some() { TEXT.offline } else if network.get().is_null() { TEXT.connecting } else { TEXT.online }}
                </span>
            </header>
            <div class="intro"><small>{name}</small><h1>{title}</h1></div>
            {move || problem.get().map(|problem| {
                let refused = problem.kind == "not_admitted" || problem.kind == "no_key";
                view! {
                    <section class="problem" role="alert">
                        <p>{problem.message}</p>
                        <Show when=move || refused><button disabled=removing on:click=forget>{TEXT.forget}</button></Show>
                    </section>
                }
            })}
            <Chat session models/>
            <details>
                <summary>{TEXT.details}</summary>
                <h2>{TEXT.computers}</h2><ul>{computers}</ul>
                <h2>{TEXT.phones}</h2><ul>{phones}</ul>
                <h2>{TEXT.capacity}</h2>
                {move || match measured.get() {
                    None => view! { <p>{TEXT.measuring}</p> }.into_any(),
                    Some(held) => view! {
                        <ul>
                            <li>{TEXT.disk}<span>{gb(held.storage)}</span></li>
                            <li>{TEXT.memory}<span>{held.memory.map_or(TEXT.unknown.to_string(), |gb| format!("{gb} GB"))}</span></li>
                            <li>{TEXT.wasm}<span>{gb(held.wasm_memory)}</span></li>
                            <li>{TEXT.gpu}<span>{held.gpu.unwrap_or_else(||TEXT.unknown.to_string())}</span></li>
                        </ul>
                    }.into_any(),
                }}
            </details>
        </main>
    }
}
