//! A conversation with one of the network's models, its answer shown as it arrives.

use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::json;

use crate::door::{self, Session};

#[derive(Clone)]
struct Turn {
    asks: bool, // true for this phone's words, false for the model's
    text: String,
}

#[component]
pub fn Chat(session: RwSignal<Option<Session>>, models: ReadSignal<Vec<String>>) -> impl IntoView {
    let (chosen, set_chosen) = signal(String::new());
    let (draft, set_draft) = signal(String::new());
    let (turns, set_turns) = signal(Vec::<Turn>::new());
    let (busy, set_busy) = signal(false);
    let (problem, set_problem) = signal(None::<String>);
    let model = move || {
        let offered = models.get();
        let picked = chosen.get();
        if offered.contains(&picked) { Some(picked) } else { offered.first().cloned() }
    };
    let send = move |_| {
        let (Some(current), Some(model)) = (session.get_untracked(), model()) else { return };
        let words = draft.get_untracked().trim().to_string();
        if words.is_empty() {
            return;
        }
        set_turns.update(|turns| turns.push(Turn { asks: true, text: words }));
        let messages: Vec<_> = turns
            .get_untracked()
            .iter()
            .map(|turn| json!({"role": if turn.asks { "user" } else { "assistant" }, "content": turn.text}))
            .collect();
        set_turns.update(|turns| turns.push(Turn { asks: false, text: String::new() }));
        set_draft.set(String::new());
        set_busy.set(true);
        set_problem.set(None);
        spawn_local(async move {
            let answer = door::chat(&current, &model, &json!(messages), |piece| {
                set_turns.update(|turns| {
                    if let Some(last) = turns.last_mut() {
                        last.text.push_str(piece);
                    }
                })
            })
            .await;
            if let Err(refusal) = answer {
                set_turns.update(|turns| {
                    turns.pop();
                });
                set_problem.set(Some(refusal));
            }
            set_busy.set(false);
        });
    };
    view! {
        <section class="chat">
            <h2>"Ask the network"</h2>
            {move || if models.get().is_empty() {
                view! { <p>"No device of the network can answer now: add a model on a computer."</p> }.into_any()
            } else {
                view! {
                    <select on:change:target=move |event| set_chosen.set(event.target().value())>
                        {move || models.get().into_iter().map(|name| {
                            let selected = model() == Some(name.clone());
                            let value = name.clone();
                            view! { <option value=value selected=selected>{name}</option> }
                        }).collect_view()}
                    </select>
                }.into_any()
            }}
            <ol>
                {move || turns.get().into_iter().map(|turn| view! {
                    <li class:asks=turn.asks>{turn.text}</li>
                }).collect_view()}
            </ol>
            {move || problem.get().map(|problem| view! { <p class="problem">{problem}</p> })}
            <textarea
                rows="3"
                placeholder="Write to the model"
                prop:value=draft
                on:input:target=move |event| set_draft.set(event.target().value())
            ></textarea>
            <button disabled=move || busy.get() || model().is_none() on:click=send>"Send"</button>
        </section>
    }
}
