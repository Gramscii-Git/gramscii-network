//! The phone door of the computer this page came from: JSON requests, the session a signed challenge opens, and a
//! model's answer read as it streams.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{ReadableStreamDefaultReader, Request, RequestInit, Response};

use crate::labels::TEXT;
use crate::phone::Phone;

/// A session: what every /phone/ request carries.
#[derive(Clone)]
pub struct Session {
    pub token: String,
}

/// Why a request got no answer: the error type the computer gave ("unreachable" when it gave none) and its message.
#[derive(Clone)]
pub struct Refusal {
    pub kind: String,
    pub message: String,
}

impl Refusal {
    fn new(kind: &str, message: impl Into<String>) -> Self {
        Refusal { kind: kind.to_string(), message: message.into() }
    }

    fn from_answer(answer: &Value, otherwise: &str) -> Self {
        let error = &answer["error"];
        Refusal::new(error["type"].as_str().unwrap_or("refused"), error["message"].as_str().unwrap_or(otherwise))
    }
}

impl From<Refusal> for String {
    fn from(refusal: Refusal) -> String {
        refusal.message
    }
}

impl From<String> for Refusal {
    fn from(message: String) -> Refusal {
        Refusal::new("browser", message)
    }
}

fn refusal(value: JsValue) -> String {
    value.as_string().or_else(|| js_sys::JSON::stringify(&value).ok().map(String::from)).unwrap_or_default()
}

async fn send(method: &str, path: &str, body: Option<&Value>, session: Option<&Session>) -> Result<Response, String> {
    let init = RequestInit::new();
    init.set_method(method);
    if let Some(body) = body {
        init.set_body(&JsValue::from_str(&body.to_string()));
    }
    let request = Request::new_with_str_and_init(path, &init).map_err(refusal)?;
    let headers = request.headers();
    headers.set("Content-Type", "application/json").map_err(refusal)?;
    if let Some(session) = session {
        headers.set("Authorization", &format!("Bearer {}", session.token)).map_err(refusal)?;
    }
    let window = web_sys::window().ok_or("no window")?;
    let answer = JsFuture::from(window.fetch_with_request(&request)).await.map_err(|_| TEXT.unreachable.to_string())?;
    Ok(answer.unchecked_into())
}

async fn text(response: &Response) -> Result<String, String> {
    let promise = response.text().map_err(refusal)?;
    Ok(JsFuture::from(promise).await.map_err(refusal)?.as_string().unwrap_or_default())
}

/// The JSON a request answers, or why it was refused.
pub async fn call(method: &str, path: &str, body: Option<&Value>, session: Option<&Session>) -> Result<Value, Refusal> {
    let response = send(method, path, body, session).await.map_err(|message| Refusal::new("unreachable", message))?;
    let answer: Value =
        serde_json::from_str(&text(&response).await?).map_err(|_| "the answer is not JSON".to_string())?;
    if response.ok() { Ok(answer) } else { Err(Refusal::from_answer(&answer, "the computer refused")) }
}

/// A new session for this phone: the door's challenge, signed with the phone's key.
pub async fn open(phone: &Phone) -> Result<Session, Refusal> {
    let challenge = call("GET", "/phone/challenge", None, None).await?;
    let challenge = challenge["challenge"].as_str().ok_or("no challenge".to_string())?.to_string();
    let bytes = STANDARD.decode(&challenge).map_err(|_| "the challenge is not base64".to_string())?;
    let signature = phone.sign(&bytes).await?.ok_or_else(|| Refusal::new("no_key", TEXT.lost))?;
    let signed = json!({"device": phone.device, "challenge": challenge, "signature": signature});
    let answer = call("POST", "/phone/session", Some(&signed), None).await?;
    Ok(Session { token: answer["token"].as_str().ok_or("no token".to_string())?.to_string() })
}

/// Asks a model for a chat answer and hands each piece of text to `piece` as it arrives.
pub async fn chat(session: &Session, model: &str, messages: &Value, mut piece: impl FnMut(&str)) -> Result<(), String> {
    let body = json!({"model": model, "messages": messages, "stream": true});
    let response = send("POST", "/phone/v1/chat/completions", Some(&body), Some(session)).await?;
    if !response.ok() {
        let answer: Value = serde_json::from_str(&text(&response).await?).unwrap_or_default();
        return Err(Refusal::from_answer(&answer, "the model refused").message);
    }
    let reader: ReadableStreamDefaultReader =
        response.body().ok_or("the answer has no body")?.get_reader().unchecked_into();
    let mut written = false;
    let mut pending: Vec<u8> = Vec::new();
    loop {
        let chunk = JsFuture::from(reader.read()).await.map_err(refusal)?;
        if js_sys::Reflect::get(&chunk, &"done".into()).map_err(refusal)?.is_truthy() {
            return Err(TEXT.interrupted.into());
        }
        let value = js_sys::Reflect::get(&chunk, &"value".into()).map_err(refusal)?;
        pending.extend(js_sys::Uint8Array::new(&value).to_vec());
        while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = pending.drain(..=end).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:") else { continue };
            if data.trim() == "[DONE]" {
                return if written { Ok(()) } else { Err(TEXT.empty_reply.into()) };
            }
            let event: Value = serde_json::from_str(data.trim()).map_err(|_| TEXT.interrupted.to_string())?;
            if event.get("error").is_some() {
                return Err(Refusal::from_answer(&event, TEXT.interrupted).message);
            }
            if let Some(text) = event["choices"][0]["delta"]["content"].as_str() {
                written |= !text.is_empty();
                piece(text);
            }
        }
    }
}
