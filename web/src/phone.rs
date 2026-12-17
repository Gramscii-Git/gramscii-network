//! This phone in the network: its own P-256 key, which never leaves it, and what pairing gave it. The browser
//! keeps them for this page's address only, so the phone uses the computer it paired with.
//!
//! The private key is the browser's own (WebCrypto, `key.js`): made non-extractable and kept in IndexedDB, so not
//! even this app can read its bytes, only ask the browser to sign with it. What pairing gave is kept in the page's
//! storage beside it.

use crate::labels::TEXT;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use p256::ecdsa::{Signature, VerifyingKey};
use p256::pkcs8::{DecodePublicKey, EncodePublicKey, LineEnding};
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsValue;
use wasm_bindgen::prelude::wasm_bindgen;

const KEPT: &str = "gramscii-network phone";

#[wasm_bindgen(raw_module = "./key.js")]
extern "C" {
    #[wasm_bindgen(catch, js_name = generate)]
    async fn generate_pair() -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch, js_name = publicDer)]
    async fn public_der(pair: &JsValue) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch)]
    async fn keep(key: &JsValue) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch, js_name = sign)]
    async fn sign_raw(data: &[u8]) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch, js_name = forget)]
    async fn forget_key() -> Result<JsValue, JsValue>;
}

fn refused(_: JsValue) -> String {
    TEXT.key.to_string()
}

/// A key pair the browser made for pairing: its private half is kept only once pairing succeeds.
pub struct Key {
    pair: JsValue,
    pub public_pem: String,
}

impl Key {
    pub async fn generate() -> Result<Key, String> {
        let pair = generate_pair().await.map_err(|_| TEXT.key.to_string())?;
        let der = js_sys::Uint8Array::new(&public_der(&pair).await.map_err(refused)?).to_vec();
        Ok(Key { pair, public_pem: public_pem(&der)? })
    }
}

/// SubjectPublicKeyInfo DER as the PEM a pairing request carries.
pub fn public_pem(der: &[u8]) -> Result<String, String> {
    let key = VerifyingKey::from_public_key_der(der).map_err(|_| "the browser's key is not a P-256 key")?;
    Ok(key.to_public_key_pem(LineEnding::LF).expect("a P-256 key has a PEM form"))
}

/// A signature as WebCrypto gives it, r and s of 32 bytes each, in the DER form the phone door verifies.
pub fn der_signature(raw: &[u8]) -> Result<String, String> {
    let signature = Signature::from_slice(raw).map_err(|_| "the browser's signature is not r and s of P-256")?;
    Ok(STANDARD.encode(signature.to_der().as_bytes()))
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Phone {
    pub device: String,
    pub name: String,
    pub network: String,
}

impl Phone {
    /// This phone, once pairing gave it a place: its key kept by the browser, what pairing gave in the page's storage.
    pub async fn paired(key: Key, device: String, name: String, network: String) -> Result<Self, String> {
        let private = js_sys::Reflect::get(&key.pair, &"privateKey".into()).map_err(refused)?;
        keep(&private).await.map_err(refused)?;
        let phone = Phone { device, name, network };
        phone.save()?;
        Ok(phone)
    }

    /// A challenge from the phone door, signed: ECDSA P-256 with SHA-256, DER, base64.
    pub async fn sign(&self, challenge: &[u8]) -> Result<Option<String>, String> {
        let raw = sign_raw(challenge).await.map_err(refused)?;
        if raw.is_null() {
            return Ok(None);
        }
        der_signature(&js_sys::Uint8Array::new(&raw).to_vec()).map(Some)
    }

    pub fn load() -> Result<Option<Phone>, &'static str> {
        storage()
            .ok_or(TEXT.key)?
            .get_item(KEPT)
            .map_err(|_| TEXT.key)?
            .map(|text| serde_json::from_str(&text).map_err(|_| TEXT.storage))
            .transpose()
    }

    fn save(&self) -> Result<(), String> {
        let text = serde_json::to_string(self).expect("a phone serializes");
        storage().ok_or(TEXT.key)?.set_item(KEPT, &text).map_err(|_| TEXT.key.to_string())
    }

    pub async fn forget() -> Result<(), &'static str> {
        let storage = storage().ok_or(TEXT.remove_failed)?;
        forget_key().await.map_err(|_| TEXT.remove_failed)?;
        storage.remove_item(KEPT).map_err(|_| TEXT.remove_failed)
    }
}

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdsa::SigningKey;
    use p256::ecdsa::signature::{Signer, Verifier};

    #[test]
    fn a_raw_signature_becomes_der_the_door_verifies() {
        let key = SigningKey::from_slice(&[7u8; 32]).unwrap();
        let signature: Signature = key.sign(b"challenge");
        let der = STANDARD.decode(der_signature(&signature.to_bytes()).unwrap()).unwrap();
        let back = Signature::from_der(&der).unwrap();
        assert!(key.verifying_key().verify(b"challenge", &back).is_ok());
        assert!(der_signature(&[0u8; 10]).is_err());
    }

    #[test]
    fn a_public_key_der_becomes_pem() {
        let key = SigningKey::from_slice(&[7u8; 32]).unwrap();
        let der = key.verifying_key().to_public_key_der().unwrap();
        let pem = public_pem(der.as_bytes()).unwrap();
        assert!(pem.starts_with("-----BEGIN PUBLIC KEY-----"));
        assert!(public_pem(b"not a key").is_err());
    }
}
