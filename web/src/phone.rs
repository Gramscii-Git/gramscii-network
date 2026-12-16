//! This phone in the network: its own P-256 key, which never leaves it, and what pairing gave it. The browser
//! keeps them for this page's address only, so the phone uses the computer it paired with.
//!
//! The private key is the browser's own (WebCrypto, `key.js`): made non-extractable and kept in IndexedDB, so not
//! even this app can read its bytes, only ask the browser to sign with it. What pairing gave is kept in the page's
//! storage beside it.

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use p256::ecdsa::{Signature, SigningKey, VerifyingKey};
use p256::pkcs8::{DecodePublicKey, EncodePublicKey, LineEnding};
use serde::{Deserialize, Serialize};
use serde_json::json;
use wasm_bindgen::JsValue;
use wasm_bindgen::prelude::wasm_bindgen;

const KEPT: &str = "gramscii-network phone";
/// Why a phone cannot sign when the browser lost its key, as when the page's data was cleared in part.
pub const LOST: &str = "this browser no longer holds the phone's key: forget this network and pair again";

#[wasm_bindgen(raw_module = "./key.js")]
extern "C" {
    #[wasm_bindgen(catch, js_name = generate)]
    async fn generate_pair() -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch, js_name = publicDer)]
    async fn public_der(pair: &JsValue) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch)]
    async fn imported(jwk: JsValue) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch)]
    async fn keep(key: &JsValue) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch, js_name = sign)]
    async fn sign_raw(data: &[u8]) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(catch, js_name = forget)]
    async fn forget_key() -> Result<JsValue, JsValue>;
}

fn refused(_: JsValue) -> String {
    "this browser refused the phone's key: is it in private browsing?".to_string()
}

/// A key pair the browser made for pairing: its private half is kept only once pairing succeeds.
pub struct Key {
    pair: JsValue,
    pub public_pem: String,
}

impl Key {
    pub async fn generate() -> Result<Key, String> {
        let pair = generate_pair().await.map_err(|_| "this browser cannot make a P-256 key".to_string())?;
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

/// The JSON Web Key of a private key an earlier version kept as its 32 bytes, for the browser to import.
pub fn jwk(secret: &[u8]) -> Result<serde_json::Value, String> {
    let key = SigningKey::from_slice(secret).map_err(|_| "the kept key is not a P-256 key")?;
    let point = key.verifying_key().to_sec1_point(false);
    let (x, y) = point.as_bytes()[1..].split_at(32);
    Ok(json!({
        "kty": "EC",
        "crv": "P-256",
        "d": URL_SAFE_NO_PAD.encode(secret),
        "x": URL_SAFE_NO_PAD.encode(x),
        "y": URL_SAFE_NO_PAD.encode(y),
    }))
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Phone {
    pub device: String,
    pub name: String,
    pub network: String,
    // The private key's 32 bytes, base64, as versions before 0.8.1 kept it: moved into the browser at the first
    // signature, and then gone from the page's storage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    key: Option<String>,
}

impl Phone {
    /// This phone, once pairing gave it a place: its key kept by the browser, what pairing gave in the page's storage.
    pub async fn paired(key: Key, device: String, name: String, network: String) -> Result<Self, String> {
        let private = js_sys::Reflect::get(&key.pair, &"privateKey".into()).map_err(refused)?;
        keep(&private).await.map_err(refused)?;
        let phone = Phone { device, name, network, key: None };
        phone.save()?;
        Ok(phone)
    }

    /// A key kept by an earlier version, moved into the browser and out of the page's storage.
    async fn moved(&self) -> Result<(), String> {
        let Some(kept) = &self.key else { return Ok(()) };
        let secret = STANDARD.decode(kept).map_err(|_| "the kept key is not base64")?;
        let jwk = js_sys::JSON::parse(&jwk(&secret)?.to_string()).map_err(refused)?;
        keep(&imported(jwk).await.map_err(refused)?).await.map_err(refused)?;
        Phone { key: None, ..self.clone() }.save()
    }

    /// A challenge from the phone door, signed: ECDSA P-256 with SHA-256, DER, base64.
    pub async fn sign(&self, challenge: &[u8]) -> Result<String, String> {
        self.moved().await?;
        let raw = sign_raw(challenge).await.map_err(refused)?;
        if raw.is_null() {
            return Err(LOST.into());
        }
        der_signature(&js_sys::Uint8Array::new(&raw).to_vec())
    }

    pub fn load() -> Option<Phone> {
        serde_json::from_str(&storage()?.get_item(KEPT).ok()??).ok()
    }

    fn save(&self) -> Result<(), String> {
        let text = serde_json::to_string(self).expect("a phone serializes");
        storage()
            .ok_or("this browser keeps nothing for this page")?
            .set_item(KEPT, &text)
            .map_err(|_| "this browser refused to keep the phone's key: is it in private browsing?".to_string())
    }

    pub fn forget() {
        if let Some(storage) = storage() {
            let _ = storage.remove_item(KEPT);
        }
        wasm_bindgen_futures::spawn_local(async {
            let _ = forget_key().await;
        });
    }
}

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn a_kept_key_becomes_a_jwk_of_its_own_point() {
        let secret = [7u8; 32];
        let jwk = jwk(&secret).unwrap();
        let point = SigningKey::from_slice(&secret).unwrap().verifying_key().to_sec1_point(false);
        let x = URL_SAFE_NO_PAD.decode(jwk["x"].as_str().unwrap()).unwrap();
        let y = URL_SAFE_NO_PAD.decode(jwk["y"].as_str().unwrap()).unwrap();
        assert_eq!([&[4u8][..], &x, &y].concat(), point.as_bytes());
        assert_eq!(URL_SAFE_NO_PAD.decode(jwk["d"].as_str().unwrap()).unwrap(), secret);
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
