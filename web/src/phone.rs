//! This phone in the network: its own P-256 key, which never leaves it, and what pairing gave it. The browser
//! keeps them for this page's address only, so the phone uses the computer it paired with.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey};
use p256::pkcs8::{EncodePublicKey, LineEnding};
use serde::{Deserialize, Serialize};

const KEPT: &str = "gramscii-network phone";

#[derive(Clone, Serialize, Deserialize)]
pub struct Phone {
    pub device: String,
    pub name: String,
    pub network: String,
    key: String, // the private key's 32 bytes, base64
}

impl Phone {
    /// A new key, for the request pairing sends.
    pub fn new_key() -> SigningKey {
        use p256::elliptic_curve::Generate;
        SigningKey::generate()
    }

    /// The public half, as the request carries it.
    pub fn public_pem(key: &SigningKey) -> String {
        key.verifying_key().to_public_key_pem(LineEnding::LF).expect("a P-256 key has a PEM form")
    }

    pub fn paired(key: &SigningKey, device: String, name: String, network: String) -> Self {
        Phone { device, name, network, key: STANDARD.encode(key.to_bytes()) }
    }

    /// A challenge from the phone door, signed: ECDSA P-256 with SHA-256, DER, base64.
    pub fn sign(&self, challenge: &[u8]) -> String {
        let bytes = STANDARD.decode(&self.key).expect("the key was stored as base64");
        let key = SigningKey::from_slice(&bytes).expect("the key was stored whole");
        let signature: Signature = key.sign(challenge);
        STANDARD.encode(signature.to_der().as_bytes())
    }

    pub fn load() -> Option<Phone> {
        serde_json::from_str(&storage()?.get_item(KEPT).ok()??).ok()
    }

    pub fn save(&self) -> Result<(), String> {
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
    }
}

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}
