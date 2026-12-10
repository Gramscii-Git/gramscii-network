//! Pairing, as the computer's pairing.py does it: the phone commits to its X25519 key, a nonce and its request
//! before it sees the computer's key; both derive the same sealing key and six digits with HKDF-SHA256; the owner
//! compares the digits; the computer's answer comes sealed with AES-256-GCM, the transcript as associated data.

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use hkdf::Hkdf;
use sha2::{Digest, Sha256};
use x25519_dalek::{PublicKey, StaticSecret};

const INFO: &[u8] = b"gramscii-network pairing";

/// What the phone sends first: the hash of its key, a nonce and its request.
pub struct Offer {
    secret: StaticSecret,
    pub public: [u8; 32],
    pub nonce: [u8; 32],
    pub request: String,
    pub commitment: [u8; 32],
}

/// What both sides agree once the phone knows the computer's key.
pub struct Agreement {
    key: [u8; 32],
    pub digits: String,
    transcript: Vec<u8>,
}

impl Offer {
    pub fn new(secret: StaticSecret, nonce: [u8; 32], request: String) -> Self {
        let public = PublicKey::from(&secret).to_bytes();
        let commitment =
            Sha256::new().chain_update(public).chain_update(nonce).chain_update(request.as_bytes()).finalize().into();
        Offer { secret, public, nonce, request, commitment }
    }

    pub fn agree(&self, other: [u8; 32]) -> Agreement {
        let transcript = [self.commitment.as_slice(), &other, &self.public].concat();
        let shared = self.secret.diffie_hellman(&PublicKey::from(other));
        let mut material = [0u8; 36];
        Hkdf::<Sha256>::new(Some(&transcript), shared.as_bytes())
            .expand(INFO, &mut material)
            .expect("36 bytes are within what HKDF-SHA256 gives");
        let number = u32::from_be_bytes([material[32], material[33], material[34], material[35]]) % 1_000_000;
        let mut key = [0u8; 32];
        key.copy_from_slice(&material[..32]);
        Agreement { key, digits: format!("{:03} {:03}", number / 1000, number % 1000), transcript }
    }
}

impl Agreement {
    /// The computer's sealed answer, opened; an error when it was not sealed with this agreement.
    pub fn open(&self, nonce: &[u8], sealed: &[u8]) -> Result<Vec<u8>, String> {
        let nonce = Nonce::try_from(nonce).map_err(|_| "the answer's nonce is not 12 bytes".to_string())?;
        Aes256Gcm::new_from_slice(&self.key)
            .expect("the key is 32 bytes")
            .decrypt(&nonce, Payload { msg: sealed, aad: &self.transcript })
            .map_err(|_| "the answer was not sealed for this pairing".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn unhex(text: &str) -> Vec<u8> {
        (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
    }

    // The computer's pairing.py gives the same values for the same fixed keys: tests/test_pairing.py holds them too.
    const COMPUTER: &str = "ce8d3ad1ccb633ec7b70c17814a5c76ecd029685050d344745ba05870e587d59";
    const COMMITMENT: &str = "c0e14dfa0b7204eca39cf2c977f16f66ddd87740bb7004d2c20c3ebf38c84ef8";
    const BOX: &str = "6de2c3f9a19da078be2f31fb1e7f380c46087af892af7b8f2d6a83d2cc7ce8e26f";
    const REQUEST: &str = r#"{"key": "K", "kind": "phone", "name": "Phone"}"#;

    fn offer() -> Offer {
        Offer::new(StaticSecret::from([1u8; 32]), [3u8; 32], REQUEST.to_string())
    }

    #[test]
    fn the_phone_commits_and_agrees_as_the_computer_does() {
        let offer = offer();
        assert_eq!(hex(&offer.commitment), COMMITMENT);
        let agreement = offer.agree(unhex(COMPUTER).try_into().unwrap());
        assert_eq!(agreement.digits, "536 426");
        assert_eq!(agreement.open(&[4u8; 12], &unhex(BOX)).unwrap(), br#"{"device": "abc"}"#);
    }

    #[test]
    fn an_answer_sealed_for_another_pairing_does_not_open() {
        let mut sealed = unhex(BOX);
        sealed[0] ^= 1;
        let agreement = offer().agree(unhex(COMPUTER).try_into().unwrap());
        assert!(agreement.open(&[4u8; 12], &sealed).is_err());
    }
}
