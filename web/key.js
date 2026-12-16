// The phone's private key, made by the browser's WebCrypto and never extractable: IndexedDB keeps the key itself,
// so no script, this app's own included, can read its bytes; it can only ask the browser to sign with it.

const DATABASE = "gramscii-network";
const STORE = "keys";
const PHONE = "phone";
const CURVE = { name: "ECDSA", namedCurve: "P-256" };

function opened() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function within(mode, act) {
  const database = await opened();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = database.transaction(STORE, mode);
      const request = act(transaction.objectStore(STORE));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
  } finally {
    database.close();
  }
}

// A new key pair; only its public half can leave the browser.
export async function generate() {
  return crypto.subtle.generateKey(CURVE, false, ["sign", "verify"]);
}

// The public half, as SubjectPublicKeyInfo DER.
export async function publicDer(pair) {
  return new Uint8Array(await crypto.subtle.exportKey("spki", pair.publicKey));
}

// A key kept as a JSON Web Key by an earlier version, made non-extractable.
export async function imported(jwk) {
  return crypto.subtle.importKey("jwk", jwk, CURVE, false, ["sign"]);
}

export async function keep(privateKey) {
  await within("readwrite", (store) => store.put(privateKey, PHONE));
}

export async function held() {
  return (await within("readonly", (store) => store.get(PHONE))) !== undefined;
}

// The signature of data, ECDSA P-256 with SHA-256, as r and s of 32 bytes each; null without a key.
export async function sign(data) {
  const key = await within("readonly", (store) => store.get(PHONE));
  if (key === undefined) return null;
  return new Uint8Array(await crypto.subtle.sign({ name: "ECDSA", hash: "SHA-256" }, key, data));
}

export async function forget() {
  await within("readwrite", (store) => store.delete(PHONE));
}
