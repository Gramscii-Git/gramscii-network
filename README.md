# gramscii-rete

I computer di una casa, di uno studio o di un'azienda mettono in comune i loro modelli di AI locali, sul wifi
privato. Ogni dispositivo capisce da solo quali modelli può tenere, e la rete decide chi tiene cosa: chi non ha un
modello lo chiede a chi ce l'ha ed è libero. Non serve un server, e i dati non escono dalla rete.

## Come funziona

1. **Cosa può starci.** All'avvio il programma misura il dispositivo: memoria, acceleratore (Apple Silicon o
   NVIDIA) e disco libero. Al proprietario lascia sempre almeno 6 GB, o un quarto della memoria, più 10 GB di
   disco.
2. **Chi tiene cosa.** Ogni dispositivo legge gli altri e calcola lo stesso piano dagli stessi dati, quindi non c'è
   bisogno di un capo. Prima ogni modello del catalogo, dal più importante, trova casa nel dispositivo più piccolo
   dove sta: così i posti grandi restano liberi per i modelli grandi. Poi ogni dispositivo riempie lo spazio che
   avanza con copie dei modelli piccoli, che così rispondono subito a chi li chiede.
3. **Scarica da solo** i modelli che il piano gli assegna, controllando ognuno con la sua impronta sha256.
4. **Risponde alle app.** Qualsiasi app sul dispositivo chiede un modello a `http://127.0.0.1:8471/v1`, nel formato
   che usano quasi tutte le app di AI. Se il dispositivo ha il modello risponde lui, altrimenti la richiesta va a un
   dispositivo libero che ce l'ha. L'intestazione `X-Gramscii-Rete-Device` dice chi ha risposto.
5. **Presta solo quando è libero.** Un modello si carica alla prima richiesta e si scarica dalla memoria dopo 5
   minuti senza richieste. Con `lend = "when-free"` il dispositivo smette di prestare quando il proprietario lo
   sta usando a fondo.

## Sicurezza

- **Sul wifi** un dispositivo annuncia solo a quale rete appartiene. Modelli e hardware si chiedono solo
  attraverso una connessione cifrata.
- **Tra i dispositivi** si parla solo in TLS, e tutti e due i lati devono mostrare un certificato firmato dalla
  chiave della rete. Chi è sullo stesso wifi senza essere stato abbinato non legge niente e non chiede niente.
- **L'abbinamento** funziona come col Bluetooth: i due schermi mostrano lo stesso codice di 6 cifre e il
  proprietario del dispositivo già in rete conferma. La chiave della rete viaggia solo dopo la conferma, cifrata.
  Un invito vale per un solo dispositivo e scade dopo 3 minuti.
- **Ogni dispositivo abbinato può invitarne altri.** Per togliere un dispositivo dalla rete, oggi bisogna creare una
  rete nuova.

## Uso

Serve [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp` sul Mac) e
[uv](https://docs.astral.sh/uv/).

```bash
uv run gramscii-rete status       # cosa può tenere questo dispositivo, o cosa tiene la rete
uv run gramscii-rete create casa  # sul primo dispositivo: crea la rete "casa"
uv run gramscii-rete invite       # su un dispositivo della rete: apre un invito per 3 minuti
uv run gramscii-rete join         # sul dispositivo nuovo: trova l'invito, mostra il codice, entra
uv run gramscii-rete start        # su ogni dispositivo: entra in rete, scarica i suoi modelli, risponde
```

Le impostazioni stanno in `~/.gramscii-rete/settings.toml`:

- `lend`: `when-free`, `always` o `never`;
- `download`: `false` per non scaricare niente;
- `max_memory_gb`: un tetto alla memoria per i modelli;
- `peer_port`, `gateway_port`: le porte.

## Il catalogo

`src/gramscii_rete/catalogue.toml` elenca i modelli, dal più importante, ognuno fissato a una revisione e a
un'impronta sha256. Tutti i dispositivi della rete devono avere lo stesso catalogo: un dispositivo con un catalogo
diverso resta raggiungibile, ma non entra nel piano.

## Cosa manca

- **Telefoni.** Un'app per iPhone e Android che parli lo stesso protocollo (annuncio, TLS, `/state`, `/v1`), per
  usare i modelli della rete e prestare i propri. Oggi un telefono non entra in rete.
- **Versione con server.** Un dispositivo che tiene i dati in un posto solo e distribuisce i modelli, per le reti
  aziendali dove i dispositivi non si vedono tra loro.
- **Togliere un dispositivo** senza rifare la rete.

## Prove

```bash
uv run pytest -q
```

Le prove avviano davvero due dispositivi sul computer, con un finto llama-server, e controllano il passaggio delle
richieste, la cifratura, il rifiuto di chi non è nella rete, l'abbinamento e il piano.
