# gramscii-rete

The computers of a home, a studio or a company pool their local AI models over the private wifi. Each device works
out on its own which models it can hold, and the network decides who keeps what: a device without a model asks one
that has it and is free. No server is needed, and the data never leaves the network.

## How it works

1. **What fits.** At start the program measures the device: memory, accelerator (Apple Silicon or NVIDIA) and free
   disk. It always leaves the owner at least 6 GB, or a quarter of the memory, plus 10 GB of disk.
2. **Who keeps what.** Every device reads the others and computes the same plan from the same facts, so nobody is
   in charge. First every model in the catalogue, most important first, gets a home on the smallest device it fits
   on: the large rooms stay free for the large models. Then every device fills what room is left with copies of
   the small models, so they answer at once on the device that asks for them.
3. **Downloads on its own** the models the plan gives it, each checked against its sha256.
4. **Answers apps.** Any app on the device asks for a model at `http://127.0.0.1:8471/v1`, in the format almost
   every AI app uses. If the device holds the model it answers itself, otherwise the request goes to a free device
   that holds it. The `X-Gramscii-Rete-Device` header says who answered.
5. **Lends only when free.** A model loads on its first request and leaves memory after 5 minutes without one.
   With `lend = "when-free"` the device stops lending while its owner is using it heavily.

## Security

- **On the wifi** a device announces only which network it belongs to. Models and hardware are asked only over an
  encrypted connection.
- **Between devices** everything goes over TLS, and both sides must show a certificate signed by the network's key.
  Someone on the same wifi who was never paired reads nothing and asks nothing.
- **Pairing** works as with Bluetooth: both screens show the same six-digit code and the owner of the device
  already in the network confirms. The network's key travels only after the confirmation, encrypted. An invitation
  admits one device and expires after 3 minutes.
- **Every paired device can invite others.** Removing a device from the network takes a new network for now.

## Use

It needs [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp` on a Mac) and
[uv](https://docs.astral.sh/uv/).

```bash
uv run gramscii-rete status       # what this device can hold, or what the network holds
uv run gramscii-rete create home  # on the first device: creates the network "home"
uv run gramscii-rete invite       # on a device of the network: opens an invitation for 3 minutes
uv run gramscii-rete join         # on the new device: finds the invitation, shows the code, joins
uv run gramscii-rete start        # on every device: joins the network, downloads its models, answers
```

Settings live in `~/.gramscii-rete/settings.toml`:

- `lend`: `when-free`, `always` or `never`;
- `download`: `false` to download nothing;
- `max_memory_gb`: a ceiling on the memory for models;
- `peer_port`, `gateway_port`: the ports.

## The catalogue

`src/gramscii_rete/catalogue.toml` lists the models, most important first, each pinned to a revision and a sha256.
Every device of a network must run the same catalogue: a device with another one stays reachable but is left out
of the plan.

## Not there yet

- **Phones.** An iPhone and Android app speaking the same protocol (announcement, TLS, `/state`, `/v1`), to use the
  network's models and lend its own. Today a phone does not join.
- **The version with a server.** One device keeps the data in one place and hands out the models, for company
  networks where devices cannot see each other.
- **Removing a device** without making a new network.

## Tests

```bash
uv run pytest -q
```

The tests really start two devices on the computer, with a stand-in for llama-server, and check how requests are
passed on, the encryption, the refusal of anyone outside the network, pairing and the plan.
