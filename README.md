# Gramscii Network

**Version 0.1.1** · MIT license · Python 3.12+ · macOS and Linux

The computers of a home, a studio or a company pool their local AI models over their private network.

- **Each device measures** what it can hold: memory, accelerator and free disk.
- **The network decides** which device keeps which model.
- **A device without a model asks** one that has it and is free.

Nothing leaves the network: models run on the devices, with [llama.cpp](https://github.com/ggml-org/llama.cpp), and
requests travel between devices encrypted.

This first release shows that the idea works. It runs on computers; phones are the next step
([Not in this release](#not-in-this-release)).

## Contents

- [The idea](#the-idea)
- [Two kinds of network](#two-kinds-of-network)
- [What every device does](#what-every-device-does)
- [How the plan is made](#how-the-plan-is-made)
- [Security](#security)
- [Install](#install)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Choosing models](#choosing-models)
- [Using the network from an app](#using-the-network-from-an-app)
- [Settings](#settings)
- [What a device keeps on disk](#what-a-device-keeps-on-disk)
- [Protocol](#protocol)
- [Not in this release](#not-in-this-release)
- [Development](#development)

## The idea

Not every computer can hold every model. A laptop with 16 GB runs a small model, a workstation with 64 GB runs a
large one, an old desktop runs none. Instead of buying a large machine for everyone, the network lends what each
machine has to spare, as peer to peer file sharing once did with files.

![An app on the laptop asks for a model the laptop does not hold; the workstation that holds it answers](docs/diagrams/idea.svg)

The app never knows where the model ran. The gateway answers from its own device when it can, otherwise from a free
device that holds the model, and says which one in the `X-Gramscii-Network-Device` header.

## Two kinds of network

A network is created in one of two kinds, and keeps it.

| | Without a server | With a server |
|---|---|---|
| Who plans | every device, each computing the same plan | the server |
| How devices find each other | announcements on the local network (mDNS) | they register with the server every 5 seconds |
| The catalogue | each device holds a copy; copies merge | the server's copy is the catalogue |
| Model files come from | Hugging Face, to each device | the server, which fetches each file from Hugging Face once |
| Who can invite a device | any device of the network | only the server |
| Requests | device to device | device to device |
| Suits | a home or a studio | an office, or a network that blocks local announcements |

**Without a server**, no device is in charge:

![A network without a server: every device talks to every other over TLS and downloads its model files from Hugging Face](docs/diagrams/mesh.svg)

**With a server**, the server holds the list of devices, the plan and the files; requests still go straight between
devices:

![A network with a server: members register with the server, which fetches each model file once; requests go device to device](docs/diagrams/server.svg)

## What every device does

![What every device does: measure, find the other devices, plan, download its share, serve; then again every 5 seconds](docs/diagrams/cycle.svg)

1. **Measure.** The device reads its memory, its accelerator and its free disk, and works out what it may give to
   models:

   | Device | Memory for models |
   |---|---|
   | Apple Silicon (unified memory) | the least of: what macOS lets the GPU use (2/3 of memory up to 36 GB, 3/4 above, or `iogpu.wired_limit_mb`), and memory minus the owner's reserve |
   | NVIDIA | the graphics card's memory minus 1 GB |
   | Processor only | memory minus the owner's reserve |

   The owner's reserve is 6 GB or a quarter of memory, whichever is larger. Disk for models is the free disk, plus
   the model files already there, minus 10 GB that always stay free. `max_memory_gb` lowers the memory further.
2. **Find** the other devices: by their announcements without a server, from the server with one.
3. **Plan** which models it keeps ([How the plan is made](#how-the-plan-is-made)).
4. **Download** the models of its share that it does not hold yet, one at a time. Each file is pinned to a
   repository revision and kept only if its sha256 matches the catalogue.
5. **Serve.**
   - **Its own apps**, on `127.0.0.1` only.
   - **The other devices**, through its door, when its owner lets it lend.
   - **Models load on demand.** A model starts in llama-server on its first request and leaves memory after 5
     minutes without one.
   - **When memory runs short**, the least recently used idle model makes room.

## How the plan is made

The plan is a pure function of the devices' budgets and the catalogue. Every device that runs it on the same facts
gets the same plan, which is why a network without a server needs no one in charge.

1. **One home for every model.** Models are taken in catalogue order, the earliest added first. Each goes to the
   device with the **least** free memory that still fits it, among the devices that lend. Devices with an
   accelerator come before devices with only a processor. Choosing the smallest room that fits keeps the large
   rooms free for the large models.
2. **Copies with what is left.** Every device fills its remaining room with copies of the smallest models, so that
   frequent small work, such as embeddings, is answered by the device that asks.
3. **Models with no room anywhere** are listed as such by `status`.

A model needs about its file size × 1.2 + 0.5 GB of memory when loaded: weights, the cache of its context and
llama.cpp's buffers.

Example, two devices and four models:

| Model (memory when loaded) | Step 1 goes to | Why |
|---|---|---|
| embedding model (1.3 GB) | laptop, 10 GB | smallest room that fits |
| small chat model (3.9 GB) | laptop | still fits, 4.8 GB left |
| medium chat model (6 GB) | workstation, 44 GB | the laptop has no room left |
| large chat model (27 GB) | workstation | 38 GB left there, because the small models went to the laptop |

In step 2 the workstation also takes copies of the embedding and small chat models, which fit in what it has left.

## Security

- **Encryption.** Devices talk only over TLS 1.3, and both sides show a certificate signed by the network's key.
  Someone on the same network who was never paired can neither read a device's state nor ask it for a model.
- **Identity.** A device reaching another checks that the certificate belongs to the device id it expects, not
  just to the network.
- **Announcements.** On the local network a device announces only a digest of its network. Which models and which
  hardware it has is asked over TLS.
- **Private keys.** A device's own private key never leaves it.
- **The network's key.** Without a server every device holds it, so any device can invite. With a server only the
  server holds it, so no member can pass for the server.
- **The gateway** listens on `127.0.0.1` only: other machines reach a device only through its TLS door.
- **Each device speaks only for itself.** What a device says of itself, and its registration with a server, are
  believed only for the device its certificate names.
- **A shared catalogue reaches only model files.** An entry that comes from another device is kept only if:
  - its name is a plain file name;
  - its file is a GGUF pinned to a revision on Hugging Face, with its sha256;
  - its date is not ahead of this device's clock by more than an hour;
  - its llama-server arguments name no file or path ([Choosing models](#choosing-models) lists them).

**What the network does not protect yet:**

- **There is no list of admitted devices.** A device's certificate is valid for ten years and cannot be revoked:
  a lost laptop stays in the network until a new network is made.
- **Without a server, every device can admit others,** because every device holds the network's key.
- **What a device says of its memory and disk is believed.** A device that overstates them is given more models,
  and the requests for them.
- **The device that answers a request reads it.** Every device of the network must be trusted with the requests
  sent to the models it holds.

**Pairing** works as Bluetooth numeric comparison:

![Pairing: the new device commits to its keys, both devices show the same six digits, the owner confirms, the certificate arrives encrypted](docs/diagrams/pairing.svg)

- **No device in the middle can win.** The new device commits to its key before it sees the other's. A device in
  the middle can therefore neither pick keys that make the digits match, nor swap the key to certify.
- **One invitation, one device.** An invitation admits one device and closes after 3 minutes, after a pairing or
  after a refusal.

## Install

Requirements:

- macOS or Linux;
- [uv](https://docs.astral.sh/uv/);
- llama.cpp's `llama-server` on the `PATH`: `brew install llama.cpp` on a Mac, or a
  [release](https://github.com/ggml-org/llama.cpp/releases) on Linux.

```bash
git clone https://github.com/Gramscii-Git/gramscii-network.git
cd gramscii-network
uv sync
uv run gramscii-network --version
```

## Quick start

**Without a server**, on the first device:

```bash
uv run gramscii-network create home
uv run gramscii-network search gemma                       # find open GGUF models on Hugging Face
uv run gramscii-network add ggml-org/gemma-4-E2B-it-GGUF --file gemma-4-E2B-it-Q4_0.gguf --name gemma-4-e2b
uv run gramscii-network invite                             # opens an invitation for 3 minutes
```

On each new device, on the same network:

```bash
uv run gramscii-network join                               # finds the invitation and shows the six digits
```

Then on every device:

```bash
uv run gramscii-network start
uv run gramscii-network status                             # in another terminal: devices, plan, models
```

**With a server**, the same steps, with `create office --server` on the server. Add models and invite devices from the
server. Where devices cannot find each other's announcements, `invite` prints the address for
`join --address <host:port>`.

## Commands

| Command | What it does |
|---|---|
| `create [name] [--server]` | Creates a network on this device; with `--server`, this device is its server. |
| `invite` | Opens an invitation for one new device, for 3 minutes. |
| `join [--address host:port]` | Joins the network that invited this device. |
| `start` | Runs this device in the network until stopped. |
| `status` | Shows the devices, the plan and the models without room. When the device is not running, it shows what fits here alone. |
| `search <words> [--limit n]` | Lists open GGUF repositories on Hugging Face, most downloaded first. |
| `add <repository> [--file f] [--name n] [--context tokens] [--arg a]` | Adds a model to the network's catalogue, pinned to the repository's current revision and the file's sha256. |
| `remove <name>` | Removes a model from the catalogue. Its file stays on the devices that hold it. |
| `models` | Lists the catalogue, what fits on this device, and which devices hold each model. |
| `download [names]` | Downloads now, with progress: the named models, or this device's share of the plan. |
| `--version` | Prints the version. |

## Choosing models

The catalogue starts **empty**: the network serves only the models its owners add.

- **Any open GGUF model** on Hugging Face can be added. Repositories that ask users to accept terms first are
  refused.
- **When a repository holds several GGUF files**, for example several quantizations, `add` lists them, and
  `--file` chooses one.
- **`--name`** is the name apps ask for. By default it is the file's name.
- **`--context`** sets the tokens of context: 8192 by default.
- **`--arg`** passes a llama-server argument, once per argument. An embedding model needs `--arg=--embedding`.
  Because the catalogue travels between devices, only arguments that name no file are accepted:
  - on their own: `--embedding`, `--embeddings`, `--reranking`, `--rerank`, `--jinja`, `--no-webui`;
  - with a plain value (letters, digits, `.`, `_`, `-`): `--pooling`, `-fa`/`--flash-attn`,
    `-ctk`/`--cache-type-k`, `-ctv`/`--cache-type-v`, `-np`/`--parallel`, `-b`/`--batch-size`,
    `-ub`/`--ubatch-size`, `--reasoning-format`.
- **One file per model:** models split over several files are not supported yet.

```bash
uv run gramscii-network add Qwen/Qwen3-Embedding-0.6B-GGUF --file Qwen3-Embedding-0.6B-Q8_0.gguf \
    --name qwen3-embedding --arg=--embedding
```

## Using the network from an app

Any app that speaks the usual `/v1` format points at the gateway of its own device:

```bash
curl http://127.0.0.1:8471/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "gemma-4-e2b", "messages": [{"role": "user", "content": "Hello"}]}' -i
```

- **Who answered:** the `X-Gramscii-Network-Device` header names the device that ran the model.
- **What is available:** `GET /v1/models` lists the models some device can serve now, with the devices that hold
  each.

| Answer | Meaning |
|---|---|
| 404 `model_not_found` | the catalogue has no such model |
| 503 `unavailable` | no free device holds the model now |
| 503 `busy` | the device that holds it has no free memory for it now |

## Settings

`~/.gramscii-network/settings.toml`; `GRAMSCII_NETWORK_HOME` moves the whole folder.

| Setting | Default | Meaning |
|---|---|---|
| `lend` | `"when-free"` | `when-free` lends while the processor is below 70% busy; `always`; `never`, which only uses the network and is no model's only home |
| `download` | `true` | `false` keeps only the files already here |
| `max_memory_gb` | none | a ceiling on the memory for models |
| `peer_port` | `8470` | the TLS door other devices reach |
| `gateway_port` | `8471` | the gateway for this device's apps, on `127.0.0.1` |
| `llama_server` | `"llama-server"` | the llama-server program |

## What a device keeps on disk

| File | Content |
|---|---|
| `identity.json` | the network's name, this device's id, its kind (`mesh`, `server` or `member`) and how to reach the server |
| `network.pem` | the network's certificate |
| `network.key` | the network's key, only where devices may invite (mode 600) |
| `device.pem`, `device.key` | this device's certificate and private key (mode 600) |
| `catalogue.json` | this device's copy of the catalogue |
| `settings.toml` | the settings above |
| `models/` | the model files, each with a `.sha256` mark once checked |
| `logs/` | one llama-server log per model |

## Protocol

**Gateway**, plain HTTP on `127.0.0.1:8471`:

| Request | Answer |
|---|---|
| `GET /v1/models` | the models some device can serve now |
| `POST /v1/...` | the request answered by this device or a free device holding the model |
| `GET /network` | the devices, the plan and the models without room, as `status` shows them |

**Door**, TLS with both sides' certificates, on port 8470:

| Request | Who serves it | Answer |
|---|---|---|
| `GET /state` | every device | its id, name, version, accelerator, budgets, models ready, whether it lends now |
| `POST /v1/...` | every device | a request for a model it holds, refused while it does not lend |
| `GET /catalogue` | devices without a server | its copy of the catalogue, for merging |
| `POST /register` | the server | takes a member's state, answers with the devices, the plan and the catalogue |
| `GET /files/<file>` | the server | a model file; 503 while the server is still fetching it |

**How catalogue copies merge.** Without a server, each catalogue entry carries the moment it was added or removed.
Copies merge entry by entry and the latest change wins, so every device ends with the same catalogue whatever the
order of the exchanges.

## Not in this release

- **Phones and browsers.** A phone does not join yet.
- **A list of admitted devices**, and removing one device without making a new network.
- **Models split over several files.**
- **Windows.**
- **Measured speed.** The plan weighs memory, disk and the kind of accelerator, not measured speed.

## Development

```bash
uv run pytest -q
uvx ruff check src tests
```

The tests start real agents on loopback with a stand-in for llama-server and a stand-in for Hugging Face serving tiny
files with real sha256 digests. They cover:

- routing and TLS;
- the refusal of anyone outside the network;
- pairing, including a swapped key;
- catalogue merging;
- the server's registration and file mirror;
- the plan.

## License

[MIT](LICENSE), © 2026 Gramscii.
