# Gramscii Network

**Version 0.10.5** · MIT license · Python 3.12+ · macOS and Linux

The computers of a home, a studio or a company pool their local AI models over their private network.

- **Each device measures** what it can hold: memory, accelerator and free disk.
- **The network decides** which device keeps which model.
- **A device without a model asks** one that has it and is free.

Nothing leaves the network: models run on the devices, with [llama.cpp](https://github.com/ggml-org/llama.cpp), and
requests travel between devices encrypted.

This early release shows that the idea works. It runs on computers, and a phone joins with its browser through a
web app that a computer of the network serves ([Phones](#phones)).

## Contents

- [The idea](#the-idea)
- [Two kinds of network](#two-kinds-of-network)
- [What every device does](#what-every-device-does)
- [How the plan is made](#how-the-plan-is-made)
- [Security](#security)
- [The manifest](#the-manifest)
- [Phones](#phones)
- [Studio](#studio)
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
| Model files come from | a device of the network that holds them, else Hugging Face | the server, which fetches each file from Hugging Face once |
| Who can invite a device | any device of the network | only the server |
| The manifest | each device holds a copy; copies merge | the server's copy is the manifest |
| Who can revoke a device | any other device; the network then gets a new key | only the server |
| Requests | device to device | device to device |
| Suits | a home or a studio | an office, or a network that blocks local announcements |

**Without a server**, no device is in charge:

![A network without a server: every device talks to every other over TLS and downloads its model files from Hugging Face](docs/diagrams/mesh.svg)

A file another device of the network already holds comes from that device, over TLS, rather than from Hugging Face,
and a model several devices start keeping at once leaves Hugging Face once: the plan names one of them, its seed, to
fetch it, and the others take it from there.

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

   The owner's reserve is 6 GB or a quarter of memory, whichever is larger. Disk for models is the disk free now,
   plus what the model files already take, a download under way and the files of removed models included, minus 10 GB
   that always stay free.
   `max_memory_gb` lowers the memory further. On NVIDIA, the graphics card's memory the owner's programs take now is
   left to them.
2. **Find** the other devices: by their announcements without a server, from the server with one. A device whose
   addresses change, as a laptop that moves to another network, announces itself at the new ones. While the server
   does not answer, its members ask each other how they are, and keep the last plan it made.
3. **Plan** which models it keeps ([How the plan is made](#how-the-plan-is-made)).
4. **Download** the models of its share that it does not hold yet, one at a time, once its share has stayed the same for
   3 rounds: just after a change of the catalogue or a start, the devices may not agree on the plan yet, and no file
   moves on a plan of the moment. A download whose model leaves the share for 3 rounds stops, and what it wrote stays
   for later. Each file is pinned to a repository revision and kept only if its sha256 matches the catalogue. Without a
   server, the plan names a seed for each model that has a home. When no device lends the file, the seed fetches
   it from Hugging Face. Other devices can download their other models meanwhile. They wait for a lending copy or a
   new plan that makes them the seed, even when the seed reports a failure or pauses sharing. Elapsed time alone
   never starts a second download. A device keeping a private model with no lending home can fetch it for itself.
   When several devices lend a file, the least busy one supplies it. A refused transfer or a wrong digest stops
   the download and appears in the log and in `status`. Only a connection failure permits trying another address
   of the same computer. After fixing the cause, run `gramscii-network download <name>` on the affected device.
   This explicit command uses the server for a member and Hugging Face otherwise. A successful download, a changed
   catalogue entry or an agent restart clears the failure. Measured on
   three devices of one Mac with Qwen3.5-0.8B (0.8 GB): one download of about 5 minutes from Hugging Face, then 4
   seconds for each of the two others, where each of the three had taken 5 minutes before. The log says where each model
   came from, and `status` shows each download under way and how far it got, and each that failed. A member downloads
   from its server. Concurrent requests wait for the same transfer. An interrupted download goes
   on from where it stopped, and one whose source sends more than the file's size stops. A day after a device first sees
   that a model was removed from the catalogue, by its own clock, which runs on while it sleeps or is off, it deletes
   the files it wrote for it, unless the model was added back; no other file of `models/` is touched. The file of a
   model the plan gives another device stays until the disk is needed for this device's share: then the files of removed
   models go first, then the largest, and a ready file only once another device that lends holds that model ready, as it
   may be the copy the network can use. None goes while a llama-server or a download holds it, and a download that finds
   no room waits.
5. **Serve.**
   - **Its own apps**, on `127.0.0.1` only.
   - **The other devices**, through its door, when its owner lets it lend ([Settings](#settings)). A request it took
     always finishes; while its owner is busy, it takes no new one.
   - **Phones**, through the phone door of a computer that can invite. A phone's request is a request of the network:
     that computer answers it itself only while it lends, and otherwise passes it on like its own apps' requests.
   - **Models load on demand.** A model starts in llama-server on its first request and leaves memory after 5
     minutes without one (`idle_minutes`). A model that could not load is not started again for 60 seconds.
   - **No llama-server outlives its agent.** On Linux each stops when the agent that started it dies, however it
     dies. On a Mac, an agent that starts stops the llama-servers of its own `models/` whose agent is gone, as after it
     was killed or the Mac lost power: they would hold their memory, gigabytes each, until the next restart.
   - **When memory runs short**, the least recently used idle model makes room. A model still loading counts as in
     use, a model being stopped counts until its process is gone, and one start at a time takes memory, so two models
     asked at once never load beyond the budget. Where the models share the owner's memory (Apple Silicon and
     processors), a model starts only when the memory free now holds it: a device whose owner's programs take the
     memory waits as a busy one, rather than making them swap.
   - **A model larger than the budget** is neither listed as ready nor loaded: its requests go to a device that can.
   - **A Mac stays awake** while it answers a request, and may sleep again once none runs.
   - **Where a request goes.** To a device that holds the model and has a slot of its llama-server free, in this
     order: the device that answered the same conversation last, since its llama-server still holds that
     conversation's prompt; the asking device, however fast another says it is; the other free devices, the fastest
     with the model first ([How fast a device is](#how-fast-a-device-is)), then the least busy. A
     conversation is the one its app names, with `prompt_cache_key` in the body or the `X-Session-Affinity` header,
     as Pi does; otherwise its messages up to the first of the user, which each of its requests repeats. A device
     whose slots are all taken passes the request to another copy; when no copy has a slot free, the request waits
     in the queue of the first. The body of a request goes on as the app sent it, and its answer names the model
     as the catalogue does, never by the path of its file on the device that answered.
   - **When it cannot answer**, because it has no memory free for the model now, its llama-server stopped before
     answering, or another device declines, the request goes to the next free device that holds the model. A device that
     does not answer at one of its addresses within 3 seconds is asked at the next one, and one reached at none is asked
     after every other device for 30 seconds. **An answer cut off once it began says so:** a streamed one, the usual
     case for chats and coding agents, ends with an error event of the OpenAI format, code `answer_cut`, on which the
     OpenAI SDK and the clients of its format raise an error, where a stream that only stopped would pass for a whole
     answer; one that is not streamed reaches the app cut, and cannot be read. While the devices that hold the model are
     busy, for lack of memory or because their owner keeps them busy, the gateway asks them again after 1, 2, 4 and then
     every 8 seconds, each time sending the request whole, for up to 30 seconds, then answers 503 with `Retry-After:
     30`; it does not wait when no device holds the model, can load it or ever lends it.

## How the plan is made

The plan is a pure function of the devices' budgets and the catalogue. Every device that runs it on the same facts
gets the same plan, which is why a network without a server needs no one in charge.

1. **Assign one home before making copies.** A device must lend, have room in memory and on disk, support the
   model's options and either hold its files or allow downloads. In catalogue order, the planner prefers a ready
   copy, then measured speed, then the least free memory that fits. Among unmeasured devices it prefers an
   accelerator. Device ids break ties.
2. **Check competing placements.** If any model lacks a home, the planner also compares two arrangements that
   group devices by accelerator availability and fit without using speed. One follows catalogue order. The other
   starts with models that have the fewest eligible devices, then the largest memory and disk requirements.
   The plan covering more models wins. Ties favour earlier catalogue entries, then more ready copies. This is a
   heuristic. It does not search every possible arrangement.
   For example, with 6 GiB and 12 GiB available, a 3.8 GiB model can go to the smaller computer so the larger
   one can hold a 9.3 GiB model, even if it already has the small file.
3. **Make copies with the space left.** Each computer takes the smallest models first. The first home of each
   model is its seed. `status` lists models for which no lending home was assigned.

### How fast a device is

A language model reads about all of its weights for each token it writes, so the speed of a device is the memory it
reads a second. Each device measures it from its own answers: the tokens a second llama-server's timings give for an
answer of at least 16 tokens, times the model's size. The figure is the middle of the last 16 answers of each model,
kept in `speed.json` across restarts. `status` distinguishes a measured speed from a device with no samples.
An invalid measurement file stops startup with the path to the file. Check its contents before restarting.

- **The plan** compares devices in steps that double, so figures that wander with the load move no model file: two
  devices a step apart differ by about twice.
- **The gateway** compares, for each model, the pace each other device measured with it, the tokens a second, and
  ranks devices without a measurement for that model after measured ones. What a device says of its speed
  orders only the other devices: a request the asking device can answer stays there, so no device draws requests to
  itself by saying it is fast.
- **Measured on one Mac mini** with Qwen3.5-0.8B: 82 tokens a second, 68 GB/s, the same on three devices of it. A small
  model reads less than the memory could give, so its figure is lower than the chip's; a mixture of experts reads only
  the experts it uses, so its figure is higher. Each device is measured on the models it answers: two devices are
  compared best on the same model, which the gateway does.

**A device that leaves keeps its place for 30 minutes,** a laptop gone to sleep for instance: nothing is asked of
it meanwhile, and no other device downloads its models. Past that, its models find another home.

**Each request has the whole context.** A model answers as many requests at once as its slots (`add --slots`, 1 by
default), and each of them has the model's whole `--context`, in a cache of its own: llama-server starts with
`-np <slots>`, `-c <context × slots>` and, where it knows it, `--no-kv-unified`. A llama-server started with one shared
context for every slot refuses every request with "Context size has been exceeded" as soon as their prompts together
pass it; measured on llama-server 1.0.0 (build 12359) with Qwen3.5-0.8B, two prompts of 1,224 tokens at once in two
slots of 2,048 tokens are both answered.

A model needs, when loaded, its file size and a tenth more, plus the cache of the whole context of every slot, plus
0.5 GB of llama.cpp's buffers. llama-server allocates the cache for every token when it starts, so the context weighs
as much as the file: 65,536 tokens take Qwen3-Embedding-0.6B from 0.64 GB on disk to 8.15 GiB loaded. `add`
reads what each token takes from the file's header: a key and a value of 16 bits for every key-value head of every
layer. The figure is an upper bound for models whose layers see only a window of the context. Measured with
llama-server on Qwen3-Embedding-0.6B, the cache took 448 MiB at 4,096 tokens and 7,168 MiB at 65,536, as `add`
computes; the buffers took about 90 MiB, so the estimate stays about 0.45 GiB above what that model uses. Recent
llama-servers also keep past prompts in memory besides their slots, up to 8 GiB, which the estimate does not count:
a device starts them with `--cache-ram 0` wherever its llama-server knows that option. A model with a draft model
counts both: the draft model's file and a tenth more, the cache of the same context and its own buffers, and both
files on the disk. Measured on Qwen3-1.7B with Qwen3-0.6B as its draft model, at 8,192 tokens: 2.5 GB of weights and
1.9 GB for the cache of both and the buffers, 4.4 GB against the 5.7 GB `add` computes.

Example, two devices and four models:

| Model (memory when loaded) | Step 1 goes to | Why |
|---|---|---|
| embedding model (1.3 GB) | laptop, 10 GB | smallest room that fits |
| small chat model (3.9 GB) | laptop | still fits, 4.8 GB left |
| medium chat model (6 GB) | workstation, 44 GB | the laptop has no room left |
| large chat model (27 GB) | workstation | 38 GB left there, because the small models went to the laptop |

In step 3 the workstation also takes copies of the embedding and small chat models, which fit in what it has left.

## Security

- **Encryption.** Devices talk only over TLS 1.3, and both sides show a certificate signed by the network's key.
  Someone on the same network who was never paired can neither read a device's state nor ask it for a model.
- **Identity.** A device reaching another checks that the certificate belongs to the device id it expects, not
  just to the network.
- **Announcements.** On the local network a device announces only a digest of its network. Which models and which
  hardware it has is asked over TLS.
- **Private keys.** A device's own private key never leaves it.
- **The network's key.** Without a server every computer holds it, so it can invite, unless it joined as a guest
  (`invite --guest`): a guest uses and lends models, and can neither invite, revoke nor serve phones, nor change the
  catalogue: `add` and `remove` refuse there, and no device takes a guest's copy of the catalogue. With a server
  only the server holds it, so no member can pass for the server.
- **Where the doors open.** The door and the phone door listen on every network the device is on, or only on its
  addresses within `subnets` when the settings name some; announcements then go only there too.
- **The gateway** listens on `127.0.0.1` only: other machines reach a device only through its TLS door. It answers
  no page of a browser but those this device serves itself: a page of a site, which the browser names in `Origin`,
  and a host name made to point at this device (DNS rebinding), which it names in `Host`, get 403.
- **What a device says of itself is checked before it is used.** A state of another protocol, or with a field
  missing or of another kind, is not believed, and the device that gave it is left out of the plan, without
  stopping the device that reads it. A member leaves aside a view of the server it cannot read whole, and keeps the
  last one; a device leaves aside an answer that is not JSON, and a catalogue or a manifest that is not a list.
- **A request reaches only `/v1/` of llama-server.** The path after `/v1/` is lowercase words, digits, `_` and `-`
  between slashes, so a path made to climb out of it, with `..` or an encoded `?`, gets 404.
- **Refusals reach the log a bounded number of times.** Each is logged once an hour, and each kind at most 256 times
  an hour for each device that showed its certificate, and 256 for the rest together: past that, the refusals are
  counted, and the count is logged when the hour ends. Whoever varies what it sends fills neither the device's memory
  nor its log, cannot keep what follows out of it, and a device cannot spend another's share. A line is cut to 300
  characters and kept on one line.
- **A request that cannot be handled**, a body of another shape sent to any door included, gets a refusal in JSON,
  and reaches the log as the refusals do.
- **Every device is declared.** A device's door answers only the computers the [manifest](#the-manifest) admits,
  each showing the very certificate it was given when it paired. A phone reaches only the phone door.
- **A new network key needs the current one.** A device installs a new network key only if the holder of the
  current one endorsed it.
- **Each device speaks only for itself.** What a device says of itself, and its registration with a server, are
  believed only for the device its certificate names.
- **A shared catalogue reaches only model files.** An entry that comes from another device is kept only if:
  - its name is a plain file name;
  - its file is a GGUF pinned to a revision on Hugging Face, with its sha256;
  - its date is not ahead of this device's clock by more than an hour;
  - its llama-server arguments name no file or path ([Choosing models](#choosing-models) lists them).

**What the network does not protect yet:**

- **Without a server, every computer but a guest can admit others,** because it holds the network's key, and a
  computer taken over takes the network: invite the computers that need not admit anyone as guests, or, in an
  office, use a server. `invite` says so before its owner confirms. Every admission is in the manifest, which every
  device holds and `devices` lists.
- **Without a server, a device that is off when another is revoked is revoked too,** and pairs again: the new
  network key reaches only the devices that answer. Such a device, and the one revoked, notice it: when the devices of
  their manifest have announced another network key for 2 minutes and none of them answers over TLS under the key it
  holds, the log and `status` say so, and how to pair again. Announcements, which anyone on the local network can
  make, are not enough alone.
- **What a device says of its memory and disk is believed.** A device that overstates them is given more models,
  and the requests for them.
- **The device that answers a request reads it.** Every device of the network must be trusted with the requests
  sent to the models it holds; `invite` and `join` say so. A device whose requests must stay among some devices
  names them in `ask_only` ([Settings](#settings)): its apps' and phones' requests go to no other. A device is named
  there by its id, or by the name the manifest declares for it, which its owner saw when it paired, never by the name
  it gives of itself; a name two devices of the manifest share names neither.
- **The web app runs only its own files.** The phone door serves it with a Content-Security-Policy that admits its own
  scripts and WebAssembly and no script inside a page or from elsewhere.
- **A phone's key lives in its browser** and never leaves it, not even to the web app: the browser makes it with
  WebCrypto as a key that cannot be extracted, keeps it in the page's IndexedDB, and only signs with it. What pairing
  gave, the phone's id, name and network, is in the page's storage beside it. A script running in the page could
  still have the browser sign until it is closed, but could not carry the key away. If the browser loses the private key,
  forget the network and pair again. The app only signs with a key in IndexedDB.
- **A phone trusts the certificate it installs on the strength of its fingerprint.** The page hands it out over
  plain HTTP, because the phone trusts nothing of the network yet: someone on the same network could hand out
  another, and only a comparison with the fingerprint on the computer tells them apart.
- **The certificate a phone installs** is its computer's own, not the network's key, and it cannot vouch for a site
  on the internet. Whoever stole its key from that computer could still pass for a server on a private address of
  the network the phone is on. When that computer leaves the network, remove its certificate from the phones.

**Pairing** works as Bluetooth numeric comparison:

![Pairing: the new device commits to its keys, both devices show the same six digits, the owner confirms, the certificate arrives encrypted](docs/diagrams/pairing.svg)

- **No device in the middle can win.** The new device commits to its exchange key and to its request (the public
  key to certify, its name and its kind) before it sees the other's key. A device in the middle can therefore
  neither pick keys that make the digits match, nor change the request.
- **The owner sees who asks.** The device that invites shows the new device's name and kind next to the digits.
- **Both sides compare.** A computer that joins asks its owner whether the device letting it in showed the same
  digits, and keeps nothing otherwise: anyone on the wifi can open an invitation, under any network's name.
- **One invitation, one device.** An invitation admits one device and closes after 3 minutes, after a pairing or
  after a refusal.

## The manifest

The manifest is the list of the devices the network admits. Every device holds a copy:

| Each entry holds | |
|---|---|
| the device's id | twelve hexadecimal digits, given when it pairs |
| its name and kind | as the device sent them when pairing, and its owner saw them: a `computer`, a `guest` (a computer invited with `--guest`, without the network's key) or a `phone` |
| its certificate | the very one it was given: another certificate for the same id is refused |
| when it was admitted | and when it was revoked, once it is |
| a signature | by the network's key, so any device may pass on an entry and none can forge one |

- **Pairing declares.** The device that invites adds the new device to the manifest and hands it the manifest.

  A certificate signed after the first admission and never declared stays refused.
- **Copies merge.** Without a server, devices exchange their copies, and a revocation outlasts the admission it
  revokes. With a server, members take the server's copy.
- **`devices`** lists every device the manifest admits, which of them are online, and the ones revoked.
- **`revoke <device>`** takes a device out of the network:
  - **with a server**, on the server: the server and every member refuse the device from then on;
  - **without a server**, on any other device: since the revoked device holds the network's key too, the network
    gets a new key. `revoke` lists the devices that will receive it and those that will be revoked too because
    they do not answer, asks for confirmation, then hands the new key to each device over TLS. Each one reopens
    its door with it, and the revoked device reaches nobody. A guest gets its new certificate and no key. What it
    hands over is kept on its disk first: a
    revocation that stops halfway, as when the computer loses power, ends with `revoke --finish`, so the devices that
    took the new key are not left apart.

## Phones

A phone joins with its browser: a computer of the network that can invite serves it a web app, written in Rust and
compiled to WebAssembly. Nothing is installed from a store. In a network with a server, that computer is the server.

1. In [Studio](#studio), choose **Connect a phone** on the computer that will serve it. Keep both devices
   on the same local network. If Studio lists several addresses, choose the one the phone can reach.
   Scan the first QR code or type the address beneath it. The guide opens over HTTP.
2. **Check the certificate once for this computer.** Download it and compare its SHA-256 fingerprint in
   the phone's certificate details with all 32 bytes shown on the computer. Stop if they differ. The guide
   alone cannot establish trust. The certificate belongs to this computer and its key stays here.
   - On iPhone, allow the profile download in Safari and install it in Settings → General → VPN & Device
     Management. Enable full trust for the verified certificate in General → About → Certificate Trust Settings.
   - On Android, find Install a certificate in Settings, choose CA certificate and select the downloaded file.
     Menu names vary by device.
3. Choose **Open invitation** in Studio. The three minutes start here. This invitation accepts one phone
   through the HTTPS app. It listens on loopback and is never announced to computers. Open **Open Gramscii**
   in the guide or scan the second QR code. Never bypass a certificate warning.
4. Name the phone and choose **Show pairing code**. Compare all six digits on both screens. Only choose
   **Codes match** on the computer if they agree. Save the HTTPS address in the same browser for later visits.

From a terminal, `gramscii-network phone` prints the fingerprint and both addresses for each eligible interface.
It draws a setup QR code in an interactive terminal. After verifying the certificate, run `gramscii-network invite`
and open the HTTPS app. This general invitation also accepts computers. Only one invitation can be open at a time.

Studio and the command list current private IPv4 addresses allowed by `subnets` and named by the HTTPS certificate.
If none match after a network change, check the interface and restart the agent. If the app cannot reach the
computer, check Wi-Fi, local network access and firewall rules. A closed invitation needs a new invitation.
If another device is using one, let it finish or cancel it on the computer before opening another.

- **A phone never holds the network's key,** with a server or without: it cannot invite or revoke. It keeps only its
  own P-256 key, made in the browser, which never leaves it.
- **Each visit opens a session.** The phone signs a challenge from the computer with its key. The computer checks the
  signature with the certificate the manifest declares for that phone and opens a session for 12 hours. A revoked
  phone loses its session at once. A challenge carries until when it may be answered, signed with a key only that
  computer holds, so the computer keeps none it gives: whoever asks for challenges, from however many addresses,
  fills no memory and takes no phone's place. It remembers only those a phone of the network signed, for their 60
  seconds, so each opens one session. A phone holds one session: a new one ends the one before.
- **What a phone does.** It sees the computers, what they hold and the phones online. It asks the network's models,
  and the answer appears as it is written; the computer it reaches answers it itself only while it lends. It reports
  what it could hold, measured in the browser: the storage the browser grants the page, the memory, the WebAssembly
  memory a page may take, and the GPU the browser offers. Models do not run on phones yet: these reports measure
  that next step.
- **A phone uses the computer it paired with.** The browser keeps the phone's key for that page's address only:
  clearing the site's data means pairing again. The conversation stays in memory. An interrupted or empty
  reply leaves the question in the composer and stays out of the conversation sent on the next turn.
- **A phone reaches only the phone door.** The door between computers refuses it, so a phone cannot lend, register
  with a server or hand over a network key.
- **A new network key.** When a network without a server gets a new key, phones stay admitted and install nothing.

## Studio

[Download Studio for Apple Silicon](https://github.com/Gramscii-Git/gramscii-network/releases/download/v0.10.5/Gramscii-Network-0.10.5-macOS-arm64.zip)
or [get the Linux launcher](https://github.com/Gramscii-Git/gramscii-network/releases/download/v0.10.5/Gramscii-Network-0.10.5-Linux.tar.gz).
The interface is in English. On macOS unpack the ZIP and open Gramscii Network. The app has an ad hoc signature,
without Apple notarization. Gatekeeper may block it. On Linux extract the archive and run
`Gramscii-Network.sh` from its folder in a graphical session with a browser and systemd user services.

The first launch needs internet access. It prepares uv, Python and the packaged version of Gramscii Network under
`~/.local/share/gramscii-network/studio/<version>`. An existing command-line installation can open the same window
in a browser with `gramscii-network studio`. Both use the current device folder. The agent runs independently of
the window and stays up when it closes. Let any active requests finish before confirming a service restart.

1. **Create network** names a network without a server. **Join a network** looks for an invitation or asks a
   computer on the same local network to let this one in. Both set up llama-server and start the user service.
   A computer that already belongs to a network opens its dashboard or offers to set up its service.
2. **Invite** a trusted computer. A guest can use and share models. An administrator also receives the network
   key and can admit and revoke devices. On a network with a server, the server keeps the key. Compare the six
   digits on both screens. Refuse a mismatch. A name alone proves nothing about who is asking.
3. **Connect a phone** opens the [certificate guide and pairing steps](#phones). Only computers that can
   invite devices show this button.
4. On an empty catalogue, **Check fit** reads the header of Qwen3 0.6B Q8_0 and asks the running planner where
   it fits. Check the estimated memory, file size and computers before adding it. The network follows its existing
   download settings. Use the [commands](#commands) to manage other models.
5. **Chat** lists ready chat candidates, local first and then those on permitted lenders, by increasing estimated
   memory in each group. Models explicitly configured for embeddings or reranking are excluded. The gateway picks
   the answering device. Messages stream into the window and are kept in memory for the conversation. The answering
   computer sees the messages. An interrupted response is marked incomplete and excluded from subsequent turns.
6. **Pause sharing** stops this computer taking new work from other devices. Work already accepted finishes.
   The marker `sharing.paused` in the device folder persists through restarts. Resume removes it without changing
   the lending policy or model placement. The Mac menu shows the network counts and offers the same switch.
   Closing the Mac window keeps the menu available. Quit Studio ends the interface.

Studio binds a temporary port on IPv4 loopback. A one-use secret in the launch URL fragment authorizes one
same-origin WebSocket. Closing the tab ends that session. Open Studio again for another one. Keep the launch URL
private. Only the local computer can manage its service from this window. The [phone app](#phones) is separate.

## Install

**Upgrade all computers together.** Version 0.10.5 uses protocol 8 for placement and file transfers. Computers
on different protocols exclude one another from the plan. Let work finish and stop the agents before a coordinated
upgrade, including the server if the network has one.

On each computer, macOS on Apple Silicon or Linux, one line in a terminal:

```bash
curl -LsSf https://github.com/Gramscii-Git/gramscii-network/releases/latest/download/install.sh | sh
```

The installer, `install.sh` in this repository:

1. installs [uv](https://docs.astral.sh/uv/) if it is missing, and with it this release of gramscii-network, whose
   package carries the phone app already built;
2. runs `gramscii-network setup`, which:
   - **finds llama.cpp's `llama-server`, or installs it:** with Homebrew on a Mac that has it, otherwise the build
     of llama.cpp's [releases](https://github.com/ggml-org/llama.cpp/releases) for this system (Metal on a Mac,
     CUDA with its runtime beside an NVIDIA card on Linux, the processor's otherwise), downloaded only when its
     sha256 is the digest GitHub gives for it, unpacked under `~/.local/share/gramscii-network/llama.cpp` and named
     by its path in `settings.toml`;
   - **brings the computer into the network on the wifi:** it asks to join ([Joining](#joining)) and waits, up to 30
     minutes, for a device of the network to let it in; where no network answers, it offers to make one here;
   - **installs the user service** and starts it at login. On Linux, installing the service restarts it even if
     it is already running. A restart can interrupt a request, so let work finish before running the installer;
   - **checks the running agent** through the local gateway. The gateway must report this computer first, on the
     expected network, with the installed version and protocol. A different device, a stale process or an
     incomplete state stops setup with an error. A successful setup prints the version that answered.

When the local catalogue is empty and this computer can add models, setup shows how to search for and add the
first one. This also applies when you run setup again. Use `gramscii-network status` to see which models are ready.

Run it again to update: `setup` keeps the network the computer is in. A Mac with an Intel processor installs
llama.cpp with Homebrew first. `start` reads llama-server's version and options, and stops, saying why, when it
cannot or when the help does not list the options it starts llama-server with.

By hand, the package alone:

```bash
uv tool install https://github.com/Gramscii-Git/gramscii-network/releases/download/v0.10.5/gramscii_network-0.10.5-py3-none-any.whl
gramscii-network setup                              # or the commands of the quick start
```

From a copy of the code, `uv sync` installs it to run with `uv run gramscii-network`; the phone app is then built
apart ([Development](#development)), and until it is, `start` says so and phones get an error.

### Joining

A computer in no network asks to join one, and a device of the network lets it in:

1. **It asks.** `setup`, or `join` where no invitation is open, announces on the wifi that this computer, by its
   name, asks to join, and waits. The announcement carries nothing else.
2. **The network tells its owners.** Every device that can let it in, one that holds the network's key, shows a
   notification (on a Mac, and on Linux with `notify-send`), logs it, and lists it in `status`. Anyone on the wifi
   can ask: a device shows at most 5 notifications an hour, and nothing else follows from asking. A name that
   starts with a dash, which a command could take for an option, is left aside, and a notification starts with this
   program's words, never with the name.
3. **An owner lets it in** with `gramscii-network admit` on any of those devices, which opens an invitation for that
   computer alone. The computer takes it by itself, and **both** screens show six digits: the owner confirms on the
   device that admits, and the computer's owner on the computer, before it keeps anything; the computer says which
   device and network answered it, as they name themselves. Someone else on the wifi
   who answered the computer, with an invitation into a network of their own under the same name, shows other
   digits.

Where the wifi lets no announcement through, as guest networks often do, `invite` on a device of the network prints
its address for `join --address <host:port>` on the new computer.

## Quick start

**Without a server**, on the first device:

```bash
gramscii-network create home
gramscii-network search gemma                       # find open GGUF models on Hugging Face
gramscii-network add ggml-org/gemma-4-E2B-it-GGUF --file gemma-4-E2B-it-Q4_0.gguf --name gemma-4-e2b
gramscii-network invite                             # opens an invitation for 3 minutes
```

On each new device, on the same network:

```bash
gramscii-network join                               # finds the invitation and shows the six digits
```

Or, without opening an invitation first: `gramscii-network join` (or `setup`) on the new device, which asks to join
and waits, then `gramscii-network admit` on a device of the network ([Joining](#joining)).

Then on every device:

```bash
gramscii-network start
gramscii-network status                             # in another terminal: devices, plan, models
gramscii-network devices                            # the devices the manifest admits
```

**With a server**, the same steps, with `create office --server` on the server. Add models and invite devices from the
server. Where devices cannot find each other's announcements, `invite` prints the address for
`join --address <host:port>`, and when the server's address changes, `gramscii-network server <address or host name>`
on each member says where it is now. A member also keeps the address it last saw the server announce.

**As a service**, so the device runs at every login and starts again after it stops:

```bash
gramscii-network service install                    # launchd on a Mac, systemd on Linux
gramscii-network service remove
```

## Commands

| Command | What it does |
|---|---|
| `studio` | Opens [Studio](#studio) in the system browser. |
| `setup` | Finds llama-server or installs it, brings this computer into the network on the wifi or makes one, and runs it as a service ([Install](#install)). |
| `admit [name] [--guest]` | Lets in a computer that asks to join: an invitation for it alone, and the six digits to compare ([Joining](#joining)). |
| `create [name] [--server]` | Creates a network on this device; with `--server`, this device is its server. |
| `invite [--guest]` | Opens an invitation for one new device, for 3 minutes; with `--guest`, without a server, the computer joins without the network's key. Before its owner confirms, it says what the new device will be able to do and read. |
| `join [--address host:port]` | Joins the network that invited this device; where no invitation is open, asks to join and waits up to 30 minutes for `admit`. The new computer's owner confirms the six digits too. |
| `start [--log]` | Runs this device in the network until stopped; with `--log`, writes its log to `logs/agent.log`, kept to five files of 10 MB. |
| `service install\|remove` | Runs `start --log` as a service of this user, at login. Installing restarts the service through launchd on a Mac or systemd on Linux. |
| `server <addresses> [--port p]` | On a member: where the server is now, by address or host name, when announcements do not reach it. |
| `phone` | Shows how to add a phone: the certificate page, the certificate's fingerprint and the app's address ([Phones](#phones)). |
| `devices` | Lists the devices the manifest admits, which are online, and those revoked. |
| `revoke <device> [--yes]` | Takes a device out of the network, by id or by name ([The manifest](#the-manifest)). |
| `revoke --finish` | Ends a revocation without a server that stopped halfway: the new network key goes to the devices still to take it, then this device installs it. |
| `status` | Shows the devices, the models each device's llama-server does not know the options of, the plan and the models without room, and what this device's gateway and door did since it started: the requests of its apps and phones by the device that answered them, those it answered for other devices, with the tokens each answer says it read and wrote, and how many requests went to another copy, waited or were refused. When the device is not running, it shows what fits here alone. |
| `connect [--model name]` | Prints the settings that point apps and agents at this device's gateway: any app of the OpenAI format, Claude Code, Codex, OpenCode and Pi; warns when the model's context is below the 32,768 tokens coding agents often send. |
| `search <words> [--limit n]` | Lists open GGUF repositories on Hugging Face, most downloaded first. |
| `add <repository> [--file f] [--name n] [--context tokens] [--slots n] [--arg a] [--draft repository] [--draft-file f] [--plan]` | Adds a model to the network's catalogue, pinned to the repository's current revision and the file's sha256, with its draft model's file pinned the same way. With `--plan`, it only shows which devices would keep it and download it, and which would stop keeping another model. |
| `remove <name> [--plan]` | Removes a model from the catalogue. Each device that holds its file deletes it a day after it sees the removal, unless the model was added back. With `--plan`, it only shows which devices would delete its file and how the plan would change. |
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
- **`--context`** sets the tokens of context of each request: 8192 by default, or what the model was trained for when
  that is less, as its file's header says. A context beyond what it was trained for is refused.
- **`--slots`** sets the requests it answers at once, from 1 to 64, each with the whole context: the model's memory
  grows with them. `--arg=-np` or `--arg=--parallel` say the same, once.
- **`--arg`** passes a llama-server argument, once per argument. An embedding model needs `--arg=--embedding`.
  llama-server takes an option's value as the next argument, so `--arg=-fa=on` is kept as `-fa` and `on`.
  Because the catalogue travels between devices, only arguments that name no file are accepted:
  - on their own: `--embedding`, `--embeddings`, `--reranking`, `--rerank`, `--jinja`, `--no-webui`;
  - with a plain value (letters, digits, `.`, `_`, `-`): `--pooling`, `-fa`/`--flash-attn`,
    `-ctk`/`--cache-type-k`, `-ctv`/`--cache-type-v`, `-b`/`--batch-size`, `-ub`/`--ubatch-size`,
    `--reasoning-format`;
  - the slots: `-np`/`--parallel` with a number from 1 to 64;
  - speculative decoding: `--spec-type` with any kinds llama.cpp names, several joined by commas, each of
    lowercase letters and digits joined by single `-`. Some need no second model: the n-grams of the context itself
    (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`) or the layers that draft inside the
    model itself (`draft-mtp`). The sizes `--spec-ngram-mod-n-min`, `--spec-ngram-mod-n-max`,
    `--spec-ngram-mod-n-match`, `--spec-ngram-{simple,map-k,map-k4v}-{size-n,size-m,min-hits}`,
    `--spec-draft-n-max` and `--spec-draft-n-min` take digits, `--spec-draft-p-min` a plain value.
- **`--draft`** gives the model a draft model: a small model of the same family, whose tokens the large one checks
  several at a time, as llama-server's speculative decoding does. Its file is pinned as the model's own, and every
  device that keeps the model keeps both files. `--draft-file` chooses the file when the repository holds several.
  A draft model goes with a kind named `draft-<name>`: `add` names `draft-simple` unless an `--arg` names another,
  such as `draft-eagle3`, `draft-dflash` or `draft-mtp` for a model whose drafting layers are in a file of their own.
- **A device takes a model only if its llama-server knows every option the model's arguments name**, and every kind
  of `--spec-type` they name, as its help lists them. Options and kinds change between versions of llama.cpp, and the
  catalogue admits a new kind without a new version of this program: a device
  whose llama-server does not know one neither keeps the model nor loads it, and its apps get the model from a device
  that can. `status` shows the version of each device's llama-server and the models it does not know the options of.
- **One file per model:** models split over several files are not supported yet.

```bash
gramscii-network add Qwen/Qwen3-Embedding-0.6B-GGUF --file Qwen3-Embedding-0.6B-Q8_0.gguf \
    --name qwen3-embedding --arg=--embedding
gramscii-network add <repository> --file <file> --name agents --context 65536 --slots 2
gramscii-network add <repository> --file <file> --name coder --arg=--spec-type --arg=ngram-mod
gramscii-network add <repository> --file <file> --name heads --arg=--spec-type --arg=draft-mtp
gramscii-network add Qwen/Qwen3-1.7B-GGUF --file Qwen3-1.7B-Q8_0.gguf --name qwen3-1.7b \
    --draft Qwen/Qwen3-0.6B-GGUF --draft-file Qwen3-0.6B-Q8_0.gguf
```

## Using the network from an app

Any app that speaks the usual `/v1` format points at the gateway of its own device:

```bash
curl http://127.0.0.1:8471/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "gemma-4-e2b", "messages": [{"role": "user", "content": "Hello"}]}' -i
```

- **Settings for agents:** `gramscii-network connect` prints them for Claude Code, Codex, OpenCode and Pi. Claude
  Code gets the model for each name its agents ask for (`fable`, `opus`, `sonnet`, `haiku`), since the gateway serves
  a request by its model's name.
- **Who answered:** the `X-Gramscii-Network-Device` header names the device that ran the model.
- **Tokens:** `status` adds up the tokens each answer says it read and wrote: its `usage`, and otherwise the
  `timings` llama-server ends every answer with, which a streamed chat answer gives even when the app does not ask
  for its usage. The gateway changes no request.
- **What is available:** `GET /v1/models` lists the models some device can serve now, with the devices that hold
  each.

| Answer | Meaning |
|---|---|
| 400 `invalid_request_error` | the body is not a JSON object |
| 404 `model_not_found` | the catalogue has no such model |
| 503 `unavailable` | no free device holds the model now, or none of those that hold it could load it |
| 503 `unavailable`, with `Retry-After: 30` | the devices that hold the model stayed busy for 30 seconds |
| 500 `internal_error` | the request could not be handled; the log says why |

## Settings

`~/.gramscii-network/settings.toml`; `GRAMSCII_NETWORK_HOME` moves the whole folder.

| Setting | Default | Meaning |
|---|---|---|
| `lend` | `"when-free"` | `when-free` stops taking requests from the network once the owner's programs keep the processor or the accelerator 70% busy, this device's own models left out, and takes them again only below 50%; `always`; `never`, which only uses the network and is no model's only home |
| `download` | `true` | `false` keeps only the files already here: the plan gives this device no other model |
| `max_memory_gb` | none | a ceiling on the memory for models |
| `peer_port` | `8470` | the TLS door other devices reach |
| `gateway_port` | `8471` | the gateway for this device's apps, on `127.0.0.1` |
| `llama_server` | `"llama-server"` | the llama-server program |
| `phone_port` | `8472` | the HTTPS door that serves phones the web app, on computers that can invite |
| `certificate_port` | `8473` | the plain page that hands phones this computer's certificate for phones |
| `idle_minutes` | `5` | how long a model stays loaded without requests |
| `answer_seconds` | `600` | how long a request waits for the next piece of its answer before it is given up |
| `subnets` | none | the networks the doors open and the device announces itself on, such as `["192.168.1.0/24"]` |
| `ask_only` | none | the devices, by name or id, this device's apps and phones send requests to besides this device itself, such as `["Mac Studio"]`; none for every device |

A setting that cannot be read stops the command, naming it.

## What a device keeps on disk

| File | Content |
|---|---|
| `identity.json` | the network's name, this device's id, its kind (`mesh`, `server` or `member`) and how to reach the server |
| `network.pem` | the network's certificate |
| `network.key` | the network's key, only where devices may invite (mode 600) |
| `device.pem`, `device.key` | this device's certificate and private key (mode 600) |
| `catalogue.json` | this device's copy of the catalogue |
| `manifest.json` | this device's copy of the manifest |
| `phones.pem`, `phones.key` | the certificate phones install and its key (mode 600), on a computer that serves phones |
| `browser.pem` | the phone door's certificate, signed with `phones.key` at each start for this computer's private addresses |
| `removed.json` | when this device first saw each removed model removed, so the day before their files go runs on across restarts |
| `invitation.json` | the port the phone door uses while an invitation is open |
| `invitation.lock` | exclusive access to invitations across Studio and the terminal |
| `speed.json` | the pace of this device's last answers of each model, so its measured speed outlasts a restart |
| `rekey.json` | the new network key still to hand over, while a revocation without a server runs, so `revoke --finish` can end one that stopped (mode 600) |
| `settings.toml` | the settings above |
| `models/` | the model files, each named by its sha256, so two models share a file only when they are the same weights, with a `.sha256` mark once checked; the files of a model this device saw removed a day ago are deleted, and no other file here is touched |
| `logs/` | one llama-server log per model, for its last start and the one before (`.log.1`); `agent.log` with `start --log` |

## Protocol

**Gateway**, plain HTTP on `127.0.0.1:8471`:

| Request | Answer |
|---|---|
| `GET /v1/models` | the models some device can serve now |
| `POST /v1/...` | the request answered by this device or a free device holding the model; the path after `/v1/` is lowercase words, digits, `_` and `-` between slashes |
| `GET /network` | the devices, the plan and the models without room, the requests since the device started, and whether the network got a new key without this device, as `status` shows them |
| `POST /plan` | a catalogue: the plan the devices would make with it beside the one they make now, and the models each holds ready, for `add --plan` and `remove --plan`; nothing changes |

**Door**, TLS with both sides' certificates, on port 8470. It answers only computers the manifest admits, with the
certificate they declared; any other device, phones included, gets 403 `not_admitted`.

| Request | Who serves it | Answer |
|---|---|---|
| `GET /state` | every device | its id, name, kind, version and protocol, the version of its llama-server and the options of a catalogue it knows, accelerator, budgets, models ready, whether it downloads and lends now, the requests it answers now, the model it downloads now with the bytes already there, the models whose download failed, its measured speed and each model's pace |
| `POST /v1/...` | every device | a request for a model it holds; 503 `busy` while it does not lend or has no memory for it, 503 `full` when every slot of the model's llama-server is taken and the request carries `X-Gramscii-Network-Queue: no`, 503 `failed` when llama-server could not load it, and the asking device tries the next one; a request without that header waits in the queue of a full llama-server |
| `GET /catalogue` | devices without a server | its copy of the catalogue, for merging |
| `GET /manifest` | devices without a server | its copy of the manifest, for merging |
| `POST /rekey` | devices without a server | a new network key from the device that revoked another: installed if the current network key endorsed it, its certificate is for this device's own key and the new manifest admits this device |
| `POST /register` | the server | takes a member's state, checked as any state; answers with the devices, the plan, the catalogue and the manifest |
| `GET /files/<sha256>` | every device | a model file: the server fetches missing files for its members and returns 503 if it cannot supply a file; another device gives only the files it holds, while it lends |

**Phone door**, HTTPS on port 8472, on computers that can invite, with a certificate signed by `phones.key`.
Every `/phone/` request but `/phone/challenge` and `/phone/session` carries `Authorization: Bearer <token>`; without a
valid one it gets 401.

| Request | Answer |
|---|---|
| `GET /` and the app's files | the web app |
| `POST /pair/commit`, `POST /pair/reveal` | pairing through the open invitation, with 409 `closed` or `in_use` and 403 `refused` |
| `GET /phone/challenge` | a challenge, valid once for 60 seconds, signed by the computer, which keeps none |
| `POST /phone/session` | `{device, challenge, signature}`, the signature ECDSA P-256 SHA-256 in DER and base64: a token for 12 hours |
| `POST /phone/report` | what the phone could hold |
| `GET /phone/network` | the gateway's `/network`, with the phones online |
| `GET /phone/v1/models`, `POST /phone/v1/...` | the gateway, for the phone; this computer answers a request itself only while it lends |

**Certificate page**, plain HTTP on port 8473: `GET /` explains the steps and shows the fingerprint,
`GET /gramscii-network.crt` is the certificate for phones, `phones.pem`.

**How catalogue copies merge.** Without a server, each catalogue entry carries the moment it was added or removed.
Copies merge entry by entry and the latest change wins, so every device ends with the same catalogue whatever the
order of the exchanges.

## Not in this release

- **Models on phones.** A phone uses the network's models and reports what it could hold, but runs none.
- **Models split over several files.**
- **Running a node on Windows.** The desktop launchers target Apple Silicon and Linux.
- **A file counted once for every model that needs it.** Two models that share a file, as a model and the one
  that drafts with it, share it on the disk, but the plan counts it for each.
- **Prompts kept across a model's restart.** A model that leaves memory after 5 idle minutes loses the prompts its
  llama-server held.
- **Networks of several segments without a server.** Announcements reach only the local segment; `join --address`
  pairs across segments, and a server lets the devices find each other.

## Development

```bash
uv run pytest -q
GRAMSCII_REAL_GGUF=<a small GGUF> uv run pytest -q -m real   # against the real llama-server
uvx ruff check src tests
web/build.sh            # the phone app, into src/gramscii_network/web
cd web && cargo test    # the phone's pairing, against the values the computer's tests hold, and its signatures
```

The phone app needs Rust with the `wasm32-unknown-unknown` target, and `wasm-bindgen-cli` at the version
`web/Cargo.lock` names (`cargo install wasm-bindgen-cli --version <it> --locked`). A package refuses to build
without the app.

The tests start real agents on loopback with a stand-in for llama-server and a stand-in for Hugging Face serving tiny
files with real sha256 digests. They cover:

- routing and TLS, a device's address reached first, and a device asked at its next address when one does not
  answer;
- the refusal of anyone outside the network, and of a device the manifest does not declare;
- pairing, including a swapped key and a name that could write to the owner's terminal;
- catalogue and manifest merging;
- revoking a device, with a server and without one, where the new key reaches only the devices that answer;
- the server's registration and file mirror, a member that downloads through the server's address it reaches, and a
  server sharing one transfer between concurrent members and reporting a failed transfer to them;
- phones: pairing through the phone door, sessions and their refusals, challenges the computer keeps none of,
  revocation, reports and the gateway, served by their computer only while it lends, the refusal at the door between
  computers, a certificate for phones that a site on the internet cannot use, and a phone door's certificate that a
  VPN's or a public address does not spoil;
- phone setup with a misleading Host header, missing certificates, changing addresses, two QR codes,
  an invitation opened only after confirmation, rejection of computers, competing invitations, a cancelled
  decision, a busy or closed invitation, phone labels and distinct instructions for connection failures;
- memory: one start at a time, a model still loading counted as in use, the owner's graphics card memory left;
- the gateway passing a request on when a device has no memory, cannot load the model, declines or has every slot
  taken, queuing it in the first copy when none has a slot free, sending a conversation back to the device that
  answered it, waiting a while for a busy device and not for a model no device can load, refusing the pages of other
  sites, and every door reaching only `/v1/` of llama-server;
- the version and options of llama-server read at the start, its slots read once a model is loaded, and
  `--cache-ram 0` given only to a llama-server that knows it;
- speculative decoding of any kind of llama.cpp's shape admitted in the catalogue and nothing of another shape, a
  draft model admitted only with a draft kind, the kinds read from a help that lists them as `a,b` or `[a|b]`, and a
  model whose options or kinds a device's llama-server does not know neither placed on that device nor loaded there;
- a draft model's file pinned, downloaded from the hub or the server, counted on the disk and in memory, deleted
  with its model, given to llama-server by the device's own path, and a model served only with its draft model's
  file here;
- an answer naming the model as the catalogue does, not by the path of its file on the device that answered;
- the gateway's wait: for devices whose owner keeps them busy and not for those that never lend, asking again less
  and less often, and bounded even when a device says it is full to a request that may queue;
- a conversation its app names, by `prompt_cache_key` or `X-Session-Affinity`, sent back to the device that answered
  it whatever its messages;
- the requests and tokens counted by the device that answered and by the one that asked, the tokens read from whole
  and streamed answers of each API, from llama-server's timings when an answer gives no usage, a count cut between
  two pieces included, and the requests that went to another copy, waited or were refused;
- `add --plan` and `remove --plan`, which show the plan's change and change nothing, and the settings `connect`
  prints for each agent;
- a request that ends after its llama-server died, which leaves the new one busy;
- the states devices give of themselves, refused when of another protocol or malformed, by the plan, the server
  and its members, and answers that are not JSON, a catalogue or a manifest that is not a list, entries of another
  shape;
- the memory a context takes, read from the GGUF header, and two models whose files have the same name;
- a device that does not download, given only the models it has;
- the owner's load without the device's own models, and how busy the accelerator is;
- disk read as it is now, interrupted downloads that go on, a download whose source sends too much, a device away
  for a while;
- model files: only those this program wrote deleted, a day after the device sees their model removed whatever date the
  removal carries, across a restart and a sleep, and kept while a download, a llama-server or a model with the same
  weights holds them; for the device's share, those of removed models deleted first, then the largest, a ready one only
  when a device that lends holds it too, and a download without room waiting;
- a view of the server of another shape, left aside by its member;
- refusals logged once an hour and a bounded number of times for each device, the rest counted, lines cut;
- a device whose work fails stops and says why;
- the plan;
- slots: each started with the whole context of its entry in a cache of its own, the model's memory counting every
  one, and the slots of an entry a number from 1 to 64 given once;
- a model larger than the memory a device gives models neither ready there nor waited for, a model that could not load
  not started again for a while, the memory the owner's programs take now left to them, idle models making room, and
  a llama-server being stopped still counting its memory;
- a download only once the device's share stayed the same, and stopped when its model leaves the share;
- a request whose llama-server dies before answering passed to another copy, and a failure of the gateway answered in
  JSON;
- a lender that could not be reached asked after the others for a while;
- a model file downloaded from a device of the network that holds it before the hub, and a device that sends a wrong
  file causing an observable failure with no switch to the hub, including digest checks on complete partial files;
- lending stopped above 70% and taken up again only below 50%, and the files of removed models counted as room;
- a revocation without a server that stopped halfway, finished;
- members that still reach each other while the server does not answer, and a member keeping the server's new address;
- bodies of another shape at the phone door and at an invitation refused without failing, a report the web app could
  not read refused, one session for each phone, and the web app's Content-Security-Policy;
- Linux service installation reloading the unit, enabling it and restarting the service;
- setup checking a running gateway, guiding catalogue owners but not guests, and refusing a stale version, a
  different device or network, a wrong protocol and incomplete replies even when a peer matches;
- settings that cannot be read, `server`, `service install` and `remove`, `add --slots` and a context beyond what the
  model was trained for, and `connect` warning of a context too small for coding agents;
- a model every device starts keeping at once fetched from the hub by its seed alone, and the others waiting through a failed or
  paused seed until the plan changes, with progress reported for each transfer;
- llama-servers left by an agent that died stopped when the next one starts, the folder of the models reached through
  a link included, and those of another device or of a running agent left alone;
- a streamed answer cut off midway ending with an error the app sees;
- a device that sees its network announced under a key it was not given saying so, and a revoked device not listed as
  unreachable;
- speed: the pace read from llama-server's timings, a device's figure kept across restarts and made of the middle of
  its answers, a new model given to the fastest device that fits it without leaving another without a home, and the
  gateway using measured rates for the requested model only, with invalid measurement files reported by path;
- a large model getting the only workstation it fits despite a ready small copy there, and a model that requires
  a particular option getting the only device that supports it within disk and download limits;
- guests: using and lending models without the network's key, through a new key, and neither inviting nor revoking;
  `ask_only` keeping a device's requests among the devices it names;
- devices that share a name told apart by their ids;
- what a device says of itself never widening where requests go: `ask_only` matched against the manifest's names, a
  device that says it is fast never asked before the asking one, announcements alone not telling a device it was
  left out and a guest's catalogue not taken;
- a computer asking to join told to the owner once, only by a device that can let it in, and in `status`; a name
  that could write to a terminal left aside; notifications bounded, their text never inside the script that shows
  them;
- llama-server's build chosen for each system, CUDA's with its runtime, installed only when it matches its digest and
  only within its folder, and named by its path in the settings only where the PATH does not lead to it.

Asking to join and `admit` were tried with the real CLI and multicast DNS on one Mac: the knock seen by the running
agent and in `status`, the invitation found and taken by the knocking computer alone, the same digits on both sides.

`tests/test_real.py` runs against the real llama-server and a real GGUF file, which the stand-in cannot replace: every
slot answered at once with its whole context, a model larger than the budget never started, a real llama-server left
by an agent that died stopped, and an answer measured and, cut off midway, ending with an error. Two agents also
agree on a seed, route a chat and transfer the model over TLS. Allow disk space for a full copy. It runs only with
`GRAMSCII_REAL_GGUF` set, and before every release.

`tests/test_studio.py` checks the browser origin, single-use secret and shutdown, pause and resume with the
running agent, model selection under name restrictions, confirmation before editing the catalogue, explicit
consent and a guest comparing real digits before accepting or declining an invitation.

Build the desktop archives on an Apple Silicon Mac with `desktop/build.sh dist` after `uv build`.
Under `desktop/`, `main.swift` owns the macOS window, menu and child process, `Localizable.strings` holds
its text and `Gramscii-Network.sh` opens the Linux browser session. Both use the packaged `install.sh`.

The code, one file for each job, under `src/gramscii_network/`:

| File | Job |
|---|---|
| `cli/` | the commands: `network.py` for the network and its devices, `models.py` for the models, `agents.py` for the settings `connect` prints, `service.py` for running as a service, `setup.py` for what the installer runs |
| `studio/__init__.py` | the private window session and its lifetime |
| `studio/workspace.py` | hardware, checks, placement, pairing decisions and streamed chat |
| `studio/index.html`, `studio/studio.css`, `studio/studio.js` | the local interface, network map and interactions |
| `studio/en.json`, `studio/settings.json` | interface text, refresh interval and starter model |
| `agent.py` | the program every device runs: its state, the rounds that read the network, when it downloads |
| `keeping.py` | the model files a device keeps: downloads, the server's copies for members, what it deletes and when |
| `door.py` | the peer door, and which devices it answers |
| `serving.py` | the gateway and lending: which device answers a request for a model |
| `ledger.py` | the counts of what the gateway and the door did since the device started: requests, tokens, waits |
| `reports.py` | log lines for refusals that may repeat: each once an hour, a bounded number of each kind for each device, the rest counted; and the refusal in JSON of a request that could not be handled |
| `peers.py` | requests to other devices, the checks on the state each gives, and the new key when a device is revoked without a server |
| `manifest.py` | the manifest: entries, signatures, merging, revocation, a new key |
| `identity.py` | the network's key, this device's certificate and settings |
| `pairing.py` | pairing with six digits |
| `cli/phone.en.json` | the phone command's instructions |
| `phone_setup.html`, `phone_setup.css` | the certificate guide and the link to the HTTPS app |
| `phones.py` | the phone door: the web app, pairing for phones, sessions, reports, the certificate page |
| `discovery.py` | announcements on the local network, and computers asking to join |
| `desktop.py` | notifications on the owner's screen, a bounded number an hour |
| `llama.py` | llama-server found, or installed from Homebrew or llama.cpp's releases, checked by its digest |
| `catalogue.py` | the catalogue, and the checks on entries other devices share |
| `hub.py` | finding models on Hugging Face and pinning them |
| `gguf.py` | the memory a model's context takes, read from its file's header |
| `placement.py` | the plan: which device holds which model, and each model's seed |
| `speed.py` | how fast this device answers, measured from its answers and kept across restarts |
| `hardware.py` | the memory, disk and accelerator of this device |
| `backend.py` | the model files and the llama-server processes that serve them |

The phone app, under `web/src/`:

| File | Job |
|---|---|
| `labels.rs` | reads the interface text bundled from `web/en.json` |
| `pairing.rs` | pairing, the same as `pairing.py` |
| `phone.rs` | the phone's own key, kept by the browser, and its signature turned into the DER the phone door verifies |
| `door.rs` | requests to the phone door, sessions, answers read as they stream |
| `capacity.rs` | what the phone could hold, measured in the browser |
| `views/` | the screens: pairing, the network, the conversation with a model |

Beside them, `web/index.html` and `web/style.css` present the startup steps, `web/main.js` starts the app and `web/key.js` holds the phone's key in WebCrypto and IndexedDB.

## License

[MIT](LICENSE), © 2026 Gramscii.
