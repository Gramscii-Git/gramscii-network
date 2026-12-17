"""The commands about the network and its devices: create, invite, join, devices, revoke, start and status."""

import asyncio
import datetime
import fcntl
import json
import logging
import logging.handlers
import secrets
import sys
import time
import urllib.error
import urllib.request
from contextlib import AsyncExitStack
from pathlib import Path
from string import Formatter

import segno
from aiohttp import ClientSession, web
from zeroconf import IPVersion

from .. import agent, catalogue, hardware, identity, manifest, pairing, peers, phones
from ..backend import Files, required
from ..discovery import KNOCK, SERVICE, Announcer, Knock, Seen, addresses, browse, knocker
from ..placement import Device, plan

GB = 1e9


def gb(value: int) -> str:
    return f"{value / GB:.1f} GB"


def gateway_port(root) -> int:
    return identity.settings(root).gateway_port if (root / "settings.toml").exists() else 8471


def gateway(root, path: str, sent=None):
    """What the running agent's gateway answers at `path`, `sent` posted as JSON when given; None when the agent is
    not running on this device."""
    data = None if sent is None else json.dumps(sent).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{gateway_port(root)}{path}", data, {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError):
        return None


def running(root) -> dict | None:
    """The running agent's view of the network, or None when the agent is not running on this device."""
    return gateway(root, "/network")


def here(root) -> tuple[hardware.Hardware, Device, Files]:
    files = Files(root / "models")
    machine = hardware.detect()
    settings = identity.settings(root) if (root / "settings.toml").exists() else None
    max_memory = settings.max_memory if settings else None
    held = files.held(catalogue.load(root).models)
    disk = hardware.disk_budget(hardware.disk_free(files.root), held)
    options = catalogue.known(required(settings.llama_server if settings else "llama-server")[1])
    own = Device("this", machine.accelerator, hardware.memory_budget(machine, max_memory), disk, options=options)
    return machine, own, files


def _when(moment: str) -> str:
    """A manifest's UTC moment in this device's local time."""
    utc = datetime.datetime.strptime(moment, manifest.MOMENT).replace(tzinfo=datetime.UTC)
    return utc.astimezone().strftime("%d %b %Y %H:%M")


def settled(me: identity.Identity) -> manifest.Manifest:
    """This device's manifest, refused when it does not admit this device."""
    try:
        return manifest.own(me)
    except ValueError as refusal:
        raise SystemExit(f"{str(refusal).capitalize()}.") from None


def create(args) -> None:
    root = identity.home()
    me = manifest.create(root, args.name, args.server, hardware.machine_name())
    kind = "with this device as its server" if args.server else "without a server"
    print(f"Network {me.network!r} created on this device, {kind} ({me.root}).")
    print(
        "Choose its models with `gramscii-network search` and `gramscii-network add`, start it with"
        " `gramscii-network start`, and add a device with `gramscii-network invite` here and"
        " `gramscii-network join` there."
    )


def _keyless(me: identity.Identity, what: str) -> SystemExit:
    """Why a device without the network's key cannot do `what`."""
    if me.role == "member":
        return SystemExit(f"In a network with a server, {what} on the server.")
    return SystemExit(f"This computer is a guest of the network, without its key: {what} on a computer that holds it.")


# What a device that joins can do and see, said before its owner is asked to let it in.
WITHOUT_SERVER = (
    "Without a server, a computer that joins holds the network's key: it can admit and revoke devices, and anyone who"
    " takes it over takes the network over too. Invite it with --guest to let it use and lend models without the key."
)
ANSWERS = "Every device of the network reads the requests it answers: let in only devices you trust with them."


async def invite(
    guest: bool = False, knock: str | None = None, knocker: str | None = None, *, dialog=None, phone_only: bool = False
) -> None:
    """Opens an invitation for one device: for any that runs `join` within its window, or, given a knock, for the
    computer that knocked, which joins it by itself."""
    root = identity.home()
    me = identity.load(root)
    if not me.invites:
        raise _keyless(me, "new devices are invited")
    if guest and me.role == "server":
        raise SystemExit("With a server only the server holds the network's key: every computer joins as a guest.")
    settled(me)
    settings = identity.settings(root)
    server = (
        {"device": me.device, "addresses": addresses(), "port": settings.peer_port} if me.role == "server" else None
    )

    async def confirm(digits: str, request: dict) -> bool:
        if phone_only and request["kind"] != "phone":
            return False
        if dialog is not None:
            return await dialog.confirm(digits, request["name"], request["kind"], knocker)
        print(f"\nThe {request['kind']} {request['name']!r} asks to join and shows a code.")
        if knocker is not None:
            print(f"Confirm only if the code shows on the screen of {knocker!r}: another computer may have answered.")
        if request["kind"] == "computer" and server is None:
            print("It joins as a guest, without the network's key." if guest else WITHOUT_SERVER)
        print(ANSWERS)
        print(f"This device's code is: {digits}")
        answer = await asyncio.to_thread(input, "Are the two codes the same? [y/N] ")
        return answer.strip().lower() in ("y", "yes")

    invitation = pairing.Invitation(lambda request: manifest.welcome(me, request, server, guest), confirm)
    with (root / "invitation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "An invitation is already open on this computer. Close it before opening another."
            ) from None
        await _offer(me, invitation, phone_only, dialog, knock, knocker)


async def _offer(me, invitation, phone_only, dialog, knock, knocker):
    runner = web.AppRunner(invitation.app(), access_log=None)
    async with AsyncExitStack() as stack:
        await runner.setup()
        stack.push_async_callback(runner.cleanup)
        await web.TCPSite(runner, "127.0.0.1" if phone_only else "0.0.0.0", 0).start()
        port = runner.addresses[0][1]
        if not phone_only:
            properties = {"name": hardware.machine_name(), "network_name": me.network}
            if knock is not None:
                properties["for"] = knock
            announcer = Announcer(pairing.SERVICE, me.device, port, properties, None, lambda device, seen: None)
            stack.push_async_callback(announcer.stop)
            await announcer.start()
        path = me.root / phones.INVITATION
        stack.callback(path.unlink, missing_ok=True)
        identity.store(path, json.dumps({"port": port}).encode(), secret=False)
        if phone_only:
            dialog.emit({"phoneReady": pairing.WINDOW})
        elif knock is not None:
            print(f"Letting {knocker!r} into {me.network!r}: it takes the invitation by itself and shows a code...")
        else:
            here = (addresses() or ["<this address>"])[0]
            print(
                f"Invitation to {me.network!r} open for {pairing.WINDOW // 60} minutes: run `gramscii-network join` on"
                " the new computer. Where devices cannot find each other, run"
                f" `gramscii-network join --address {here}:{port}`. For phones, run `gramscii-network phone` here."
            )
        try:
            paired = await asyncio.wait_for(invitation.done, pairing.WINDOW)
        except TimeoutError:
            if dialog is not None:
                raise ValueError("Invitation expired. No device joined.") from None
            print("The invitation expired: no device was added.")
            return
        if dialog is not None and not paired:
            raise ValueError("Pairing declined. No device joined.")
        print("Device paired." if paired else "Pairing refused: no device was added.")


async def admit(named: str | None, guest: bool = False, *, dialog=None) -> None:
    """Lets in a computer that asks to join, as `setup` or `join` make it ask: an invitation for it alone, which it
    takes by itself, then the same six digits to compare as `invite`."""
    root = identity.home()
    me = identity.load(root)
    if not me.invites:
        raise _keyless(me, "new devices are admitted")
    print("Looking for computers that ask to join...")
    knocks = [(name.removesuffix(f".{KNOCK}"), knocker(info.properties)) for name, info in await browse(KNOCK, 4)]
    knocks = [(knock, name) for knock, name in knocks if name is not None]
    if named is not None:
        knocks = [(knock, name) for knock, name in knocks if name == named]
    if not knocks:
        raise SystemExit(
            ("No computer named " + repr(named) if named else "No computer")
            + " asks to join: run `gramscii-network setup` there, or `gramscii-network invite` here and"
            " `gramscii-network join` there."
        )
    choice = 0
    if len(knocks) > 1:
        if dialog is not None:
            raise ValueError("More than one device has this name. Open a separate invitation and compare codes.")
        for number, (_, name) in enumerate(knocks, 1):
            print(f"  {number}. {name}")
        answer = (await asyncio.to_thread(input, "Which one? ")).strip()
        if not answer.isdigit() or not 1 <= int(answer) <= len(knocks):
            raise SystemExit(f"Choose one of the numbers from 1 to {len(knocks)}: no device was added.")
        choice = int(answer) - 1
    knock, name = knocks[choice]
    await invite(guest, knock, name, dialog=dialog)


KNOCKING = 1800  # seconds a computer asks to join before it gives up


async def _answered(knock: str) -> tuple[str, int]:
    """Waits for the invitation that answers this computer's knock, KNOCKING seconds at most; its address. It says
    which device and network answered, as they name themselves: the digits, compared on both sides, tell whether it
    is the one its owner meant."""
    deadline = time.monotonic() + KNOCKING
    while time.monotonic() < deadline:
        for _, info in await browse(pairing.SERVICE, 3):
            if info.properties.get(b"for") == knock.encode():
                device = knocker(info.properties) or "?"
                network = knocker({b"name": info.properties.get(b"network_name")}) or "?"
                print(f"Answered by {device!r}, for the network {network!r}.")
                return info.parsed_addresses(IPVersion.V4Only)[0], info.port
    raise SystemExit(f"No device let this computer in within {KNOCKING // 60} minutes: nothing was joined.")


async def join(address: str | None, wait: bool = True, *, dialog=None) -> None:
    root = identity.home()
    if (root / "identity.json").exists():
        raise SystemExit(f"This device already belongs to a network ({root}).")
    name = hardware.machine_name()
    if address:
        host, _, port = address.rpartition(":")
        if not host or not port.isdigit():
            raise SystemExit(f"{address!r} is not an address with its port, such as 192.168.1.20:51234.")
    else:
        print("Looking for an invitation on this network...")
        found = [entry for entry in await browse(pairing.SERVICE, 5) if b"for" not in entry[1].properties]
        if not found and not wait:
            raise SystemExit(
                "No invitation found: run `gramscii-network invite` on a device of the network, or pass"
                " the address it prints with --address."
            )
        if not found:
            knock = secrets.token_hex(8)
            asking = Knock(knock, name)
            await asking.start()
            print(
                f"No invitation open: {name!r} now asks to join. On a computer of the network, run"
                " `gramscii-network admit`, which a notification there recalls; this waits for it up to"
                f" {KNOCKING // 60} minutes. Where the wifi lets no announcement through, run"
                " `gramscii-network invite` there and `gramscii-network join --address` here."
            )
            try:
                host, port = await _answered(knock)
            finally:
                await asking.stop()
            found = []
        for number, (_, info) in enumerate(found, 1):
            properties = {key.decode(): (value or b"").decode() for key, value in info.properties.items()}
            print(f"  {number}. {properties.get('network_name', '?')} on {properties.get('name', '?')}")
        choice = 0
        if len(found) > 1 and dialog is not None:
            choice = await dialog.choose(
                [knocker({b"name": item.properties.get(b"network_name")}) for _, item in found]
            )
        elif len(found) > 1:
            answer = (await asyncio.to_thread(input, "Which one? ")).strip()
            if not answer.isdigit() or not 1 <= int(answer) <= len(found):
                raise SystemExit(f"Choose one of the numbers from 1 to {len(found)}: nothing was joined.")
            choice = int(answer) - 1
        if found:
            info = found[choice][1]
            host, port = info.parsed_addresses(IPVersion.V4Only)[0], info.port
    key, public = identity.device_key()
    request = {"key": public, "name": name, "kind": "computer"}
    shown: list[str] = []

    def show(digits: str) -> None:
        shown.append(digits)
        if dialog is not None:
            dialog.display(digits)
            return
        print(f"\nCode: {digits}\nCheck that the other device shows the same code and confirm there.")

    bundle = await pairing.join(f"http://{host}:{port}", request, show)
    # Both sides compare: anyone on the wifi can open an invitation, and one answering this computer's knock, under a
    # network's name it chose, would take this computer into its own network otherwise.
    if dialog is not None:
        accepted = await dialog.confirm(shown[-1], bundle["network"], "network", None)
    else:
        answer = await asyncio.to_thread(input, f"Did the device letting this one in show the code {shown[-1]}? [y/N] ")
        accepted = answer.strip().lower() in ("y", "yes")
    if not accepted:
        raise SystemExit("Not joined: this computer is in no network. Join again, comparing the codes.")
    me = identity.join(root, bundle, key)
    manifest.receive(root, bundle["manifest"])
    kind = "with a server" if me.role == "member" else "without a server"
    print(f"This device is now in {me.network!r}, {kind}. Start it with `gramscii-network start`.")
    if me.role == "mesh":
        print(
            "It holds the network's key: it can invite and revoke devices, so keep it safe."
            if me.invites
            else "It is a guest, without the network's key: it uses and lends models, and cannot invite or revoke."
        )
    print(ANSWERS)


def server(args) -> None:
    """On a member: where the network's server is, for when its addresses changed where announcements do not reach.
    A host name keeps working when the address behind it changes."""
    root = identity.home()
    me = identity.load(root)
    if me.role != "member":
        raise SystemExit("Only a member of a network with a server is told where the server is.")
    if args.port is not None:
        me.server["port"] = args.port
    identity.remember_server(me, args.addresses)
    print(
        f"This device reaches the server at {', '.join(args.addresses)}, port {me.server['port']}:"
        " restart it (`gramscii-network start`) if it is running."
    )


def _phone_labels() -> dict[str, str]:
    labels = json.loads(Path(__file__).with_name("phone.en.json").read_text())
    fields = {
        "start": set(),
        "unavailable": set(),
        "intro": {"network", "fingerprint"},
        "link": {"setup", "app"},
        "invite": set(),
    }
    if not isinstance(labels, dict) or labels.keys() != fields.keys():
        raise ValueError("Invalid phone command labels")
    for key, expected in fields.items():
        text = labels[key]
        if (
            not isinstance(text, str)
            or not text.strip()
            or {name for _, name, _, _ in Formatter().parse(text) if name is not None} != expected
        ):
            raise ValueError(f"Invalid phone command label {key}")
    return labels


def phone(args) -> None:
    root = identity.home()
    me = identity.load(root)
    if not me.invites:
        raise _keyless(me, "phones join through a computer that holds the network's key: run this")
    labels = _phone_labels()
    if not all((root / file).is_file() for file in ("phones.pem", "browser.pem")):
        raise SystemExit(labels["start"])
    links = phones.setup_links(root, identity.settings(root))
    if not links:
        raise SystemExit(labels["unavailable"])
    print(labels["intro"].format(network=me.network, fingerprint=phones.fingerprint(root)))
    for link in links:
        print(labels["link"].format(**link))
        if sys.stdout.isatty():
            segno.make_qr(link["setup"]).terminal(compact=True)
    print(labels["invite"])


def devices(args) -> None:
    root = identity.home()
    me = identity.load(root)
    held = manifest.load(root)
    network = running(root)
    online = {device["device"] for device in [*network["devices"], *network["phones"]]} if network else set()
    revoked = len(held.entries) - len(held.admitted)
    print(f"Network {me.network!r}: {len(held.admitted)} devices admitted, {revoked} revoked")
    for entry in held.entries:
        notes = ["this device" if entry.device == me.device else ""]
        if entry.revoked is None:
            notes.append("online" if entry.device in online else "")
            when = f"admitted {_when(entry.admitted)}"
        else:
            when = f"revoked {_when(entry.revoked)}"
        extra = "".join(f", {note}" for note in notes if note)
        print(f"  {entry.name} [{entry.device}], {entry.kind}, {when}{extra}")


async def _around(me: identity.Identity, leaving: str | None = None) -> dict[str, Seen]:
    """The devices of this network that announce themselves on the local network now, this one and `leaving` left
    out."""
    seen = {}
    for _, info in await browse(SERVICE, 4):
        properties = {key.decode(): (value or b"").decode() for key, value in info.properties.items()}
        if properties.get("network") == me.network_id and properties.get("device") not in (me.device, leaving):
            device = properties["device"]
            seen[device] = Seen(device, tuple(info.parsed_addresses(IPVersion.V4Only)), info.port)
    return seen


async def finish_revocation() -> None:
    """Ends a revocation without a server that stopped halfway: the new network key goes to the devices that were to
    take it and have not yet, then this device installs it."""
    root = identity.home()
    me = identity.load(root)
    if not peers.interrupted(me):
        raise SystemExit("No revocation was interrupted on this device.")
    print("Looking for the devices that were to take the network's new key...")
    seen = await _around(me)
    async with ClientSession() as session:
        took, missed = await peers.hand_over(me, session, seen)
    print(f"The revocation is finished: this device and {len(took)} other(s) hold the network's new key.")
    if missed:
        print("Did not take it, and must pair again: " + ", ".join(missed))


async def revoke(named: str | None, yes: bool, finish: bool = False) -> None:
    if finish:
        await finish_revocation()
        return
    if named is None:
        raise SystemExit("Name the device to revoke, by its id or its name.")
    root = identity.home()
    me = identity.load(root)
    if not me.invites:
        raise _keyless(me, "devices are revoked")
    matches = [entry for entry in settled(me).admitted if named in (entry.device, entry.name)]
    if not matches:
        raise SystemExit(f"The manifest admits no device {named!r}: `gramscii-network devices` lists them.")
    if len(matches) > 1:
        ids = ", ".join(entry.device for entry in matches)
        raise SystemExit(f"Several devices are called {named!r}: name one by its id ({ids}).")
    target = matches[0]
    if target.device == me.device:
        raise SystemExit("A device cannot revoke itself: revoke it from another device of the network.")
    if me.role == "server":
        manifest.revoke(me, target.device)
        print(f"{target.name} [{target.device}] is revoked: the server and its members refuse it from now on.")
        return
    if peers.interrupted(me):
        raise SystemExit("A revocation was interrupted: run `gramscii-network revoke --finish` to end it first.")
    print("Looking for the devices of the network...")
    seen = await _around(me, target.device)
    async with ClientSession() as session:
        answered = await peers.answering(me, session, seen)
        admitted = manifest.load(root).admitted
        names = {entry.device: entry.name for entry in admitted}
        phones = [entry.name for entry in admitted if entry.kind == "phone" and entry.device != target.device]
        left = [
            entry.device
            for entry in admitted
            if entry.kind == "computer" and entry.device not in (*answered, me.device, target.device)
        ]
        print(
            f"Revoking {target.name} [{target.device}]. Without a server every computer holds the network's key, so"
            " the network gets a new one."
        )
        print("  It goes to: " + (", ".join(names[device] for device in answered) or "this computer only"))
        if left:
            print("  Not reachable now, so revoked too, to pair again: " + ", ".join(names[device] for device in left))
        if phones:
            print("  Phones stay: " + ", ".join(phones))
        if not yes:
            answer = await asyncio.to_thread(input, "Go ahead? [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                raise SystemExit("Nothing was revoked.")
        took, _ = await peers.rekey(me, session, {target.device}, answered, seen)
    missed = [names[device] for device in answered if device not in took]
    print(f"{target.name} is revoked and the network has a new key, taken by this device and {len(took)} other(s).")
    if missed:
        print("Did not take it, and must pair again: " + ", ".join(missed))


def start(args) -> None:
    root = identity.home()
    if getattr(args, "log", False):  # as a service: a log of its own, kept to five files of 10 MB
        (root / "logs").mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(root / "logs" / "agent.log", maxBytes=10 << 20, backupCount=4)
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        logging.basicConfig(level=logging.INFO, handlers=[handler])
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    asyncio.run(agent.run(root))


def phone_capacity(report: dict) -> str:
    """What a phone reported it could hold."""
    parts = [
        f"{gb(report['storage'])} of storage" if report.get("storage") is not None else "",
        f"about {report['memory']:g} GB of memory" if report.get("memory") is not None else "",
        f"{gb(report['wasm_memory'])} for a model in the browser" if report.get("wasm_memory") is not None else "",
        f"GPU {report['gpu']}" if report.get("gpu") else "no GPU in the browser",
    ]
    return ", ".join(part for part in parts if part)


def _fetching(fetching: dict, models: tuple[catalogue.Model, ...]) -> list[str]:
    """Each download a device reports, as how far it got."""
    sizes = {model.name: model.size for model in models}
    return [
        f"{name} {done * 100 // sizes[name]}% of {gb(sizes[name])}" if sizes.get(name) else f"{name} {gb(done)}"
        for name, done in fetching.items()
    ]


def _speed(device: dict) -> str:
    """How fast a device answers, as its answers measured it."""
    speed = device.get("speed", 0)
    return f"reads {speed / 1000:.0f} GB/s as measured" if speed else "speed not measured yet"


def status(args) -> None:
    root = identity.home()
    network = running(root)
    if network is None:
        machine, own, _ = here(root)
        models = catalogue.load(root).models
        alone = plan([own], models)
        print("gramscii-network is not running on this device.")
        print(
            f"{machine.name}: {machine.accelerator}, {gb(machine.memory)} of memory, {gb(own.memory)} for"
            f" models, {gb(own.disk)} of disk for their files."
        )
        if not alone.holds["this"] and not alone.homeless:
            print("The catalogue is empty: choose models with `gramscii-network search` and `gramscii-network add`.")
            return
        print("On its own it would keep: " + (", ".join(alone.holds["this"]) or "nothing"))
        unknown = [model.name for model in models if model.name in alone.homeless and not model.options <= own.options]
        if unknown:
            print("Its llama-server does not know the options of: " + ", ".join(unknown))
        if roomless := [name for name in alone.homeless if name not in unknown]:
            print("It has no room for: " + ", ".join(roomless))
        return
    kind = {"mesh": "without a server", "server": "this device is its server", "member": "with a server"}
    print(f"Network {network['network']!r}, {kind[network['role']]}")
    if network.get("left_out"):
        print(
            "The other devices of this network announce a new network key this device was not given: it was revoked,"
            f" or out of reach when another device was. To take part again, move {root} aside and pair it anew with"
            " `gramscii-network join`."
        )
    if network.get("knocking"):
        print(
            "Asking to join: " + ", ".join(network["knocking"]) + ". `gramscii-network admit` lets one in, comparing"
            " six digits with its screen."
        )
    models = catalogue.load(root).models
    for device in network["devices"]:
        lending = "lends" if device["lending"] else "does not lend now"
        unknown = [model.name for model in models if not model.options <= set(device["options"])]
        print(
            f"  {device['name']} [{device['device']}], version {device['version']}, llama-server"
            f" {device['llama']}: {device['accelerator']},"
            f" {gb(device['memory'])} for models, {_speed(device)}, {lending},"
            f" ready: {', '.join(device['ready']) or 'nothing yet'}"
            + (f"; its llama-server does not know the options of: {', '.join(unknown)}" if unknown else "")
            + "".join(f"; downloading {line}" for line in _fetching(device.get("fetching", {}), models))
            + (f"; download failed: {', '.join(device['stalled'])}" if device.get("stalled") else "")
        )
    for device in network["phones"]:
        print(f"  {device['name']} [{device['device']}], phone: {phone_capacity(device)}")
    if network["unreachable"]:
        print("  unreachable: " + ", ".join(network["unreachable"]))
    if network["away"]:
        print("  away, keeping their models in the plan for a while: " + ", ".join(network["away"]))
    print("Plan")
    for entry in network["plan"]:
        print(f"  {entry['name']} [{entry['device']}]: {', '.join(entry['models']) or 'nothing'}")
    if network["homeless"]:
        print("Unassigned in this plan: " + ", ".join(network["homeless"]))
    _requests(network["requests"])


def _accounts(accounts: list[dict]) -> str:
    return "; ".join(
        f"{account['name']} {account['requests']} ({account['read']:,} tokens read, {account['written']:,} written)"
        for account in accounts
    )


def _requests(counts: dict) -> None:
    """What the gateway and the door of this device did since it started."""
    print("Requests since this device started")
    print(f"  of its apps and phones, answered by: {_accounts(counts['answered']) or 'none yet'}")
    print(f"  answered for other devices: {_accounts(counts['lent']) or 'none yet'}")
    print(
        f"  answered by another copy, every slot of the first taken: {counts['elsewhere']}; waited in a full copy:"
        f" {counts['queued']}; waited for busy devices: {counts['waited']}, the longest {counts['longest_wait']} s;"
        f" refused after waiting: {counts['refused_busy']}; refused at once: {counts['refused']}; declined to other"
        f" devices: {counts['declined']}"
    )
