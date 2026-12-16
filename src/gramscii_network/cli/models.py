"""The commands about the network's models: search, add, remove, models and download."""

import itertools
import sys
from dataclasses import asdict

from aiohttp import ClientError, ClientSession

from .. import catalogue, hub, identity, keeping
from ..backend import Downloading, Files
from ..placement import plan
from .network import gateway, gb, here, running


def _editable(root) -> None:
    if not (root / "identity.json").exists():
        return
    me = identity.load(root)
    if me.role == "member":
        raise SystemExit("This network has a server: change its catalogue on the server.")
    if not me.invites:
        raise SystemExit(
            "This computer is a guest of the network, without its key: change the catalogue on a computer that"
            " holds it."
        )


async def search(words: str, limit: int) -> None:
    async with ClientSession() as session:
        found = await hub.search(session, words, limit)
    if not found:
        print("No open GGUF repository matches.")
    for repo, downloads in found:
        print(f"  {repo}  ({downloads:,} downloads)")
    print("Add one with `gramscii-network add <repository>`.")


async def add(args) -> None:
    root = identity.home()
    _editable(root)
    arguments = tuple(part for argument in args.arg for part in argument.split("=", 1))  # llama-server takes no =
    if args.slots is not None:
        if any(flag in catalogue.SLOTS for flag in arguments):
            raise SystemExit("Give the slots once: with --slots, or with --arg=-np, not both.")
        arguments += ("-np", str(args.slots))
    kinds = [
        kind
        for flag, value in itertools.pairwise(arguments)
        if flag == catalogue.SPECULATIVE
        for kind in value.split(",")
    ]
    if args.draft and not any(kind.startswith(catalogue.DRAFTING) for kind in kinds):
        arguments += (catalogue.SPECULATIVE, "draft-simple")  # a draft model that drafts on its own
    async with ClientSession() as session:
        draft = (await hub.weights(session, args.draft, args.draft_file, "--draft-file"))[0] if args.draft else None
        model = await hub.resolve(session, args.repository, args.file, args.name, args.context, arguments, draft)
    current = catalogue.load(root)
    if current.get(model.name):
        raise SystemExit(f"The catalogue already has {model.name!r}: remove it first or choose another --name.")
    if args.plan:
        print(f"With {model.name} ({gb(model.size)} of files, about {gb(model.memory)} of memory when loaded):")
        _preview(root, current.put(model))
        return
    catalogue.save(root, current.put(model))
    print(
        f"Added {model.name}: {model.file}"
        + (f" with the draft model {model.draft.file}" if model.draft else "")
        + f", {gb(model.size)}, {_requests(model)}, about {gb(model.memory)} of memory when loaded,"
        f" pinned to {model.url.split('/resolve/')[1].split('/')[0][:12]} and sha256 {model.sha256[:12]}."
    )


def _requests(model: catalogue.Model) -> str:
    """How many requests a model answers at once, and the context of each."""
    each = f"{model.context:,} tokens of context"
    return each + " for one request at a time" if model.slots == 1 else f"{model.slots} requests at once, {each} each"


def remove(args) -> None:
    root = identity.home()
    _editable(root)
    proposed = catalogue.load(root).remove(args.name)
    if args.plan:
        print(f"Without {args.name}:")
        _preview(root, proposed, args.name)
        return
    catalogue.save(root, proposed)
    print(
        f"Removed {args.name} from the catalogue; a day later each device that holds its file deletes it,"
        " unless it was added back."
    )


def _preview(root, proposed: catalogue.Catalogue, removed: str | None = None) -> None:
    """What the plan would become with `proposed` as the catalogue, by the running agent's devices, or by this device
    alone when the agent does not run. Nothing changes."""
    current = catalogue.load(root)
    answer = gateway(root, "/plan", proposed.export())
    if answer is None:
        _, own, files = here(root)
        answer = {
            "now": asdict(plan([own], current.models)),
            "then": asdict(plan([own], proposed.models)),
            "names": {"this": "This device"},
            "ready": {"this": [model.name for model in current.models if files.complete(model)]},
        }
    sizes = {model.name: model.size for model in (*current.models, *proposed.models)}
    names, ready = answer["names"], answer["ready"]
    now, then = answer["now"]["holds"], answer["then"]["holds"]
    lines = []
    for device in sorted(set(now) | set(then), key=lambda device: names.get(device, device)):
        before, after = now.get(device, []), then.get(device, [])
        kept = [
            name if name in ready.get(device, []) else f"{name}, downloading {gb(sizes[name])}"
            for name in after
            if name not in before
        ]
        dropped = [name for name in before if name not in after and name != removed]
        said = [f"would keep {'; '.join(kept)}"] if kept else []
        said += (
            [f"would no longer keep {', '.join(dropped)}, whose files stay until its disk is needed"] if dropped else []
        )
        if said:
            lines.append(f"  {names.get(device, device)} {' and '.join(said)}.")
    homeless = [name for name in answer["then"]["homeless"] if name not in answer["now"]["homeless"]]
    if homeless:
        lines.append(f"  The plan leaves unassigned {', '.join(homeless)}.")
    if removed:
        holders = sorted(names.get(device, device) for device, held in ready.items() if removed in held)
        if holders:
            lines.append(f"  {', '.join(holders)} would delete the file of {removed} a day after seeing it removed.")
    print("\n".join(lines) or "  The plan would stay as it is.")
    print("Nothing was changed.")


def list_models(args) -> None:
    root = identity.home()
    entries = catalogue.load(root).models
    if not entries:
        print("The catalogue is empty: choose models with `gramscii-network search` and `gramscii-network add`.")
        return
    _, own, files = here(root)
    network = running(root)
    holders: dict[str, list[str]] = {}
    for device in network["devices"] if network else []:
        for name in device["ready"]:
            holders.setdefault(name, []).append(device["name"])
    for model in entries:
        fits = (
            "fits here"
            if model.memory <= own.memory and model.size <= own.disk + files.held((model,))
            else "too large for this device"
        )
        where = f", held by {', '.join(holders[model.name])}" if model.name in holders else ""
        downloaded = ", downloaded here" if files.complete(model) else ""
        draft = f" with the draft model {model.draft.file}" if model.draft else ""
        print(
            f"  {model.name}{draft}: {gb(model.size)} of files, {_requests(model)}, {gb(model.memory)} loaded,"
            f" {fits}{downloaded}{where}"
        )


async def download(names: list[str]) -> None:
    root = identity.home()
    entries = catalogue.load(root)
    if names:
        chosen = [entries.get(name) for name in names]
        if None in chosen:
            unknown = [name for name, model in zip(names, chosen, strict=True) if model is None]
            raise SystemExit(f"The catalogue has no model {', '.join(unknown)}.")
    else:
        network = running(root)
        me = identity.load(root) if (root / "identity.json").exists() else None
        if network and me:
            share = next((entry["models"] for entry in network["plan"] if entry["device"] == me.device), [])
        else:
            share = plan([here(root)[1]], entries.models).holds["this"]
        chosen = [entries.get(name) for name in share]
    files = Files(root / "models")
    me = identity.load(root) if (root / "identity.json").exists() else None
    async with ClientSession() as session:
        for model in chosen:
            if files.complete(model):
                print(f"{model.name}: already here")
                continue
            for weights in model.files:
                name = model.name if weights == model.weights else f"{model.name}'s draft model"

                def progress(done: int, total: int, name=name) -> None:
                    sys.stdout.write(f"\r{name}: {100 * done // total}% of {gb(total)}")
                    sys.stdout.flush()

                places = keeping.sources(me, weights, me.context(server=False) if me else None)
                try:
                    await keeping.fetch(files, weights, session, places, progress)
                except Downloading:
                    raise SystemExit(f"{name}: another process on this device is downloading it") from None
                except (ClientError, OSError, ValueError) as error:
                    raise SystemExit(f"{name}: download failed: {error}") from None
                print(f"\r{name}: ready, sha256 checked")
    if not chosen:
        print("Nothing to download: the catalogue is empty or gives this device no model.")
