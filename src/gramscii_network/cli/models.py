"""The commands about the network's models: search, add, remove, models and download."""

import sys

from aiohttp import ClientSession

from .. import catalogue, hub, identity, keeping
from ..backend import Downloading, Files
from ..placement import plan
from .network import gb, here, running


def _editable(root) -> None:
    if (root / "identity.json").exists() and identity.load(root).role == "member":
        raise SystemExit("This network has a server: change its catalogue on the server.")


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
    async with ClientSession() as session:
        model = await hub.resolve(session, args.repository, args.file, args.name, args.context, tuple(args.arg))
    current = catalogue.load(root)
    if current.get(model.name):
        raise SystemExit(f"The catalogue already has {model.name!r}: remove it first or choose another --name.")
    catalogue.save(root, current.put(model))
    print(
        f"Added {model.name}: {model.file}, {gb(model.bytes)}, about {gb(model.memory)} of memory when loaded,"
        f" pinned to {model.url.split('/resolve/')[1].split('/')[0][:12]} and sha256 {model.sha256[:12]}."
    )


def remove(args) -> None:
    root = identity.home()
    _editable(root)
    catalogue.save(root, catalogue.load(root).remove(args.name))
    print(
        f"Removed {args.name} from the catalogue; a day later each device that holds its file deletes it,"
        " unless it was added back."
    )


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
            if model.memory <= own.memory and model.bytes <= own.disk + files.held((model,))
            else "too large for this device"
        )
        where = f", held by {', '.join(holders[model.name])}" if model.name in holders else ""
        downloaded = ", downloaded here" if files.ready(model) else ""
        print(f"  {model.name}: {gb(model.bytes)} file, {gb(model.memory)} loaded, {fits}{downloaded}{where}")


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
            if files.ready(model):
                print(f"{model.name}: already here")
                continue

            def progress(done: int, total: int, name=model.name) -> None:
                sys.stdout.write(f"\r{name}: {100 * done // total}% of {gb(total)}")
                sys.stdout.flush()

            places = keeping.sources(me, model, me.context(server=False)) if me else [(model.url, {})]
            try:
                if await keeping.fetch(files, model, session, places, progress):
                    print(f"\r{model.name}: ready, sha256 checked")
                else:
                    print(f"{model.name}: no address of the server answers")
            except Downloading:
                print(f"{model.name}: another process on this device is downloading it")
    if not chosen:
        print("Nothing to download: the catalogue is empty or gives this device no model.")
