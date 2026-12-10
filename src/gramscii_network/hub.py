"""Finding open models on Hugging Face, and turning a repository into a catalogue entry pinned to its current revision
and the file's sha256."""

from aiohttp import ClientSession

from .catalogue import Model, now

HUB = "https://huggingface.co"


async def _json(session: ClientSession, url: str):
    async with session.get(url) as response:
        if response.status in (401, 404):
            raise SystemExit(f"Hugging Face has no public repository at {url.split('/api/models/')[1]}.")
        response.raise_for_status()
        return await response.json()


async def resolve(
    session: ClientSession, repo: str, file: str | None, name: str | None, context: int, flags: tuple[str, ...]
) -> Model:
    info = await _json(session, f"{HUB}/api/models/{repo}")
    if info.get("gated"):
        raise SystemExit(f"{repo} asks every user to accept its terms first: the network downloads only open models.")
    revision = info["sha"]
    tree = await _json(session, f"{HUB}/api/models/{repo}/tree/{revision}?recursive=true")
    files = {item["path"]: item for item in tree if item["path"].endswith(".gguf") and item.get("lfs")}
    if file is None:
        if len(files) != 1:
            listing = "\n".join(f"  {path} ({files[path]['lfs']['size'] / 1e9:.1f} GB)" for path in sorted(files))
            raise SystemExit(f"{repo} has {len(files)} GGUF files: choose one with --file.\n{listing}")
        file = next(iter(files))
    if file not in files:
        raise SystemExit(f"{repo} has no GGUF file {file!r} at revision {revision}.")
    if "-of-0" in file:
        raise SystemExit("Models split over several files are not supported yet: choose a single-file GGUF.")
    lfs = files[file]["lfs"]
    stem = file.rsplit("/", 1)[-1].removesuffix(".gguf")
    return Model(
        name or stem.lower(),
        f"{HUB}/{repo}/resolve/{revision}/{file}",
        lfs["oid"],
        int(lfs["size"]),
        context,
        flags,
        now(),
    )


async def search(session: ClientSession, words: str, limit: int) -> list[tuple[str, int]]:
    """Open GGUF repositories whose name matches `words`, most downloaded first, with their downloads."""
    query = {"search": words, "filter": "gguf", "sort": "downloads", "limit": str(limit * 2)}
    async with session.get(f"{HUB}/api/models", params=query) as response:
        response.raise_for_status()
        found = await response.json()
    return [(item["id"], item.get("downloads", 0)) for item in found if not item.get("gated")][:limit]
