"""Finding open models on Hugging Face, and turning a repository into a catalogue entry pinned to its current revision
and the file's sha256, with the memory its context takes read from the file's header."""

from aiohttp import ClientSession

from . import catalogue, gguf
from .catalogue import Model, Weights, now

DEFAULT_CONTEXT = 8192  # tokens of context of each request, when `add` is not told
HEADER = 1 << 20  # the first bytes of a GGUF file read for its header, four times more while the header goes on
LONGEST = 256 << 20  # a header longer than this is not read


async def _json(session: ClientSession, url: str):
    async with session.get(url) as response:
        if response.status in (401, 404):
            raise SystemExit(f"Hugging Face has no public repository at {url.split('/api/models/')[1]}.")
        response.raise_for_status()
        return await response.json()


async def _header(session: ClientSession, url: str) -> tuple[int, int | None]:
    """What the file's header says: the bytes of cache each token of context takes, and the context the model was
    trained for, None when it does not say."""
    size = HEADER
    while True:
        async with session.get(url, headers={"Range": f"bytes=0-{size - 1}"}) as response:
            response.raise_for_status()
            head = b""
            while len(head) < size and (chunk := await response.content.read(size - len(head))):
                head += chunk
        try:
            return gguf.cache_per_token(head), gguf.trained_context(head)
        except gguf.Short:
            if size >= LONGEST:
                raise SystemExit(f"The header of {url} is longer than {LONGEST >> 20} MB: it is not read.") from None
            size *= 4
        except (KeyError, TypeError, ValueError) as refusal:
            raise SystemExit(f"The header of {url} does not say what its context takes: {refusal}.") from None


async def weights(
    session: ClientSession, repo: str, file: str | None, option: str = "--file"
) -> tuple[Weights, int | None]:
    """A GGUF file of `repo`, the only one or `file`, pinned to the repository's current revision, with its sha256,
    its size and the cache its context takes per token; `option` is the one that names `file`. With it, the context
    the model was trained for, None when its header does not say."""
    info = await _json(session, f"{catalogue.HUB}/api/models/{repo}")
    if info.get("gated"):
        raise SystemExit(f"{repo} asks every user to accept its terms first: the network downloads only open models.")
    revision = info["sha"]
    tree = await _json(session, f"{catalogue.HUB}/api/models/{repo}/tree/{revision}?recursive=true")
    files = {item["path"]: item for item in tree if item["path"].endswith(".gguf") and item.get("lfs")}
    if file is None:
        if len(files) != 1:
            listing = "\n".join(f"  {path} ({files[path]['lfs']['size'] / 1e9:.1f} GB)" for path in sorted(files))
            raise SystemExit(f"{repo} has {len(files)} GGUF files: choose one with {option}.\n{listing}")
        file = next(iter(files))
    if file not in files:
        raise SystemExit(f"{repo} has no GGUF file {file!r} at revision {revision}.")
    if "-of-0" in file:
        raise SystemExit("Models split over several files are not supported yet: choose a single-file GGUF.")
    lfs = files[file]["lfs"]
    url = f"{catalogue.HUB}/{repo}/resolve/{revision}/{file}"
    cache, trained = await _header(session, url)
    try:
        return Weights(url, lfs["oid"], int(lfs["size"]), cache), trained
    except ValueError as refusal:
        raise SystemExit(f"{repo} cannot enter the catalogue: {refusal}.") from None


async def resolve(
    session: ClientSession,
    repo: str,
    file: str | None,
    name: str | None,
    context: int | None,
    flags: tuple[str, ...],
    draft: Weights | None = None,
) -> Model:
    """A catalogue entry for a GGUF file of `repo`, with `draft` as its draft model. `context`, the tokens of each
    request, is DEFAULT_CONTEXT when not given, or the context the model was trained for when that is less; a
    context beyond what it was trained for is refused."""
    found, trained = await weights(session, repo, file)
    if context is None:
        context = min(DEFAULT_CONTEXT, trained or DEFAULT_CONTEXT)
    elif trained and context > trained:
        raise SystemExit(
            f"{repo} was trained for {trained:,} tokens of context: --context {context:,} would answer past what it"
            " can read. Choose at most that."
        )
    try:
        return Model(
            name or found.file.removesuffix(".gguf").lower(),
            found.url,
            found.sha256,
            found.bytes,
            context,
            found.cache,
            flags,
            now(),
            draft=draft,
        )
    except ValueError as refusal:
        raise SystemExit(f"{repo} cannot enter the catalogue: {refusal}.") from None


async def search(session: ClientSession, words: str, limit: int) -> list[tuple[str, int]]:
    """Open GGUF repositories whose name matches `words`, most downloaded first, with their downloads."""
    query = {"search": words, "filter": "gguf", "sort": "downloads", "limit": str(limit * 2)}
    async with session.get(f"{catalogue.HUB}/api/models", params=query) as response:
        response.raise_for_status()
        found = await response.json()
    return [(item["id"], item.get("downloads", 0)) for item in found if not item.get("gated")][:limit]
