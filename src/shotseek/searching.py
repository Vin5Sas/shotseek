"""Searching one or more collections: the logic behind `shotseek search` and the app.

A search runs in two parts, so callers can show what will be searched before the
slow part starts:

  prepare(request)  opens the collections, checks they were indexed the same way,
                    reads the query, applies tag filters; returns a Plan with a
                    one-line summary and any notes (fast, no model needed)
  execute(plan)     loads the model if needed (once, if the caller caches it),
                    embeds the query and searches; returns the hits, best first

The CLI prints the plan's summary and the hits; the desktop app shows them in its
window. Both get exactly the same results. Error messages name the CLI options
(--like, --with-captions), as before.
"""

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from shotseek import captions, config, embed, library, query, store, tags

# --- helpers shared with other commands ----------------------------------------------------


def open_db(collection: str) -> tuple[sqlite3.Connection, Path]:
    """The collection's database connection and index folder."""
    db_path = config.INDEX_DIR / collection / store.DB_NAME
    return store.connect(db_path), db_path.parent


def ensure_caption_tags(conn, name: str) -> None:
    """(Re)compute a caption set's tags if its captions changed since last time."""
    s = {r["name"]: r for r in store.caption_sets(conn)}[name]
    state = f"{s['prompt_digest']}:{s['imported_at']}:{s['keyframes']}"
    model = captions.tags_model(name)
    if store.tags_state(conn, model) != state:
        rows = store.caption_shot_rows(conn, name)
        store.write_tags(conn, model, captions.shot_tags(rows), state)


def tag_source(conn, variant: str, requested: str | None):
    """Pick where --tag looks. Returns (description, tags model, known labels, note)."""
    sets = [r["name"] for r in store.caption_sets(conn)]
    origin = ""
    if not requested and config.TAG_SOURCE:
        requested = config.TAG_SOURCE
        origin = f" (set in {config.SOURCES['search.tag_source'][1]})"
    source = requested or (sets[0] if len(sets) == 1 else "clip")
    if source == "clip":
        if store.tags_state(conn, variant) is None:
            raise store.StoreError("no tags yet; run 'shotseek index' first")
        known = tags.load_vocabulary(config.TAGS).label_group()
        return f"CLIP {embed.describe_variant(variant)}", variant, known, None
    if source not in sets:
        options = ", ".join(["clip", *sets])
        raise store.StoreError(
            f"unknown tag source {source!r}{origin}; choose from: {options}"
        )
    ensure_caption_tags(conn, source)
    missing = store.shots_without_captions(conn, source)
    note = None
    if missing:
        note = (
            f"note: {missing} shot{'s' if missing != 1 else ''} without '{source}' "
            "captions can't match --tag; to caption them: shotseek captions export "
            f"--missing-only --name {source}"
        )
    return f"captions {source}", captions.tags_model(source), captions.TAG_LABELS, note


def caption_set(conn, requested: str | None) -> str:
    """The caption set to use: the requested one, or the collection's only one."""
    sets = [r["name"] for r in store.caption_sets(conn)]
    if requested:
        if requested not in sets:
            raise store.StoreError(
                f"no caption set {requested!r}; have: {', '.join(sets) or 'none'}"
            )
        return requested
    if len(sets) == 1:
        return sets[0]
    if not sets:
        raise store.StoreError("no caption sets yet (see 'shotseek captions --help')")
    raise store.StoreError(
        f"several caption sets ({', '.join(sets)}): pick one with --caption-set"
    )


def fuse_with_captions(conn, hits, name, text, exclude, allowed):
    """Merge CLIP's shot ranking with a caption keyword ranking (Reciprocal Rank Fusion)."""
    by_key = {(h["clip_id"], h["shot_index"]): h for h in hits}
    clip_keys = list(by_key)
    cap_keys = [
        k
        for k, _ in captions.rank_shots(
            store.caption_docs(conn, name), text, exclude, allowed
        )
        if k in by_key  # same filters as CLIP (tags, excluded examples)
    ]
    clip_pos = {k: i for i, k in enumerate(clip_keys, start=1)}
    cap_pos = {k: i for i, k in enumerate(cap_keys, start=1)}
    return [
        {
            **by_key[k],
            "score": score,
            "clip_rank": clip_pos.get(k),
            "caption_rank": cap_pos.get(k),
        }
        for k, score in captions.fuse(clip_keys, cap_keys)
    ]


def search_model(conn, collection: str, model: str | None, crop: str | None) -> str:
    """The stored variant to search.

    --model (or $SHOTSEEK_MODEL) with --crop, defaulting to the default crop.
    Without a model: the indexed variants, narrowed to --crop if given, else to the
    default crop when any exist; exactly one left is used, several ask for --model.
    """
    crop = crop or config.CROP
    if model or config.MODEL:
        return embed.variant_name(model or config.MODEL, crop or embed.DEFAULT_CROP)
    indexed = store.indexed_models(conn)
    wanted = crop or embed.DEFAULT_CROP
    preferred = [v for v in indexed if embed.split_variant(v)[1] == wanted]
    if crop or preferred:
        indexed = preferred
    if len(indexed) == 1:
        return indexed[0]
    if not indexed:
        raise store.StoreError(
            f"collection '{collection}' has no matching vectors; run 'shotseek index'"
        )
    raise store.StoreError(
        f"collection '{collection}' is indexed with several models "
        f"({', '.join(indexed)}); choose with --model (and --crop)"
    )


def is_liked(hit: dict, likes: list[tuple[str, int | None]]) -> bool:
    """A result that is one of the --like examples itself (it would rank first)."""
    return any(
        hit["path"] == path and shot in (None, hit["shot_index"])
        for path, shot in likes
    )


# --- one search ------------------------------------------------------------------------------


@dataclass
class SearchRequest:
    """Everything a search can be asked for (the `shotseek search` options)."""

    collections: list[str]  # resolved collection names, at least one
    text: str = ""
    exclude: list[str] = field(default_factory=list)  # --not values
    images: list[Path] = field(default_factory=list)
    likes: list[str] = field(default_factory=list)  # "clip.mp4" or "clip.mp4@SHOT"
    tags: list[str] = field(default_factory=list)
    tag_source: str | None = None
    top: int = 10
    not_weight: float = query.DEFAULT_NEGATIVE_WEIGHT
    not_mode: str = query.DEFAULT_NEGATIVE_MODE
    keep_example: bool = False
    with_captions: bool = False
    caption_set: str | None = None
    model: str | None = None
    crop: str | None = None
    weights: Path | None = None
    templates: bool = True
    compact: bool = False


@dataclass
class Plan:
    """A prepared search: open collections, the parsed query, tag filters."""

    request: SearchRequest
    opened: list[
        tuple[str, sqlite3.Connection, Path, str]
    ]  # name, conn, folder, variant
    variant: str
    parsed: query.ParsedQuery
    likes: list[tuple[str, int | None]]
    allowed: dict[str, object]  # collection -> keyframe IDs passing the tag filter
    summary: str
    notes: list[str]

    def close(self) -> None:
        for _, conn, _, _ in self.opened:
            conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass
class SearchResult:
    hits: list[dict]  # best first; each has "collection" and the store.search fields
    keyframes_total: int
    elapsed_ms: float
    fused_sets: list[str]  # caption sets merged in (--with-captions)
    several: bool  # more than one collection searched
    # each collection's own best hits (up to top each), before pooling; the app's
    # "group by collection" view shows these. The CLI prints the pooled hits only.
    per_collection: dict[str, list[dict]] = field(default_factory=dict)


EmbedderLoader = Callable[[str, Path | None, str], object]


def _default_loader(model: str, weights: Path | None, crop: str):
    return embed.load_embedder(model, weights, crop=crop)


def prepare(
    request: SearchRequest, on_note: Callable[[str], None] | None = None
) -> Plan:
    """Open and check the collections, read the query, apply tag filters (no model).

    on_note(text) is called for each note as soon as it is known (the CLI prints it
    straight away); the notes are also kept in Plan.notes.
    """
    opened: list[tuple[str, sqlite3.Connection, Path, str]] = []
    try:
        names = request.collections
        if not names:
            raise store.StoreError("no indexed collections; run 'shotseek index' first")
        for name in names:
            if not (config.INDEX_DIR / name / store.DB_NAME).is_file():
                raise store.StoreError(
                    f"no index for collection '{name}'; run 'shotseek index' first"
                )
            conn, index_dir = open_db(name)
            opened.append((name, conn, index_dir, ""))
            variant = search_model(conn, name, request.model, request.crop)
            store.model_info(conn, variant)  # fails early if never indexed
            opened[-1] = (name, conn, index_dir, variant)
        variants = {o[3] for o in opened}
        if len(variants) > 1:
            listing = ", ".join(f"{o[0]}: {o[3]}" for o in opened)
            raise store.StoreError(
                f"collections are indexed differently ({listing}); scores are only "
                "comparable within one model and crop: choose them with --model/--crop"
            )
        variant = opened[0][3]
        parsed = query.parse_query(request.text, request.exclude or [])
        images = request.images or []
        likes = [query.parse_like(v) for v in request.likes or []]
        if not (parsed.describe or images or likes):
            raise store.StoreError(
                "nothing to search for: add words, --image or --like"
            )
        summary = parsed.summary()
        if images or likes:
            summary += f" | like: {len(images)} image(s), {len(likes)} result(s)"
        allowed: dict[str, object] = {}
        notes: list[str] = []
        if request.tags:
            wanted_tags = [t.strip().lower() for t in request.tags if t.strip()]
            described = []
            for name, conn, _, _ in opened:
                source, tag_model, known, note = tag_source(
                    conn, variant, request.tag_source
                )
                unknown = [t for t in wanted_tags if t not in known]
                if unknown:
                    raise store.StoreError(
                        f"unknown tag(s) {', '.join(unknown)} for {source}; "
                        f"known: {', '.join(known)}"
                    )
                allowed[name] = store.keyframes_with_tags(conn, tag_model, wanted_tags)
                described.append(source)
                if note:
                    notes.append(note if len(opened) == 1 else f"{name}: {note}")
                    if on_note:
                        on_note(notes[-1])
            summary += (
                f" | tags: {', '.join(wanted_tags)} "
                f"(from {', '.join(dict.fromkeys(described))})"
            )
        if len(opened) > 1:
            summary += f" | collections: {', '.join(names)}"
        return Plan(request, opened, variant, parsed, likes, allowed, summary, notes)
    except BaseException:
        for _, conn, _, _ in opened:
            conn.close()
        raise


def execute(plan: Plan, load_embedder: EmbedderLoader | None = None) -> SearchResult:
    """Embed the query and search every collection of the plan; best hits first.

    load_embedder(model, weights, crop) returns the model; the app passes one that
    keeps it loaded between searches. The model is loaded only if words, images or
    exclusions need it (--like alone uses stored vectors).
    """
    req, opened, variant = plan.request, plan.opened, plan.variant
    parsed, likes, allowed = plan.parsed, plan.likes, plan.allowed
    images = req.images or []
    model, crop = embed.split_variant(variant)
    loader = load_embedder or _default_loader
    t0 = time.perf_counter()
    parts = []
    for path, shot in likes:  # stored vectors: no model needed
        stored = []
        for _, conn, _, _ in opened:
            stored = store.shot_vectors(conn, variant, path, shot)
            if len(stored):
                break
        if not len(stored):
            raise store.StoreError(f"--like {path}: no such clip or shot indexed")
        parts.append(query.combine(stored))
    embedder = None
    if parsed.describe or images or parsed.exclude:
        embedder = loader(model, req.weights, crop)
        t0 = time.perf_counter()
    templates = req.templates
    if parsed.describe:
        parts.append(query.embed_texts(embedder, [parsed.describe], templates)[0])
    if images:
        vectors, ok = embedder.encode_images(images)
        failed = [str(p) for i, p in enumerate(images) if i not in ok]
        if failed:
            raise embed.EmbedError(f"could not use image(s): {', '.join(failed)}")
        parts += list(vectors)
    unwanted = (
        query.embed_texts(embedder, parsed.exclude, templates)
        if parsed.exclude
        else None
    )
    if req.with_captions and not parsed.describe:
        raise store.StoreError("--with-captions needs words to search for")
    qvec = query.combine(parts)
    hits, keyframes_total, fused_sets, per_collection = [], 0, [], {}
    for name, conn, index_dir, _ in opened:
        index = store.open_index(
            conn, index_dir, variant, "float16" if req.compact else "float32"
        )
        keyframes_total += index.size
        fused_with = caption_set(conn, req.caption_set) if req.with_captions else None
        found = store.search(
            conn,
            index,
            qvec,
            # all shots when merging: a shot can rank low for CLIP, high by caption
            top_shots=store.shot_count(conn)
            if fused_with
            else req.top + len(likes) * 50,
            negatives=unwanted,
            negative_weight=req.not_weight,
            negative_mode=req.not_mode,
            allowed=allowed.get(name),
        )
        if not req.keep_example:
            found = [h for h in found if not is_liked(h, likes)]
        if fused_with:
            fused_sets.append(fused_with)
            found = fuse_with_captions(
                conn,
                found,
                fused_with,
                parsed.describe,
                parsed.exclude,
                allowed.get(name),
            )
        mine = [{**h, "collection": name} for h in found[: req.top]]
        per_collection[name] = mine
        hits += mine
    hits = sorted(hits, key=lambda h: -h["score"])[: req.top]
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return SearchResult(
        hits, keyframes_total, elapsed_ms, fused_sets, len(opened) > 1, per_collection
    )


def resolve_collections(
    collections: list[str] | None, all_collections: bool
) -> list[str]:
    """--collection values (or the default) / --all, as collection names."""
    if all_collections:
        return library.indexed()
    return [library.resolve(c) for c in dict.fromkeys(collections or [None])]
