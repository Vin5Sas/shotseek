"""Everything the desktop app asks of shotseek, in plain Python (no Qt).

The app's windows call only this module. It calls the same functions as the CLI
(searching.py, library, store, history), so the app and `shotseek search` always
give the same results; nothing here re-implements search or indexing.

Thread safety: the app runs searches in a background thread. A Service keeps the
model loaded between searches and runs one search at a time (models are not safe
to share between threads); every call opens its own database connections.
"""

import json
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

from shotseek import (
    captions,
    config,
    embed,
    history,
    ingest,
    library,
    locks,
    store,
    tags,
)
from shotseek.searching import SearchRequest, execute, open_db, prepare, search_model

# --- results ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Hit:
    """One search result, with the paths the app needs to show and open it."""

    rank: int
    score: float
    collection: str
    clip_id: str
    clip_path: str  # relative to the collection folder, '/' separators
    shot_index: int
    start_tc: str
    end_tc: str
    start_s: float
    end_s: float
    time_s: float  # where the best-matching keyframe sits
    keyframe: Path  # full-size keyframe image
    thumb: Path  # small image for the results grid
    file: Path | None  # the clip on disk (None if the collection is not registered)
    clip_rank: int | None = None  # with captions merged: where each method placed it
    caption_rank: int | None = None
    also_at: tuple[str, ...] = ()  # identical copies elsewhere in the collection


@dataclass(frozen=True)
class ShotInfo:
    """One shot in detail, for the app's detail pane."""

    collection: str
    clip_id: str
    clip_path: str
    shot_index: int
    shot_count: int
    start_s: float
    end_s: float
    start_tc: str
    end_tc: str
    duration_s: float  # the whole clip
    shots: tuple[tuple[int, float, float], ...]  # (index, start_s, end_s) of every shot
    keyframes: tuple[Path, ...]  # full-size images, in order
    thumbs: tuple[Path, ...]
    tags: tuple[tuple[str, str], ...]  # (group, label)
    tag_source: str  # "CLIP B/32 ..." or "captions <set>"
    caption: str | None
    caption_set: str | None
    file: Path | None
    also_at: tuple[str, ...]
    width: int | None
    height: int | None
    fps: float | None


@dataclass
class SearchOutcome:
    hits: list[Hit]
    summary: str  # the same one-line summary the CLI prints
    notes: list[str]
    keyframes_total: int
    elapsed_ms: float
    fused_sets: list[str]
    variant: str  # model and crop that were searched
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (collection, why)


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    folder: Path | None  # None: indexed but not registered
    folder_found: bool
    is_default: bool
    indexed: bool
    clips: int
    shots: int
    models: tuple[str, ...]
    busy: str | None  # who is updating it, if another process is


@dataclass(frozen=True)
class SettingInfo:
    key: str  # "section.name" in shotseek.toml
    value: str
    source: str  # "default", "shotseek.toml" or "$SHOTSEEK_..."
    env: str
    help: str


@dataclass
class Service:
    """The app's connection to shotseek. Create one per app window."""

    _models: dict = field(default_factory=dict, repr=False)
    _model_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _search_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # --- models ----------------------------------------------------------------------------

    def _embedder(self, model: str, weights: Path | None, crop: str):
        """The model, loaded on first use and kept for the next searches."""
        key = (model, str(weights) if weights else "", crop)
        with self._model_lock:
            if key not in self._models:
                self._models[key] = embed.load_embedder(model, weights, crop=crop)
            return self._models[key]

    def loaded_models(self) -> list[str]:
        return [embed.variant_name(m, c) for m, _, c in self._models]

    def unload_models(self) -> None:
        """Free the models' memory (they load again on the next search)."""
        with self._model_lock:
            self._models.clear()

    # --- search ----------------------------------------------------------------------------

    def search(self, request: SearchRequest) -> SearchOutcome:
        """Run one search, exactly as `shotseek search` would with the same options.

        One difference, for several collections only: a collection that can't be
        searched with the chosen model and crop (not indexed with it, say) is left
        out and reported in SearchOutcome.skipped, instead of failing the whole
        search as the CLI does. Every collection that is searched gives the CLI's
        results.
        """
        request, skipped = self._searchable(request)
        with self._search_lock, prepare(request) as plan:
            result = execute(plan, self._embedder)
            variant = plan.variant
            summary, notes = plan.summary, list(plan.notes)
        folders = library.load()
        names = {h["collection"] for h in result.hits}
        dups = {name: self.duplicates(name) for name in names}
        hits = [
            _hit(rank, h, folders, dups) for rank, h in enumerate(result.hits, start=1)
        ]
        return SearchOutcome(
            hits,
            summary,
            notes,
            result.keyframes_total,
            result.elapsed_ms,
            result.fused_sets,
            variant,
            skipped,
        )

    def _searchable(self, request: SearchRequest) -> tuple[SearchRequest, list]:
        """Split several collections into those searchable with one model and crop.

        With one collection nothing changes (its errors are the CLI's). With
        several, the model and crop come from Advanced, or else from the first
        collection that has a usable index; collections without vectors for it
        are skipped with the reason.
        """
        if len(request.collections) < 2:
            return request, []
        model, crop = request.model, request.crop
        if not model:
            for name in request.collections:
                try:
                    variant = _variant_of(name, None, crop)
                except store.StoreError:
                    continue
                model, crop = embed.split_variant(variant)
                break
        usable, skipped = [], []
        for name in request.collections:
            try:
                _variant_of(name, model, crop)
                usable.append(name)
            except store.StoreError as exc:
                skipped.append((name, str(exc)))
        if not usable:  # nothing searchable: let the CLI's own error explain
            return request, []
        # the same model and crop for every collection searched (scores are only
        # comparable within one), named explicitly as with --model/--crop
        return replace(request, collections=usable, model=model, crop=crop), skipped

    # --- library ---------------------------------------------------------------------------

    def collections(self) -> list[CollectionInfo]:
        """Registered and indexed collections, as `shotseek collections list` shows."""
        entries = library.load()
        default = library.default_collection()
        out = []
        for name in sorted(set(entries) | set(library.indexed())):
            clips = shots = 0
            models: tuple[str, ...] = ()
            indexed = (config.INDEX_DIR / name / store.DB_NAME).is_file()
            if indexed:
                conn, _ = open_db(name)
                try:
                    clips = conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
                    shots = store.shot_count(conn)
                    models = tuple(store.indexed_models(conn))
                finally:
                    conn.close()
            folder = entries.get(name)
            out.append(
                CollectionInfo(
                    name=name,
                    folder=folder,
                    folder_found=bool(folder and folder.is_dir()),
                    is_default=name == default,
                    indexed=indexed,
                    clips=clips,
                    shots=shots,
                    models=models,
                    busy=locks.holder(name),
                )
            )
        return out

    def busy(self, name: str) -> str | None:
        """Who is updating the collection right now, if another process is."""
        return locks.holder(name)

    def caption_sets(self, name: str) -> list[dict]:
        """A collection's caption sets (name, keyframes, imported date, note)."""
        if not (config.INDEX_DIR / name / store.DB_NAME).is_file():
            return []
        conn, _ = open_db(name)
        try:
            return [dict(r) for r in store.caption_sets(conn)]
        finally:
            conn.close()

    def duplicates(self, name: str) -> dict[str, tuple[str, ...]]:
        """Identical copies found by the last sync: clip ID -> other paths."""
        file = config.INGEST_DIR / name / ingest.DUPLICATES_FILE
        try:
            if file.stat().st_size > 4 * 1024 * 1024:
                return {}
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            cid: tuple(p for p in paths if isinstance(p, str))[:50]
            for cid, paths in data.items()
            if isinstance(cid, str) and isinstance(paths, list)
        }

    # --- tags ------------------------------------------------------------------------------

    def tag_sources(self, names: list[str]) -> list[str]:
        """Where tags can come from: 'clip', then caption sets of these collections."""
        sets: dict[str, None] = {}
        for name in names:
            for s in self.caption_sets(name):
                sets[s["name"]] = None
        return ["clip", *sets]

    def default_tag_source(self, names: list[str]) -> str:
        """What a search uses without --tag-source (the CLI's rule)."""
        if config.TAG_SOURCE:
            return config.TAG_SOURCE
        sources = self.tag_sources(names)
        return sources[1] if len(sources) == 2 else "clip"

    def tag_groups(self, source: str) -> list[tuple[str, list[str]]]:
        """The tag labels a source can assign, by group, for the sidebar's chips."""
        if source == "clip":
            try:
                vocab = tags.load_vocabulary(config.TAGS)
            except tags.TagError:
                return []
            return [(g.name, list(g.labels)) for g in vocab.groups]
        groups: dict[str, list[str]] = {}
        for label, group in captions.TAG_LABELS.items():
            groups.setdefault(group, []).append(label)
        return list(groups.items())

    # --- one shot --------------------------------------------------------------------------

    def shot(
        self,
        collection: str,
        clip_id: str,
        shot_index: int,
        variant: str | None = None,
        tag_source: str | None = None,
    ) -> ShotInfo | None:
        """Everything the detail pane shows for one shot (None if it is gone)."""
        if not (config.INDEX_DIR / collection / store.DB_NAME).is_file():
            return None
        conn, _ = open_db(collection)
        try:
            clip = store.clip_row(conn, clip_id)
            shots = store.clip_shots(conn, clip_id)
            current = next((s for s in shots if s["shot_index"] == shot_index), None)
            if clip is None or current is None:
                return None
            frames = store.shot_keyframes(conn, clip_id, shot_index)
            sets = [r["name"] for r in store.caption_sets(conn)]
            source = tag_source or self.default_tag_source([collection])
            tag_rows, described = [], ""
            if source == "clip" and variant:
                tag_rows = store.shot_tags(conn, variant, clip_id, shot_index)
                described = f"CLIP {embed.describe_variant(variant)}"
            elif source in sets:
                model = captions.tags_model(source)
                tag_rows = store.shot_tags(conn, model, clip_id, shot_index)
                described = f"captions {source}"
            caption_set = (
                source if source in sets else (sets[0] if len(sets) == 1 else None)
            )
            caption = (
                store.shot_caption(conn, caption_set, clip_id, shot_index)
                if caption_set
                else None
            )
        finally:
            conn.close()
        folder = library.load().get(collection)
        return ShotInfo(
            collection=collection,
            clip_id=clip_id,
            clip_path=clip["path"],
            shot_index=shot_index,
            shot_count=len(shots),
            start_s=current["start_s"],
            end_s=current["end_s"],
            start_tc=current["start_tc"],
            end_tc=current["end_tc"],
            duration_s=clip["duration_s"] or (shots[-1]["end_s"] if shots else 0.0),
            shots=tuple((s["shot_index"], s["start_s"], s["end_s"]) for s in shots),
            keyframes=tuple(config.CACHE_DIR / f["keyframe"] for f in frames),
            thumbs=tuple(config.CACHE_DIR / f["thumb"] for f in frames),
            tags=tuple((r["grp"], r["label"]) for r in tag_rows),
            tag_source=described,
            caption=caption,
            caption_set=caption_set,
            file=_inside(folder, clip["path"]),
            also_at=self.duplicates(collection).get(clip_id, ()),
            width=clip["width"],
            height=clip["height"],
            fps=clip["fps"],
        )

    # --- settings --------------------------------------------------------------------------

    def settings(self) -> list[SettingInfo]:
        """Every setting, its value and where it came from (as `shotseek config`)."""
        out = []
        for s in config.SETTINGS:
            value, source = config.SOURCES.get(s.key, ("", "default"))
            if isinstance(value, (tuple, list)):
                shown = ", ".join(map(str, value))
            else:
                shown = str(value) if value not in (None, "") else ""
            out.append(SettingInfo(s.key, shown, source, s.env, s.help))
        return out

    # --- recent searches -------------------------------------------------------------------

    def recent_searches(self, limit: int = history.LIMIT) -> list[history.Entry]:
        return history.load(limit)

    def remember_search(
        self, entry: history.Entry, limit: int = history.LIMIT
    ) -> list[history.Entry]:
        return history.add(entry, limit)

    def forget_search(self, index: int) -> list[history.Entry]:
        return history.remove(index)

    def forget_all_searches(self) -> None:
        history.clear()


def _variant_of(name: str, model: str | None, crop: str | None) -> str:
    """The variant a collection would be searched with; StoreError if it can't be."""
    if not (config.INDEX_DIR / name / store.DB_NAME).is_file():
        raise store.StoreError(
            f"no index yet; run 'shotseek index --collection {name}'"
        )
    conn, _ = open_db(name)
    try:
        variant = search_model(conn, name, model, crop)
        try:
            store.model_info(conn, variant)
        except store.StoreError:
            raise store.StoreError(
                f"not indexed with {variant}; run 'shotseek index --collection {name}'"
                + (f" --model {embed.split_variant(variant)[0]}" if model else "")
            ) from None
        return variant
    finally:
        conn.close()


def _inside(folder: Path | None, relative: str) -> Path | None:
    """folder/relative, only if it really is inside folder (never ../ elsewhere)."""
    if folder is None:
        return None
    path = folder / relative
    try:
        path.resolve().relative_to(folder.resolve())
    except ValueError:
        return None
    return path


def _hit(rank: int, h: dict, folders: dict[str, Path], dups: dict) -> Hit:
    folder = folders.get(h["collection"])
    return Hit(
        rank=rank,
        score=h["score"],
        collection=h["collection"],
        clip_id=h["clip_id"],
        clip_path=h["path"],
        shot_index=h["shot_index"],
        start_tc=h["start_tc"],
        end_tc=h["end_tc"],
        start_s=h["start_s"],
        end_s=h["end_s"],
        time_s=h["time_s"],
        keyframe=config.CACHE_DIR / h["keyframe"],
        thumb=config.CACHE_DIR / h["thumb"],
        file=_inside(folder, h["path"]),
        clip_rank=h.get("clip_rank"),
        caption_rank=h.get("caption_rank"),
        also_at=dups.get(h["collection"], {}).get(h["clip_id"], ()),
    )
