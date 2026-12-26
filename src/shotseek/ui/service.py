"""Everything the desktop app asks of shotseek, in plain Python (no Qt).

The app's windows call only this module. It calls the same functions as the CLI
(searching.py, library, store, history), so the app and `shotseek search` always
give the same results; nothing here re-implements search or indexing.

Thread safety: the app runs searches in a background thread. A Service keeps the
model loaded between searches and runs one search at a time (models are not safe
to share between threads); every call opens its own database connections.
"""

import threading
from dataclasses import dataclass, field
from pathlib import Path

from shotseek import config, embed, history, library, locks, store
from shotseek.searching import SearchRequest, execute, open_db, prepare

# --- results ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Hit:
    """One search result, with the paths the app needs to show and open it."""

    rank: int
    score: float
    collection: str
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


@dataclass
class SearchOutcome:
    hits: list[Hit]
    summary: str  # the same one-line summary the CLI prints
    notes: list[str]
    keyframes_total: int
    elapsed_ms: float
    fused_sets: list[str]
    variant: str  # model and crop that were searched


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
        """Run one search, exactly as `shotseek search` would with the same options."""
        with self._search_lock, prepare(request) as plan:
            result = execute(plan, self._embedder)
            variant = plan.variant
            summary, notes = plan.summary, list(plan.notes)
        folders = library.load()
        hits = [_hit(rank, h, folders) for rank, h in enumerate(result.hits, start=1)]
        return SearchOutcome(
            hits,
            summary,
            notes,
            result.keyframes_total,
            result.elapsed_ms,
            result.fused_sets,
            variant,
        )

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


def _hit(rank: int, h: dict, folders: dict[str, Path]) -> Hit:
    folder = folders.get(h["collection"])
    return Hit(
        rank=rank,
        score=h["score"],
        collection=h["collection"],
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
    )
