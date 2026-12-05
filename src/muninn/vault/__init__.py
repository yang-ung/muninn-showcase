import hashlib
import json
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
import re
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, Field
import yaml
import numpy as np

from ..config import load_config
from ..store import now
from .embed import FastEmbedder, normalize
from .rerank import FastReranker

Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")]


def _korean_stems(query):
    result=[]
    for word in re.findall(r'\w+',query,re.UNICODE):
        if not re.fullmatch(r'[가-힣]+',word):continue
        for suffix in ('으로','에서','에게','까지','부터','을','를','은','는','이','가','의','에','와','과','도','만'):
            if word.endswith(suffix) and len(word)-len(suffix)>=2:
                result.append(word[:-len(suffix)])
                break
    return list(dict.fromkeys(result))


class Relation(BaseModel):
    type: Literal["links_to", "learned_from", "applies_to", "depends_on", "contradicts", "superseded_by"]
    target: Identifier


class Note(BaseModel):
    id: Identifier = Field(default_factory=lambda: f"note-{uuid4().hex[:12]}")
    type: Literal["me", "project", "lesson", "knowledge", "episode", "agent"]
    scope: str = Field(default="shared", pattern=r"^(shared|agent:[a-zA-Z0-9_-]+)$")
    status: Literal["active", "superseded", "pending", "rejected"] = "active"
    title: str = Field(min_length=1)
    created: str = Field(default_factory=now)
    updated: str = Field(default_factory=now)
    source_run: str | None = None
    superseded_by: Identifier | None = None
    replaces: Identifier | None = None
    relations: list[Relation] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    observed_at: str | None = None
    verified_at: str | None = None
    supersedes_reason: str | None = None
    evidence_status: Literal["user_confirmed", "tool_observed", "ai_proposal", "unknown"] = "unknown"
    body: str = ""


def render_note(note: Note) -> str:
    metadata = note.model_dump(exclude={"body"})
    return "---\n" + yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False) + "---\n" + note.body


def parse_note(text: str) -> Note:
    match = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)(.*)\Z", text, re.S)
    if not match:
        raise ValueError("Note must have YAML frontmatter")
    data = yaml.safe_load(match[1])
    if not isinstance(data, dict):
        raise ValueError("Note frontmatter must be a mapping")
    # PyYAML also recognizes unquoted ISO timestamps.
    for key in ("created", "updated"):
        if key in data:
            data[key] = str(data[key])
    return Note(**data, body=match[2])


@dataclass
class SearchHit:
    note: Note
    score: float
    fts_rank: int | None = None
    vector_rank: int | None = None
    graph_path: tuple[str, ...] = ()
    rerank_score: float | None = None
    memory_profile: dict | None = None


def locked(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return call


def parse_note_metadata(row):
    return json.loads(row['metadata_json']) if row['metadata_json'] else {}


class RerankError(ValueError):
    pass


class Vault:
    def __init__(self, home: Path, store, embedder=None, config=None, reranker=None):
        self.home, self.store = home, store
        self.root = home / "vault"
        self.lock = store.lock
        self.config = load_config(home) if config is None else config
        self.warnings = []
        self.curator = None
        self._embedding_failed = False
        self._rerank_failed = False
        settings = self.config.get('rerank', {})
        self.reranker = None if settings.get('provider', 'none') == 'none' else (reranker or FastReranker(
            model=settings.get('model', 'BAAI/bge-reranker-v2-m3'),
            cache_dir=settings.get('cache_dir', '~/.cache/muninn/models')))
        settings = self.config.get('embedding', {})
        if settings.get('provider', 'fastembed') == 'none':
            self.embedder = None
            self.warnings.append('Embedding disabled; using FTS search only.')
        else:
            self.embedder = embedder if embedder is not None else FastEmbedder(
                model=settings.get('model', 'intfloat/multilingual-e5-large'),
                cache_dir=settings.get('cache_dir', '~/.cache/muninn/models'))

    def _embed(self, texts, query=False):
        if self.embedder is None or self._embedding_failed:
            return None
        try:
            values = self.embedder.embed_query(texts) if query else self.embedder.embed_passages(texts)
            values = normalize(values)
            if values.ndim != (1 if query else 2) or not np.isfinite(values).all():
                raise ValueError('Invalid embedding shape or values')
            if not query and len(values) != len(texts):
                raise ValueError('Embedding count does not match notes')
            return values
        except Exception as exc:
            self._embedding_failed = True
            self.warnings.append(f'Embedding unavailable; using FTS search only: {exc}')
            return None

    @staticmethod
    def _embedding_text(note):
        return (note.title + '\n' + note.body)[:2000]

    def path_for(self, note: Note) -> Path:
        if note.status in ("pending", "rejected"):
            folder = "inbox"
        elif note.scope.startswith("agent:"):
            folder = "agents/" + note.scope.split(":", 1)[1]
        else:
            folder = {"me": "me", "project": "projects", "lesson": "lessons", "knowledge": "knowledge", "episode": "episodes", "agent": "agents"}[note.type]
        return self.root / folder / f"{note.id}.md"

    @locked
    def _save(self, note):
        if self.store.rows('SELECT note_id FROM note_decision_claims WHERE note_id=?', (note.id,)):
            raise ValueError('Note has an unfinished decision; recover or review its journal first')
        rows = self.store.rows("SELECT path FROM notes WHERE id=?", (note.id,))
        old_path = Path(rows[0]["path"]) if rows else None
        path = self.path_for(note)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Note path escapes vault")
        temp = path.with_suffix(f".{uuid4().hex}.tmp")
        temp.write_text(render_note(note), encoding="utf-8")
        temp.replace(path)
        if old_path and old_path != path:
            old_path.unlink()
        self.index()
        return note

    @locked
    def write_note(self, note: Note, *, human=False, automatic=False) -> Note:
        if self.store.rows("SELECT id FROM notes WHERE id=?", (note.id,)) or any(self.root.rglob(f"{note.id}.md")):
            raise ValueError(f"Note already exists: {note.id}")
        note = note.model_copy(deep=True)
        if automatic:
            from ..adaptive_memory import sensitive
            if sensitive(note.title+'\n'+note.body):raise ValueError('비밀값은 기억에 저장하지 않습니다.')
            old=self.store.rows("SELECT id FROM notes WHERE scope=? AND type=? AND body=? AND status='active' LIMIT 1",(note.scope,note.type,note.body)) if note.body.strip() else []
            if old:return self.get(old[0]['id'])
            if note.evidence_status=='unknown':note.evidence_status='ai_proposal'
        if self.curator is not None and note.type != 'episode':
            curated = self.curator(note)
            if curated.id != note.id:
                return curated
            note = curated
        note.status = "pending" if (note.type == "me" or (note.type == "lesson" and note.scope == "shared")) or note.replaces is not None or any(r.type == "superseded_by" for r in note.relations) else "active"
        if automatic:
            # Unverified replacement claims stay as attributable memories, never overwrite originals.
            if note.replaces:
                note.relations.append(Relation(type='contradicts',target=note.replaces));note.replaces=None
            note.relations=[r for r in note.relations if r.type!='superseded_by']
            note.status='active'
        if human and note.status == 'pending':
            self._save(note)
            return self.accept(note.id)
        return self._save(note)

    @locked
    def edit_note(self, note_id: str, changes: dict) -> Note:
        """A person's direct edit keeps identity and refreshes the derived index."""
        if set(changes) - {'type', 'scope', 'title', 'body', 'relations'}:
            raise ValueError('Only type, scope, title, body and relations can be edited')
        old = self.get(note_id)
        note = Note.model_validate({**old.model_dump(), **changes, 'updated': now(), 'status': 'active'})
        note.replaces = None
        note.superseded_by = None
        return self._save(note)

    @locked
    def get(self, note_id: str) -> Note:
        rows = self.store.rows("SELECT path FROM notes WHERE id=?", (note_id,))
        if not rows:
            raise ValueError(f"Unknown note: {note_id}")
        path = Path(rows[0]["path"])
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Note path escapes vault")
        return parse_note(path.read_text(encoding="utf-8"))

    @locked
    def index(self, rebuild=False, force_embed=False) -> int:
        # Hash all files: mtime alone misses edits that restore timestamps.
        parsed, all_notes, seen = [], [], set()
        cached = {r["id"]: r for r in self.store.rows("SELECT * FROM notes")}
        claimed = {row[0] for row in self.store.rows('SELECT note_id FROM note_decision_claims')}
        for path in sorted(self.root.rglob("*.md")):
            if not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError(f"Note path escapes vault: {path}")
            if path.stem in claimed:
                seen.add(path.stem)
                continue
            raw = path.read_bytes()
            note = parse_note(raw.decode("utf-8"))
            if path.stem != note.id or note.id in seen:
                raise ValueError(f"Duplicate or mismatched note ID: {path}")
            seen.add(note.id)
            if note.id in claimed:
                continue
            digest, mtime = hashlib.sha256(raw).hexdigest(), path.stat().st_mtime_ns
            old = cached.get(note.id)
            all_notes.append((note, digest))
            if rebuild or old is None or old["hash"] != digest or old["mtime_ns"] != mtime or old["path"] != str(path):
                parsed.append((path, note, digest, mtime))
        with self.store.transaction() as db:
            claimed = {row[0] for row in db.execute('SELECT note_id FROM note_decision_claims')}
            if rebuild:
                db.execute('DELETE FROM notes WHERE id NOT IN (SELECT note_id FROM note_decision_claims)')
                db.execute('DELETE FROM notes_fts WHERE id NOT IN (SELECT note_id FROM note_decision_claims)')
                db.execute('DELETE FROM edges WHERE src NOT IN (SELECT note_id FROM note_decision_claims)')
            for missing in cached.keys() - seen - claimed:
                db.execute("DELETE FROM notes WHERE id=?", (missing,))
                db.execute("DELETE FROM notes_fts WHERE id=?", (missing,))
                db.execute("DELETE FROM edges WHERE src=?", (missing,))
                db.execute("DELETE FROM note_vectors WHERE note_id=?", (missing,))
            for path, n, digest, mtime in parsed:
                if n.id in claimed:
                    continue
                db.execute("INSERT OR REPLACE INTO notes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (n.id, str(path), n.type, n.scope, n.status, n.title, n.body, n.created, n.updated, digest, n.superseded_by, mtime, n.model_dump_json()))
                db.execute("DELETE FROM notes_fts WHERE id=?", (n.id,))
                db.execute("INSERT INTO notes_fts(id,title,body) VALUES(?,?,?)", (n.id, n.title, n.body))
                db.execute("DELETE FROM edges WHERE src=?", (n.id,))
                edges = {(r.target, r.type) for r in n.relations}
                edges.update((link, "links_to") for link in re.findall(r"\[\[([\w-]+)(?:\|[^\]]*)?\]\]", n.body))
                if n.superseded_by:
                    edges.add((n.superseded_by, "superseded_by"))
                db.executemany("INSERT OR IGNORE INTO edges VALUES(?,?,?)", [(n.id, target, kind) for target, kind in edges])
        if self.embedder is not None and not self._embedding_failed:
            vectors = {row['note_id']: row for row in self.store.rows('SELECT note_id,model,hash FROM note_vectors')}
            changed = [(note, digest) for note, digest in all_notes if force_embed or note.id not in vectors
                       or vectors[note.id]['hash'] != digest or vectors[note.id]['model'] != self.embedder.model]
            if changed:
                embeddings = self._embed([self._embedding_text(note) for note, _ in changed])
                if embeddings is not None:
                    with self.store.db as db:
                        db.executemany('INSERT OR REPLACE INTO note_vectors(note_id,model,hash,dim,vector) VALUES(?,?,?,?,?)',
                                       [(note.id, self.embedder.model, digest, len(vector), np.asarray(vector, dtype=np.float32).tobytes())
                                        for (note, digest), vector in zip(changed, embeddings)])
        return len(parsed)

    def search(self, query, role="orchestrator", limit=12, project=None, *, queries=None, planning=False) -> list[Note]:
        return [hit.note for hit in self.search_hits(query, role=role, limit=limit, project=project, queries=queries, planning=planning)]

    @locked
    def search_hits(self, query, role="orchestrator", limit=12, project=None, note_type=None, *, queries=None, planning=False) -> list[SearchHit]:
        queries = list(dict.fromkeys(q for q in [*(queries or []), query] if q.strip()))
        variants=[' '.join(_korean_stems(q)) for q in queries]
        queries=list(dict.fromkeys(queries+[variant for variant in variants if variant]))
        try:
            return self._search_hits(queries, role, limit, project, note_type, planning)
        except RerankError as exc:
            self._rerank_failed = True
            self.warnings.append(f'Reranking unavailable; using FTS/vector/graph fallback: {exc}')
            return self._search_hits(queries, role, limit, project, note_type, planning)

    def _search_hits(self, queries, role, limit, project, note_type, planning):
        if limit < 1:
            return []
        rerank = self.reranker is not None and not self._rerank_failed
        settings = self.config.get('rerank', {})
        candidates = settings.get('orchestrator_candidates', 12) if planning else (settings.get('candidates', 30) if rerank else 20)
        min_score = settings.get('orchestrator_min_score', -6.) if planning else settings.get('min_score', 0.)
        scope = ('shared', f'agent:{role}')
        rows = self.store.rows("SELECT * FROM notes WHERE scope IN (?,?) AND status IN ('active','superseded') AND id NOT IN (SELECT note_id FROM note_decision_claims) AND (? IS NULL OR type=?)", (*scope, note_type, note_type))
        from ..adaptive_memory import profile,multiplier,note_version
        weights={row['id']:profile(self.store,'note',row['id'],note_version(parse_note_metadata(row)),parse_note_metadata(row).get('evidence_status','unknown')) for row in rows}
        notes = {row['id']: row for row in rows if not weights[row['id']]['disabled']}
        seeds = {}
        for query in queries:
            words = re.findall(r"\w+", query, re.UNICODE)
            # SQLite's tokenizer keeps Korean particles attached to nouns.
            words=list(dict.fromkeys(words+_korean_stems(query)))
            fts = []
            if words:
                expression = ' OR '.join('"' + word + '"' for word in words)
                fts = [row['id'] for row in self.store.rows("""SELECT n.id FROM notes_fts f JOIN notes n ON n.id=f.id
                    WHERE notes_fts MATCH ? AND n.status IN ('active','superseded') AND n.scope IN (?,?) AND n.id NOT IN (SELECT note_id FROM note_decision_claims) AND (? IS NULL OR n.type=?)
                    ORDER BY bm25(notes_fts), n.id""", (expression, *scope, note_type, note_type)) if row['id'] in notes][:candidates]
            vector_ids = [note_id for note_id, _ in self._vector_matches(query, notes)[:candidates]]
            ranked = {}
            for name, ids in (('fts_rank', fts), ('vector_rank', vector_ids)):
                for rank, note_id in enumerate(ids, 1):
                    entry = ranked.setdefault(note_id, {'score': 0.0, 'fts_rank': None, 'vector_rank': None})
                    entry['score'] += 1 / (60 + rank)
                    entry[name] = rank
            entries = sorted(ranked.items(), key=lambda item: (-item[1]['score'], item[0]))
            if rerank or planning:
                entries = entries[:candidates]
            for note_id, entry in entries:
                if note_id not in seeds or entry['score'] > seeds[note_id]['score']:
                    seeds[note_id] = entry
        outgoing, neighbors = {}, {}
        for edge in self.store.rows('SELECT src,dst,type FROM edges ORDER BY src,dst,type'):
            src, dst, kind = edge
            if kind == 'superseded_by':
                outgoing[src] = dst
            else:
                neighbors.setdefault(src, set()).add(dst)
                neighbors.setdefault(dst, set()).add(src)

        def latest(note_id):
            path = []
            while note_id in notes and notes[note_id]['status'] == 'superseded':
                if note_id in path:
                    return None, ()
                path.append(note_id)
                note_id = outgoing.get(note_id)
            if note_id not in notes or notes[note_id]['status'] != 'active':
                return None, ()
            return note_id, tuple(path + [note_id])

        if planning:
            seeds = dict(sorted(seeds.items(), key=lambda item: (-item[1]['score'], item[0]))[:candidates])
        rerank_scores = {}

        def relevant(ids):
            if not rerank:
                return set(ids)
            unseen = list(dict.fromkeys(id for id in ids if id not in rerank_scores))
            if unseen:
                try:
                    texts = [self.get(id).title + '\n' + self.get(id).body[:1000] for id in unseen]
                    scores = []
                    for query in queries:
                        values = list(self.reranker.rerank(query, texts))
                        if len(values) != len(unseen) or not np.isfinite(values).all():
                            raise ValueError('Invalid rerank scores')
                        scores.append(values)
                    rerank_scores.update(zip(unseen, map(float, np.max(scores, axis=0))))
                except Exception as exc:
                    raise RerankError(str(exc)) from exc
            return {id for id in ids if rerank_scores[id] >= min_score}

        relevant([id for id, _ in (latest(seed_id) for seed_id in seeds) if id is not None])
        hits = {}
        for seed_id, seed in seeds.items():
            active_id, path = latest(seed_id)
            if active_id is None or active_id not in relevant([active_id]):
                continue
            hit = SearchHit(self.get(active_id), seed['score'], seed['fts_rank'], seed['vector_rank'], path if len(path) > 1 else ())
            if active_id not in hits or hit.score > hits[active_id].score:
                hits[active_id] = hit
            frontier = [(active_id, path)]
            visited = {active_id}
            for depth in (() if planning else (1, 2)):
                next_frontier = []
                for parent, parent_path in frontier:
                    targets = neighbors.get(parent, set()) | ({outgoing[parent]} if parent in outgoing else set())
                    for target in sorted(targets):
                        target_id, target_path = latest(target)
                        if target_id is None or target_id in visited:
                            continue
                        visited.add(target_id)
                        if target_id not in relevant([target_id]):
                            continue
                        graph_path = parent_path + target_path
                        score = seed['score'] * .5 ** depth
                        if target_id not in hits or score > hits[target_id].score:
                            hits[target_id] = SearchHit(self.get(target_id), score, graph_path=graph_path)
                        next_frontier.append((target_id, graph_path))
                frontier = next_frontier

        for seed_id, seed in seeds.items():
            active_id, _ = latest(seed_id)
            if active_id not in hits:
                continue
            for name in ('fts_rank', 'vector_rank'):
                rank = seed[name]
                previous = getattr(hits[active_id], name)
                if rank is not None and (previous is None or rank < previous):
                    setattr(hits[active_id], name, rank)

        required = set()
        for note_id, row in notes.items():
            if row['status'] != 'active':
                continue
            if row['type'] == 'me' or (project and row['type'] == 'project' and
                    (note_id in (project, 'project-' + project) or row['title'].casefold() == project.casefold())):
                required.add(note_id)
                hits.setdefault(note_id, SearchHit(self.get(note_id), 0.0))
        for id, hit in hits.items():
            hit.memory_profile = weights[id]
            hit.score *= multiplier(weights[id])
            hit.rerank_score = rerank_scores.get(id)
            if hit.rerank_score is not None:hit.rerank_score += (multiplier(weights[id])-1.)
        ranked = sorted(hits.values(), key=lambda hit: (-(hit.rerank_score if hit.rerank_score is not None else float('-inf')) if rerank and not planning else -hit.score, hit.note.id))
        # Required context survives the ranking cap, matching the runner's context rule.
        return ranked[:limit] + [hit for hit in ranked[limit:] if hit.note.id in required]

    def _vector_matches(self, text, eligible, passage=False):
        if self.embedder is None or self._embedding_failed or not eligible:
            return []
        vector = self._embed([text]) if passage else self._embed(text, query=True)
        if vector is None:
            return []
        vector = vector[0] if passage else vector
        rows = [row for row in self.store.rows('SELECT * FROM note_vectors WHERE model=?', (self.embedder.model,))
                if row['note_id'] in eligible and row['dim'] == len(vector)]
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(row['vector'], dtype=np.float32) for row in rows])
        scores = normalize(matrix) @ vector
        return sorted([(row['note_id'], float(score)) for row, score in zip(rows, scores)], key=lambda item: (-item[1], item[0]))

    @locked
    def similarities(self, note: Note, limit=3, threshold=.85) -> list[tuple[Note, float]]:
        from ..adaptive_memory import profile,note_version
        eligible={row['id'] for row in self.store.rows("SELECT id,metadata_json FROM notes WHERE status='active' AND scope=? AND id<>?",(note.scope,note.id)) if not profile(self.store,'note',row['id'],note_version(parse_note_metadata(row)))['disabled']}
        return [(self.get(note_id), score) for note_id, score in self._vector_matches(self._embedding_text(note), eligible, passage=True)
                if score >= threshold][:limit]

    @locked
    def inbox(self):
        return [self.get(r[0]) for r in self.store.rows("SELECT id FROM notes WHERE status='pending' ORDER BY created,id")]

    @locked
    def supersede(self, old_id, new_note):
        old = self.get(old_id)
        if old.status != "active":
            raise ValueError("Only active notes can be superseded")
        note = new_note.model_copy(deep=True)
        note.replaces = old_id
        return self.write_note(note)

    @locked
    def accept(self, note_id, *, expected_hash=None, expected_note_hash=None, expected_replaces_hash=None, request_key=None):
        from ..note_decisions import decide
        return decide(self, note_id, 'accept', expected_hash=expected_note_hash if expected_note_hash is not None else expected_hash,
                      expected_replaces_hash=expected_replaces_hash, request_key=request_key)

    @locked
    def reject(self, note_id, *, expected_hash=None, expected_note_hash=None, request_key=None):
        from ..note_decisions import decide
        return decide(self, note_id, 'reject', expected_hash=expected_note_hash if expected_note_hash is not None else expected_hash,
                      request_key=request_key)
