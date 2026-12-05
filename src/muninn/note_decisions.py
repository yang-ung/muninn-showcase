"""Crash-recoverable multi-file Vault decisions; conflicting edits are preserved."""
import hashlib
import fcntl
import json
import os
import re
import sqlite3
from pathlib import Path
from uuid import uuid4

from .store import now


class NoteConflict(ValueError):
    status_code = 409


class DecisionBusy(ValueError):
    status_code = 409


def digest(raw):
    return hashlib.sha256(raw).hexdigest() if raw is not None else None


def _path(home, relative):
    root = Path(home) / 'vault'
    if not isinstance(relative, str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise NoteConflict('Decision path must be relative to vault')
    path = root / relative
    cursor = root
    for part in Path(relative).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise NoteConflict('Decision path contains a symlink')
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise NoteConflict('Decision path escapes vault')
    return path


def _read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _index_changes(db, home, changes):
    from .vault import parse_note
    # Delete old representations before inserting new ones (pending -> active changes paths).
    ids = {entry['note_id'] for entry in changes}
    for identifier in ids:
        for table, key in (('notes', 'id'), ('notes_fts', 'id'), ('edges', 'src'), ('note_vectors', 'note_id')):
            db.execute(f'DELETE FROM {table} WHERE {key}=?', (identifier,))
    for entry in changes:
        if entry['after'] is None:
            continue
        path = _path(home, entry['path'])
        raw = path.read_bytes()
        if digest(raw) != entry['after_hash']:
            raise NoteConflict('File changed before index commit')
        note = parse_note(raw.decode('utf-8'))
        db.execute('INSERT INTO notes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                   (note.id, str(path), note.type, note.scope, note.status, note.title, note.body, note.created,
                    note.updated, digest(raw), note.superseded_by, path.stat().st_mtime_ns, note.model_dump_json()))
        db.execute('INSERT INTO notes_fts(id,title,body) VALUES(?,?,?)', (note.id, note.title, note.body))
        import re
        edges = {(relation.target, relation.type) for relation in note.relations}
        edges.update((target, 'links_to') for target in re.findall(r'\[\[([\w-]+)(?:\|[^\]]*)?\]\]', note.body))
        if note.superseded_by:
            edges.add((note.superseded_by, 'superseded_by'))
        db.executemany('INSERT OR IGNORE INTO edges VALUES(?,?,?)', [(note.id, target, kind) for target, kind in edges])


def _apply(home, store, identifier):
    # The kernel releases this claim on process death; another live server cannot replay it.
    if not isinstance(identifier, str) or not re.fullmatch(r'nd-[a-f0-9]{32}', identifier):
        raise NoteConflict('Invalid decision identity')
    directory = Path(home) / '.note-decision-locks'
    if directory.is_symlink():
        raise NoteConflict('Decision lock directory cannot be a symlink')
    directory.mkdir(exist_ok=True, mode=0o700)
    fd = os.open(directory / (identifier + '.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a+b') as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DecisionBusy('Memory decision is currently executing') from error
        return _apply_owned(home, store, identifier)


def _apply_owned(home, store, identifier):
    row = store.rows('SELECT * FROM note_decisions WHERE id=?', (identifier,))[0]
    changes = json.loads(row['changes_json'])
    if row['status'] == 'committed':
        return json.loads(row['result_json'])
    if row['status'] == 'conflict':
        raise NoteConflict(row['error'] or 'Decision conflict needs review')
    try:
        # Verify every file before making more progress. Recovery accepts exactly before or after.
        for entry in changes:
            raw = _read(_path(home, entry['path']))
            if digest(raw) not in (entry['before_hash'], entry['after_hash']):
                raise NoteConflict('External edit conflicts with decision: ' + entry['path'])
        store.execute("UPDATE note_decisions SET status='applying' WHERE id=? AND status='prepared'", (identifier,))
        for entry in changes:
            path = _path(home, entry['path'])
            current = digest(_read(path))
            if current == entry['after_hash']:
                continue
            if current != entry['before_hash']:
                raise NoteConflict('File changed while applying decision: ' + entry['path'])
            if entry['after'] is None:
                path.unlink(missing_ok=True)
            else:
                _atomic(path, entry['after'].encode())
        with store.transaction() as db:
            _index_changes(db, home, changes)
            result = {'note_id': row['note_id'], 'decision': row['decision'], 'decision_id': identifier}
            db.execute("UPDATE note_decisions SET status='committed',finished=?,result_json=?,error=NULL WHERE id=?",
                       (now(), json.dumps(result), identifier))
            db.execute('DELETE FROM note_decision_claims WHERE decision_id=?', (identifier,))
        return result
    except NoteConflict as error:
        # Journal keeps both original and proposed contents; leave claims to hide partial state.
        store.execute("UPDATE note_decisions SET status='conflict',finished=?,error=? WHERE id=?", (now(), str(error), identifier))
        raise
    # I/O errors retain applying/prepared and claims, allowing exact hash-based recovery.


def decide(vault, note_id, decision, *, expected_hash=None, expected_replaces_hash=None, request_key=None):
    from .vault import render_note
    if decision not in ('accept', 'reject'):
        raise ValueError('Invalid memory decision')
    key = request_key or 'legacy-' + uuid4().hex
    if not isinstance(key, str) or not key or len(key) > 200:
        raise ValueError('Invalid memory decision request key')
    request = json.dumps({'decision': decision, 'expected_hash': expected_hash, 'expected_replaces_hash': expected_replaces_hash}, sort_keys=True)
    input_digest = digest(request.encode())
    with vault.lock:
        previous = vault.store.rows('SELECT * FROM note_decisions WHERE note_id=? AND request_key=?', (note_id, key))
        if previous:
            if previous[0]['input_hash'] != input_digest:
                raise NoteConflict('Memory request key was used with different input')
            _apply(vault.home, vault.store, previous[0]['id'])
            return vault.get(note_id)
        note = vault.get(note_id)
        if note.status != 'pending':
            raise ValueError('Only pending notes can be ' + ('accepted' if decision == 'accept' else 'rejected'))
        rows = vault.store.rows('SELECT path FROM notes WHERE id=?', (note_id,))
        raw = Path(rows[0]['path']).read_bytes()
        if expected_hash is not None and expected_hash != digest(raw):
            raise NoteConflict('Note changed since it was displayed')
        replacements = [vault.get(note.replaces)] if decision == 'accept' and note.replaces else []
        if any(old.status != 'active' for old in replacements):
            raise NoteConflict('Replacement target is no longer active')
        if replacements and expected_replaces_hash is not None:
            target_path = vault.store.rows('SELECT path FROM notes WHERE id=?', (replacements[0].id,))[0]['path']
            if digest(Path(target_path).read_bytes()) != expected_replaces_hash:
                raise NoteConflict('Replacement target changed since it was displayed')
        note.status, note.updated = ('active' if decision == 'accept' else 'rejected'), now()
        if decision == 'accept':
            note.replaces = None
        for old in replacements:
            old.status, old.superseded_by, old.updated = 'superseded', note.id, now()
        updates = [note, *replacements]
        paths = {}
        expected_files = {}
        for updated in updates:
            indexed = vault.store.rows('SELECT path FROM notes WHERE id=?', (updated.id,))[0]
            old_path = Path(indexed['path'])
            new_path = vault.path_for(updated)
            for path in (old_path, new_path):
                relative = str(path.relative_to(vault.root))
                safe_path = _path(vault.home, relative)
                before = _read(safe_path)
                expected_files[relative] = digest(before)
                if path == new_path and new_path != old_path and before is not None:
                    raise NoteConflict('Destination already exists: ' + relative)
                paths[relative] = {'path': relative, 'note_id': updated.id, 'before': before.decode() if before else None,
                                   'before_hash': digest(before), 'after': None, 'after_hash': None}
            relative = str(new_path.relative_to(vault.root))
            text = render_note(updated)
            paths[relative]['after'], paths[relative]['after_hash'] = text, digest(text.encode())
        identifier = 'nd-' + uuid4().hex
        with vault.store.transaction() as db:
            # DB claim blocks another decision, index publication, and search exposure.
            for updated in updates:
                try:
                    db.execute('INSERT INTO note_decision_claims(note_id,decision_id) VALUES(?,?)', (updated.id, identifier))
                except sqlite3.IntegrityError as error:
                    raise NoteConflict('A decision already owns this note') from error
            for relative, expected in expected_files.items():
                if digest(_read(_path(vault.home, relative))) != expected:
                    raise NoteConflict('Note changed before decision was claimed')
            db.execute('INSERT INTO note_decisions(id,note_id,decision,request_key,input_hash,status,changes_json,created) VALUES(?,?,?,?,?,?,?,?)',
                       (identifier, note_id, decision, key, input_digest, 'prepared', json.dumps(list(paths.values()), ensure_ascii=False), now()))
        _apply(vault.home, vault.store, identifier)
        return vault.get(note_id)


def recover_decisions(home, store):
    report = {'committed': [], 'conflicts': [], 'errors': [], 'attached': []}
    with store.lock:
        for row in store.rows("SELECT id FROM note_decisions WHERE status IN ('prepared','applying') ORDER BY created,id"):
            try:
                _apply(home, store, row['id'])
                report['committed'].append(row['id'])
            except DecisionBusy:
                report['attached'].append(row['id'])
            except NoteConflict:
                report['conflicts'].append(row['id'])
            except OSError as error:
                report['errors'].append({'id': row['id'], 'error': str(error)})
    report['conflicts'] = list(dict.fromkeys(report['conflicts'] + [row[0] for row in store.rows("SELECT id FROM note_decisions WHERE status='conflict'")]))
    return report
