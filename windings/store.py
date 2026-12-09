"""Adding the collections to a copy of an object store, tagged, so the fitter can select them."""
import json
import tempfile
import uuid
from pathlib import Path

NAMESPACE = uuid.UUID('6f1c2b9e-0d7a-4c39-9a51-2f0b8f4d3e11')   # collection ids: uuid5 of this and the work folder's name


def add(work, store_path, level, tag='auto-windings', chunk=2000):
    """ingest work/relative_windings.json into the store at store_path (a copy: it is written in place), in chunks of
    `chunk` collections (one large ingest slows down with every collection it holds), each tagged `tag`. A collection's id
    comes from the work folder's name and its place in the file, so a second run adds nothing: it goes on where an
    interrupted run stopped."""
    import vc_object_store as vcos
    work = Path(work)
    doc = json.loads((work / 'relative_windings.json').read_text())
    store = vcos.ObjectStore.open(str(store_path), author='windings')
    volume = next(iter(store.objects_by_kind('surface')))['meta']['coordinates']['volume_uuid']
    space = str(uuid.uuid5(NAMESPACE, work.name))
    ids, added = list(doc['collections']), []
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        for n in range(0, len(ids), chunk):
            part = Path(tmp) / f'part_{n // chunk:04d}.json'
            part.write_text(json.dumps(dict(doc, collections={k: doc['collections'][k] for k in ids[n:n + chunk]})))
            rep = store.ingest_geometry_source('point_collection', str(part), uuid_namespace=space,
                                               coordinate_context={'volume_uuid': volume, 'scale_factor': 1 / 2 ** level})
            again = not rep['uuids'] and len(rep['existing']) == len(ids[n:n + chunk])   # put in by an earlier, interrupted run
            if rep['fatal_error'] or (rep['problems'] and not again):
                raise SystemExit(f'ingest refused: {rep["fatal_error"] or rep["problems"][:5]}')
            uuids = rep['existing'] if again else rep['uuids']
            with store.write() as w:     # a record is replaced whole: keep its name and meta, add the tag
                for u in uuids:
                    r = store.object(u)
                    if tag not in r['tags']:
                        w.upsert_object({k: r[k] for k in ('uuid', 'kind', 'name', 'meta')} | {'tags': sorted(set(r['tags']) | {tag})})
            rep['uuids'] = uuids
            added += rep['uuids']
            print(f'{len(added):,} / {len(ids):,} collections in', flush=True)
    return len(added)
