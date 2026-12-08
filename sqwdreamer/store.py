import contextlib
import fcntl
import json
import sqlite3
import time
from pathlib import Path
from .util import atomic, canonical, digest


class Store:
    def __init__(self, path,readonly=False):
        self.root = Path(path).resolve()
        self.readonly=readonly
        if readonly:
            self.db=sqlite3.connect((self.root/'state.sqlite').as_uri()+'?mode=ro',uri=True,timeout=30)
            self.db.row_factory=sqlite3.Row
            self.db.execute('PRAGMA query_only=ON')
            self.db.execute('BEGIN')
            row=self.db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            if not row or row[0]!='1':raise ValueError('unsupported database schema')
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "state.sqlite", timeout=30)
        self.db.row_factory = sqlite3.Row
        existing=self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone()
        if existing:
            version=self.db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            if not version or version[0]!='1':
                self.db.close()
                raise ValueError('unsupported database schema; backup and migration required')
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript('''BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,config TEXT NOT NULL,status TEXT NOT NULL,
            stage TEXT NOT NULL,reason TEXT,created REAL NOT NULL,used INTEGER NOT NULL DEFAULT 0,
            reserved INTEGER NOT NULL DEFAULT 0,eval_used INTEGER NOT NULL DEFAULT 0,eval_reserved INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS requests(key TEXT PRIMARY KEY,run_id TEXT NOT NULL REFERENCES runs(id),
            episode INTEGER NOT NULL,role TEXT NOT NULL,branch INTEGER NOT NULL,prompt TEXT NOT NULL,
            status TEXT NOT NULL,reserved INTEGER NOT NULL,bucket TEXT NOT NULL,reply TEXT);
        CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY,request_key TEXT NOT NULL REFERENCES requests(key),
            number INTEGER NOT NULL,status TEXT NOT NULL,started REAL NOT NULL,finished REAL,reply TEXT,error TEXT,
            UNIQUE(request_key,number));
        CREATE TABLE IF NOT EXISTS attempt_contexts(attempt_id INTEGER PRIMARY KEY REFERENCES attempts(id),payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS episodes(run_id TEXT NOT NULL REFERENCES runs(id),number INTEGER NOT NULL,
            status TEXT NOT NULL,payload TEXT NOT NULL,PRIMARY KEY(run_id,number));
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,run_id TEXT NOT NULL,time REAL NOT NULL,
            kind TEXT NOT NULL,payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(key TEXT PRIMARY KEY,run_id TEXT NOT NULL,stage TEXT NOT NULL,
            status TEXT NOT NULL,payload TEXT NOT NULL);
        ''')
        row = self.db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
        if row and row[0] != "1":
            self.db.close()
            raise ValueError("unsupported database schema; backup and migration required")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES('schema','1')")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES('extension:attempt_contexts','1')")
        self.db.commit()

    @contextlib.contextmanager
    def lock(self):
        with open(self.root / ".coordinator.lock", "a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("another coordinator owns this store") from None
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def create(self, cfg):
        rid = digest(cfg)[:20]
        from .recovery import freeze
        freeze(self.root/rid,cfg)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO runs(id,config,status,stage,created) VALUES(?,?,'planned','planned',?)", (rid, canonical(cfg), time.time()))
        atomic(self.root / rid / "config.json", cfg)
        return rid

    def run(self, rid):
        row = self.db.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        if not row:
            raise ValueError("unknown run: " + rid)
        return dict(row)

    def event(self, rid, kind, value):
        with self.db:
            self.db.execute("INSERT INTO events(run_id,time,kind,payload) VALUES(?,?,?,?)", (rid,time.time(),kind,canonical(value)))

    def deadline(self,rid):
        row=self.db.execute('SELECT value FROM meta WHERE key=?',('allocation:'+rid,)).fetchone()
        if row:return json.loads(row[0])['deadline']
        run=self.run(rid)
        return run['created']+json.loads(run['config'])['limits']['wall_seconds']

    def allocate_time(self,rid,deadline,reason):
        if deadline<=time.time():raise ValueError('execution allocation must end in the future')
        value={'deadline':deadline,'reason':reason,'granted':time.time()}
        with self.db:
            self.db.execute('INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',('allocation:'+rid,canonical(value)))
            self.db.execute("INSERT INTO events(run_id,time,kind,payload) VALUES(?,?,'execution_allocation',?)",(rid,time.time(),canonical(value)))

    def state(self, rid, stage, status="running", reason=None):
        with self.db:
            self.db.execute("UPDATE runs SET stage=?,status=?,reason=? WHERE id=?", (stage,status,reason,rid))
            self.db.execute("INSERT INTO events(run_id,time,kind,payload) VALUES(?,?,'state',?)", (rid,time.time(),canonical({"stage":stage,"status":status,"reason":reason})))

    def episode(self, rid, number):
        row = self.db.execute("SELECT * FROM episodes WHERE run_id=? AND number=?", (rid,number)).fetchone()
        return json.loads(row["payload"]) if row else None

    def save_episode(self, rid, number, value, status="collecting"):
        atomic(self.root / rid / "episodes" / f"{number:06d}.json", value)
        with self.db:
            self.db.execute("INSERT INTO episodes VALUES(?,?,?,?) ON CONFLICT(run_id,number) DO UPDATE SET status=excluded.status,payload=excluded.payload", (rid,number,status,canonical(value)))

    def episodes(self, rid):
        return [json.loads(r[0]) for r in self.db.execute("SELECT payload FROM episodes WHERE run_id=? ORDER BY number", (rid,))]

    def search(self,rid,query,limit=100,role=None):
        self.run(rid)
        if not query or not 1<=limit<=1000:raise ValueError('query required and limit must be in 1..1000')
        escaped='%'+query.replace('\\','\\\\').replace('%','\\%').replace('_','\\_')+'%'
        sql="""SELECT e.number,e.status,e.payload FROM episodes e WHERE e.run_id=? AND
          ((? IS NULL AND e.payload LIKE ? ESCAPE '\\') OR EXISTS
          (SELECT 1 FROM requests r WHERE r.run_id=e.run_id AND r.episode=e.number AND
           (? IS NULL OR r.role=?) AND (r.reply LIKE ? ESCAPE '\\' OR r.prompt LIKE ? ESCAPE '\\')))
          ORDER BY e.number LIMIT ?"""
        return [{'episode':row['number'],'status':row['status'],'question':json.loads(row['payload']).get('question')}
                for row in self.db.execute(sql,(rid,role,escaped,role,role,escaped,escaped,limit))]

    def payload(self, rid, name, value):
        atomic(self.root / rid / name, value)

    def read(self, rid, name):
        return json.loads((self.root / rid / name).read_text())

    def disk_bytes(self):
        return sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())

    def close(self):
        self.db.close()
