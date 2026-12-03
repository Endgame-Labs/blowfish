"""ParadeDB (Postgres with pg_search and pgvector): BM25 with the `|||` match operator and `pdb.score`, `halfvec` HNSW
with `<=>`, and RRF in SQL (the ParadeDB-documented CTE pattern). The boost orders by `pdb.score(id) + w * popularity`,
which ParadeDB cannot push into the index, so it scores every matching row: that is the native way to express it."""

from common import BOOST_W, HYBRID_LEG, RRF_K

BM25 = "title ||| %(t)s OR text ||| %(t)s"


class ParadeDB:
    def __init__(self, data, url, ns="docs", **_):
        self.data, self.dsn, self.table = data, url, ns
        self.threads = False

    def prepare(self, shape, i, k, hydrate, leg=HYBRID_LEG):
        t, v = self.data.qtext[i], "[" + ",".join(f"{x:.6g}" for x in self.data.q[i].tolist()) + "]"
        d, cols = self.table, ("title, text" if hydrate else "")
        sel = ", " + cols if hydrate else ""
        params = {"t": t, "v": v, "k": k, "leg": leg}
        if shape == "bm25":
            sql = f"SELECT id{sel} FROM {d} WHERE {BM25} ORDER BY pdb.score(id) DESC LIMIT %(k)s"
        elif shape == "vector":
            sql = f"SELECT id{sel} FROM {d} ORDER BY vec <=> %(v)s::halfvec LIMIT %(k)s"
        elif shape == "boost":
            sql = (f"SELECT id{sel} FROM {d} WHERE {BM25} ORDER BY pdb.score(id) + {BOOST_W} * popularity DESC "
                   f"LIMIT %(k)s")
        else:
            h = ", d.title, d.text" if hydrate else ""
            join = f"JOIN {d} d USING (id)" if hydrate else ""
            sql = (
                f"WITH bm AS (SELECT id, ROW_NUMBER() OVER (ORDER BY pdb.score(id) DESC) AS r FROM {d} "
                f"WHERE {BM25} ORDER BY pdb.score(id) DESC LIMIT %(leg)s), "
                f"sem AS (SELECT id, ROW_NUMBER() OVER (ORDER BY vec <=> %(v)s::halfvec) AS r FROM {d} "
                f"ORDER BY vec <=> %(v)s::halfvec LIMIT %(leg)s), "
                f"fused AS (SELECT id, SUM(1.0 / ({RRF_K} + r)) AS s FROM (SELECT * FROM bm UNION ALL SELECT * FROM sem) u "
                f"GROUP BY id ORDER BY s DESC LIMIT %(k)s) "
                f"SELECT f.id{h} FROM fused f {join.replace('d USING (id)', 'd ON d.id = f.id')} ORDER BY f.s DESC"
            )
        return (sql, params)

    def client(self):
        import psycopg

        return _Client(psycopg.connect(self.dsn, autocommit=True))


class _Client:
    def __init__(self, conn):
        self.conn, self.server_ms = conn, None
        conn.execute("SET hnsw.ef_search = 100")
        conn.execute("SET paradedb.planner_warnings = 'off'")

    def run(self, prepared):
        sql, params = prepared
        return [r[0] for r in self.conn.execute(sql, params, prepare=True).fetchall()]
