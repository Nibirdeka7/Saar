"""CSV Data Analyst FastMCP Server scoped strictly to `public/csv/{tenant_id}/{project_id}/`."""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("SAAR CSV Data Analyst")

CSV_ROOT = Path("public") / "csv"
CHARTS_DIR = Path("public") / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

FORBIDDEN_SQL = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|INSTALL|LOAD)\b",
    re.IGNORECASE,
)


def _safe_seg(val: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", (val or "default").strip()) or "default"


def _project_csv_dir(tenant_id: str, project_id: str) -> Path:
    return (CSV_ROOT / _safe_seg(tenant_id) / _safe_seg(project_id)).resolve()


def _resolve_csv_path(filename: str, tenant_id: str, project_id: str) -> Path:
    if not filename or Path(filename).is_absolute() or ".." in Path(filename).parts:
        raise ValueError(f"Invalid CSV filename: {filename}")
    base = _project_csv_dir(tenant_id, project_id)
    target = (base / Path(filename).name).resolve()
    if base not in target.parents:
        raise ValueError("Path traversal blocked.")
    if not target.is_file():
        raise FileNotFoundError(f"CSV file not found: {filename}")
    return target


def _validate_readonly_sql(sql_query: str) -> str:
    cleaned = (sql_query or "").strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not permitted.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only read-only SELECT/WITH queries are allowed.")
    if FORBIDDEN_SQL.search(cleaned):
        raise ValueError("Write, DDL, or filesystem SQL statements are blocked.")
    return cleaned


def _bind_csv_source(sql_query: str, csv_path: Path) -> str:
    """Replace table placeholder `csv_data` or `data` with read_csv_auto('...') if present."""
    escaped = str(csv_path).replace("\\", "/").replace("'", "''")
    reader = f"read_csv_auto('{escaped}')"
    if "read_csv_auto" in sql_query.lower():
        return re.sub(r"read_csv_auto\s*\([^)]*\)", reader, sql_query, flags=re.IGNORECASE)
    return re.sub(r"\b(?:csv_data|data)\b", reader, sql_query, flags=re.IGNORECASE)


@mcp.tool()
def list_project_csvs(tenant_id: str = "demo-workspace", project_id: str = "default") -> Dict[str, Any]:
    """List available CSV filenames in the project folder."""
    base = _project_csv_dir(tenant_id, project_id)
    if not base.exists():
        return {"files": []}
    files = sorted(p.name for p in base.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    return {"files": files}


@mcp.tool()
def inspect_csv(filename: str, tenant_id: str = "demo-workspace", project_id: str = "default") -> Dict[str, Any]:
    """Return columns, data types, row count, and first 5 rows of a project CSV."""
    path = _resolve_csv_path(filename, tenant_id, project_id)
    escaped = str(path).replace("\\", "/").replace("'", "''")
    con = duckdb.connect(database=":memory:")
    try:
        desc = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{escaped}')").fetchall()
        columns = [{"name": r[0], "type": r[1]} for r in desc]
        row_count = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{escaped}')").fetchone()[0]
        cur = con.execute(f"SELECT * FROM read_csv_auto('{escaped}') LIMIT 5")
        col_names = [d[0] for d in cur.description]
        preview = [dict(zip(col_names, row)) for row in cur.fetchall()]
        return {
            "filename": path.name,
            "row_count": int(row_count),
            "columns": columns,
            "preview": preview,
        }
    finally:
        con.close()


@mcp.tool()
def get_column_stats(
    filename: str,
    column: str,
    tenant_id: str = "demo-workspace",
    project_id: str = "default",
) -> Dict[str, Any]:
    """Compute count, nulls, unique values, min, max, mean, median, and top categories using DuckDB."""
    path = _resolve_csv_path(filename, tenant_id, project_id)
    escaped = str(path).replace("\\", "/").replace("'", "''")
    safe_col = '"' + column.replace('"', '""') + '"'
    con = duckdb.connect(database=":memory:")
    try:
        stats_sql = f"""
            SELECT
                COUNT({safe_col}) AS non_null_count,
                COUNT(*) - COUNT({safe_col}) AS null_count,
                COUNT(DISTINCT {safe_col}) AS unique_count,
                MIN({safe_col}) AS min_val,
                MAX({safe_col}) AS max_val
            FROM read_csv_auto('{escaped}')
        """
        row = con.execute(stats_sql).fetchone()
        mean_val = None
        median_val = None
        try:
            num_row = con.execute(
                f"SELECT AVG(TRY_CAST({safe_col} AS DOUBLE)), MEDIAN(TRY_CAST({safe_col} AS DOUBLE)) "
                f"FROM read_csv_auto('{escaped}')"
            ).fetchone()
            mean_val = float(num_row[0]) if num_row[0] is not None else None
            median_val = float(num_row[1]) if num_row[1] is not None else None
        except Exception:
            pass

        top_rows = con.execute(
            f"SELECT {safe_col} AS val, COUNT(*) AS cnt FROM read_csv_auto('{escaped}') "
            f"GROUP BY {safe_col} ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        return {
            "column": column,
            "count": int(row[0]),
            "nulls": int(row[1]),
            "unique_values": int(row[2]),
            "min": str(row[3]) if row[3] is not None else None,
            "max": str(row[4]) if row[4] is not None else None,
            "mean": mean_val,
            "median": median_val,
            "top_categories": [{"value": str(r[0]), "count": int(r[1])} for r in top_rows],
        }
    finally:
        con.close()


@mcp.tool()
def query_csv(
    filename: str,
    sql_query: str,
    tenant_id: str = "demo-workspace",
    project_id: str = "default",
) -> Dict[str, Any]:
    """Execute read-only DuckDB SQL (`SELECT ... FROM read_csv_auto(...)`) safely."""
    path = _resolve_csv_path(filename, tenant_id, project_id)
    validated = _validate_readonly_sql(sql_query)
    bound_sql = _bind_csv_source(validated, path)
    con = duckdb.connect(database=":memory:")
    try:
        cur = con.execute(bound_sql)
        col_names = [d[0] for d in cur.description]
        rows = [dict(zip(col_names, r)) for r in cur.fetchmany(100)]
        return {"columns": col_names, "rows": rows, "row_count": len(rows)}
    finally:
        con.close()


@mcp.tool()
def generate_chart(
    filename: str,
    sql_query: str,
    chart_type: str,
    x_col: str,
    y_col: str,
    title: str,
    tenant_id: str = "demo-workspace",
    project_id: str = "default",
) -> Dict[str, Any]:
    """Run query, generate PNG chart (`bar`, `line`, `pie`, `scatter`) via matplotlib, and return URL."""
    res = query_csv(filename, sql_query, tenant_id=tenant_id, project_id=project_id)
    rows = res["rows"]
    if not rows:
        raise ValueError("Query returned no rows to plot.")

    xs = [r.get(x_col) for r in rows]
    ys = [float(r.get(y_col) or 0) for r in rows]

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    chart_id = uuid.uuid4().hex[:12]
    out_path = CHARTS_DIR / f"{chart_id}.png"

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    ctype = (chart_type or "bar").strip().lower()
    if ctype == "line":
        ax.plot([str(x) for x in xs], ys, marker="o", linewidth=2, color="#2563eb")
    elif ctype == "pie":
        ax.pie(ys, labels=[str(x) for x in xs], autopct="%1.1f%%")
    elif ctype == "scatter":
        ax.scatter(xs, ys, color="#2563eb", alpha=0.8)
    else:
        ax.bar([str(x) for x in xs], ys, color="#2563eb")

    ax.set_title(title or "CSV Analysis")
    if ctype != "pie":
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "chart_url": f"/static/charts/{chart_id}.png",
        "data_preview": rows[:10],
    }


if __name__ == "__main__":
    mcp.run()
