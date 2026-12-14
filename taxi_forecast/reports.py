"""Small helpers for writing Markdown reports (no extra dependencies)."""
import pandas as pd


def markdown_table(df, formats=None, index=False):
    formats = formats or {}
    if index:
        df = df.reset_index().rename(columns={"index": ""})
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |",
             "|" + "|".join("---" for _ in df.columns) + "|"]
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            value = row[col]
            if col in formats and pd.notna(value):
                cells.append(formats[col].format(value))
            elif isinstance(value, float):
                cells.append(f"{value:,.2f}")
            elif isinstance(value, pd.Timestamp):
                cells.append(f"{value:%Y-%m-%d}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, title, sections):
    """sections: list of (heading, markdown body)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"# {title}", "_Generated automatically; rerun the scripts to update._"]
    for heading, body in sections:
        parts += [f"## {heading}", body]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
