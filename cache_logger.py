
#Cache Logger persistent logging for all cache operations.



from __future__ import annotations
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).parent
DEFAULT_LOG_FILE = BASE_DIR / "cache_operations.log"

# Max 5 MB per file, keep 3 backups  →  up to 20 MB total
MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 3


class CacheLogger:
   

    def __init__(
        self,
        log_file: str | Path = DEFAULT_LOG_FILE,
        level: int = logging.DEBUG,
    ):
        self.log_file = Path(log_file)
        self._logger = logging.getLogger("xell.cache")
        self._logger.setLevel(level)

        # Avoid duplicate handlers if instantiated more than once
        if not self._logger.handlers:
            formatter = logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )

            # Rotating file handler
            fh = RotatingFileHandler(
                str(self.log_file),
                maxBytes=MAX_BYTES,
                backupCount=BACKUP_COUNT,
                encoding="utf-8",
            )
            fh.setLevel(level)
            fh.setFormatter(formatter)
            self._logger.addHandler(fh)

    # ── Public logging methods ───────────────────────────────────────

    def log_query(self, query: str, domain: str = ""):
        """Log an incoming query before processing."""
        domain_tag = f"[{domain}] " if domain else ""
        self._logger.info(
            f"QUERY    | {domain_tag}\"{self._trunc(query)}\""
        )

    def log_hit(
        self,
        query: str,
        similarity: float,
        latency_ms: float,
        matched_query: str = "",
    ):
        """Log a cache HIT event."""
        self._logger.info(
            f"HIT      | sim={similarity:.4f} | "
            f"latency={latency_ms:.1f}ms | "
            f"query=\"{self._trunc(query)}\" | "
            f"matched=\"{self._trunc(matched_query)}\""
        )

    def log_miss(
        self,
        query: str,
        similarity: float,
        latency_ms: float,
        provider: str = "",
    ):
        """Log a cache MISS event."""
        self._logger.info(
            f"MISS     | sim={similarity:.4f} | "
            f"latency={latency_ms:.1f}ms | "
            f"query=\"{self._trunc(query)}\" | "
            f"provider={provider}"
        )

    def log_blocked(
        self,
        query: str,
        reason: str,
        latency_ms: float,
    ):
        """Log a BLOCKED query event."""
        self._logger.warning(
            f"BLOCKED  | latency={latency_ms:.1f}ms | "
            f"query=\"{self._trunc(query)}\" | "
            f"reason=\"{reason}\""
        )

    def log_store(self, query: str):
        """Log when a new entry is stored in the cache."""
        self._logger.debug(
            f"STORE    | query=\"{self._trunc(query)}\""
        )

    def log_eviction(self, query: str):
        """Log when an entry is evicted from the cache (LRU)."""
        self._logger.debug(
            f"EVICT    | query=\"{self._trunc(query)}\""
        )

    def log_bulk_insert(self, count: int, domain: str = ""):
        """Log a bulk pre-warm insert."""
        domain_tag = f"[{domain}] " if domain else ""
        self._logger.info(
            f"BULK     | {domain_tag}{count} entries inserted"
        )

    def log_clear(self):
        """Log a full cache clear."""
        self._logger.info("CLEAR    | Cache cleared")

    def log_stats(self, stats: dict):
        """Log a stats snapshot."""
        self._logger.info(
            f"STATS    | queries={stats.get('total_queries', 0)} | "
            f"hits={stats.get('cache_hits', 0)} | "
            f"misses={stats.get('cache_misses', 0)} | "
            f"blocked={stats.get('blocked_queries', 0)} | "
            f"hit_rate={stats.get('hit_rate', 0):.1f}% | "
            f"entries={stats.get('cache_entries', 0)} | "
            f"avg_latency={stats.get('avg_latency_ms', 0):.1f}ms"
        )

    # ── Export ────────────────────────────────────────────────────────

    def export_to_excel(self, output_path: str | Path | None = None) -> Path:
        """Parse the log file and export it as a styled Excel (.xlsx) file.

        Args:
            output_path: Where to save the file. Defaults to
                         ``cache_operations.xlsx`` next to the log file.

        Returns:
            The Path to the saved Excel file.
        """
        import re
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        except ImportError:
            raise ImportError(
                "openpyxl is required for Excel export. "
                "Install it with:  pip install openpyxl"
            )

        if output_path is None:
            output_path = self.log_file.with_suffix(".xlsx")
        output_path = Path(output_path)

        # ── Parse log lines ──────────────────────────────────────────
        rows: list[dict] = []
        if self.log_file.exists():
            with open(self.log_file, "r", encoding="utf-8") as f:
                for line in f:
                    row = self._parse_log_line(line.strip())
                    if row:
                        rows.append(row)

        # ── Build workbook ───────────────────────────────────────────
        wb = Workbook()
        ws = wb.active
        ws.title = "Cache Operations Log"

        headers = ["Timestamp", "Level", "Event", "Similarity",
                    "Latency (ms)", "Query", "Detail"]

        # Header style
        header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
        header_fill = PatternFill(start_color="2F5496", end_color="2F5496",
                                  fill_type="solid")
        thin_border = Border(
            bottom=Side(style="thin", color="B4C6E7"),
        )

        for col_idx, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_idx, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

        # Event‑type row colours
        event_fills = {
            "HIT":     PatternFill(start_color="E2EFDA", end_color="E2EFDA",
                                   fill_type="solid"),
            "MISS":    PatternFill(start_color="FFF2CC", end_color="FFF2CC",
                                   fill_type="solid"),
            "BLOCKED": PatternFill(start_color="FCE4EC", end_color="FCE4EC",
                                   fill_type="solid"),
            "STORE":   PatternFill(start_color="E8EAF6", end_color="E8EAF6",
                                   fill_type="solid"),
            "EVICT":   PatternFill(start_color="F3E5F5", end_color="F3E5F5",
                                   fill_type="solid"),
        }

        for row_idx, row_data in enumerate(rows, 2):
            values = [
                row_data.get("timestamp", ""),
                row_data.get("level", ""),
                row_data.get("event", ""),
                row_data.get("similarity", ""),
                row_data.get("latency", ""),
                row_data.get("query", ""),
                row_data.get("detail", ""),
            ]
            fill = event_fills.get(row_data.get("event", ""))
            for col_idx, val in enumerate(values, 1):
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                cell.border = thin_border
                cell.font = Font(name="Calibri", size=10)
                if fill:
                    cell.fill = fill

        # Auto-fit column widths (rough estimate)
        col_widths = [20, 8, 10, 12, 12, 55, 45]
        for i, w in enumerate(col_widths, 1):
            ws.column_dimensions[chr(64 + i)].width = w

        # Freeze the header row
        ws.freeze_panes = "A2"

        wb.save(str(output_path))
        return output_path

    # ── Internal ─────────────────────────────────────────────────────

    @staticmethod
    def _parse_log_line(line: str) -> dict | None:
        """Parse a single log line into a structured dict."""
        import re
        if not line or "|" not in line:
            return None

        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            return None

        timestamp = parts[0]
        level = parts[1]
        rest = parts[2:]

        # Event is the first token of the third segment
        event = rest[0].split()[0] if rest else ""

        row: dict = {
            "timestamp": timestamp,
            "level": level,
            "event": event,
            "similarity": "",
            "latency": "",
            "query": "",
            "detail": "",
        }

        # Pull out key=value pairs from the remaining segments
        details = []
        for segment in rest:
            segment = segment.strip()
            sim_match = re.match(r"sim=([\d.]+)", segment)
            lat_match = re.match(r"latency=([\d.]+)ms", segment)
            q_match = re.match(r'query="(.+)"', segment)
            matched_match = re.match(r'matched="(.+)"', segment)
            reason_match = re.match(r'reason="(.+)"', segment)
            prov_match = re.match(r"provider=(.+)", segment)

            if sim_match:
                row["similarity"] = float(sim_match.group(1))
            elif lat_match:
                row["latency"] = float(lat_match.group(1))
            elif q_match:
                row["query"] = q_match.group(1)
            elif matched_match:
                details.append(f"matched: {matched_match.group(1)}")
            elif reason_match:
                details.append(f"reason: {reason_match.group(1)}")
            elif prov_match:
                details.append(f"provider: {prov_match.group(1)}")
            elif segment != event and not segment.startswith("["):
                # Domain-tagged or other text
                details.append(segment)

        row["detail"] = " | ".join(details) if details else ""
        return row

    @staticmethod
    def _trunc(text: str, max_len: int = 120) -> str:
        """Truncate long strings for readable log lines."""
        text = text.replace("\n", " ").strip()
        if len(text) > max_len:
            return text[:max_len] + "..."
        return text
