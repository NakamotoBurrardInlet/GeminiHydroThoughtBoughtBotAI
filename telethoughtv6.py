from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sqlite3
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from scipy.signal import welch
from skyfield.api import Loader, load_constellation_map, position_of_radec, wgs84

DEFAULT_LOG_FILE = Path("telemetry.log")
DEFAULT_MCCOS_FILE = Path("telemetry.mccos")
DEFAULT_DB_FILE = Path("telemetry.db")
DEFAULT_ENV_FILE = Path(".env")

PREFERRED_GEMINI_MODELS: Tuple[str, ...] = (
    "gemini-4-hydrogen",
)

API_VERSIONS_TO_PROBE: Tuple[str, ...] = ("v1beta", "v1")

CONSTELLATION_NAMES: Dict[str, str] = {
    "And": "Andromeda", "Ant": "Antlia", "Aps": "Apus", "Aqr": "Aquarius",
    "Aql": "Aquila", "Ara": "Ara", "Ari": "Aries", "Aur": "Auriga",
    "Boo": "Bootes", "Cae": "Caelum", "Cam": "Camelopardalis", "Cnc": "Cancer",
    "CVn": "Canes Venatici", "CMa": "Canis Major", "CMi": "Canis Minor",
    "Cap": "Capricornus", "Car": "Carina", "Cas": "Cassiopeia", "Cen": "Centaurus",
    "Cep": "Cepheus", "Cet": "Cetus", "Cha": "Chamaeleon", "Cir": "Circinus",
    "Col": "Columba", "Com": "Coma Berenices", "CrA": "Corona Australis",
    "CrB": "Corona Borealis", "Crv": "Corvus", "Crt": "Crater", "Cru": "Crux",
    "Cyg": "Cygnus", "Del": "Delphinus", "Dor": "Dorado", "Dra": "Draco",
    "Equ": "Equuleus", "Eri": "Eridanus", "For": "Fornax", "Gem": "Gemini",
    "Gru": "Grus", "Her": "Hercules", "Hor": "Horologium", "Hya": "Hydra",
    "Hyi": "Hydrus", "Ind": "Indus", "Lac": "Lacerta", "Leo": "Leo",
    "LMi": "Leo Minor", "Lep": "Lepus", "Lib": "Libra", "Lup": "Lupus",
    "Lyn": "Lynx", "Lyr": "Lyra", "Men": "Mensa", "Mic": "Microscopium",
    "Mon": "Monoceros", "Mus": "Musca", "Nor": "Norma", "Oct": "Octans",
    "Oph": "Ophiuchus", "Ori": "Orion", "Pav": "Pavo", "Peg": "Pegasus",
    "Per": "Perseus", "Phe": "Phoenix", "Pic": "Pictor", "Psc": "Pisces",
    "PsA": "Piscis Austrinus", "Pup": "Puppis", "Pyx": "Pyxis", "Ret": "Reticulum",
    "Sge": "Sagitta", "Sgr": "Sagittarius", "Sco": "Scorpius", "Scl": "Sculptor",
    "Sct": "Scutum", "Ser": "Serpens", "Sex": "Sextans", "Tau": "Taurus",
    "Tel": "Telescopium", "Tri": "Triangulum", "Tuc": "Tucana", "UMa": "Ursa Major",
    "UMi": "Ursa Minor", "Vel": "Vela", "Vir": "Virgo", "Vol": "Volans",
    "Vul": "Vulpecula",
}

logger = logging.getLogger("telemetry_pipeline")


def mask_secret(secret: Optional[str]) -> str:
    if not secret:
        return "<none>"
    if len(secret) <= 10:
        return "***"
    return f"{secret[:6]}...{secret[-4:]}"


def load_dotenv_file(
    env_path: Path = DEFAULT_ENV_FILE,
    override_existing: bool = True,
) -> Dict[str, str]:
    """Loads KEY=VALUE pairs from .env; overrides stale shell vars by default."""
    loaded: Dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if not key:
                continue
            loaded[key] = val
            if override_existing or key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        logger.debug("Could not read %s: %s", env_path, exc)
    return loaded


def resolve_api_key(
    explicit_key: Optional[str] = None,
    env_path: Path = DEFAULT_ENV_FILE,
    override_env: bool = True,
) -> Tuple[Optional[str], str]:
    """Resolves API key and reports which source supplied it."""
    dotenv_vars = load_dotenv_file(env_path=env_path, override_existing=override_env)

    if explicit_key and explicit_key.strip():
        return explicit_key.strip(), "cli:--api-key"

    for var_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var_name, "").strip()
        if val:
            src = f".env:{var_name}" if var_name in dotenv_vars else f"env:{var_name}"
            return val, src

    return None, "none"


def configure_logging(log_path: Path) -> None:
    """Configures dual console and file logging in UTF-8."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ---------------------------------------------------------------------------
# 1. Validated Data Contracts (Pydantic)
# ---------------------------------------------------------------------------

class BandPowerReading(BaseModel):
    timestamp_utc: datetime
    channel: str
    theta_hz_4_7: float = Field(default=0.0, ge=0.0)
    alpha_hz_8_12: float = Field(ge=0.0)
    beta_hz_13_30: float = Field(ge=0.0)
    gamma_hz_31_45: float = Field(default=0.0, ge=0.0)
    alpha_beta_ratio: float = Field(ge=0.0)
    dominant_band: str


class SatellitePassState(BaseModel):
    timestamp_utc: datetime
    satellite_name: str
    altitude_deg: float
    azimuth_deg: float
    distance_km: float = Field(gt=0.0)
    range_rate_km_s: float = Field(default=0.0)
    constellation_code: str
    constellation_name: str
    above_horizon: bool

    @field_validator("azimuth_deg")
    @classmethod
    def normalize_azimuth(cls, value: float) -> float:
        return value % 360.0


class AIThoughtAssessment(BaseModel):
    timestamp_utc: datetime
    model_used: str
    thinking_level: str
    thought_bought: bool = True
    thought_processed: bool = False
    processing_status: str = "unprocessed"
    alert_level: str = "NORMAL"
    anomaly_detected: bool = False
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    recommended_action: str = "CONTINUE_MONITORING"
    thought_summary: str = ""
    processed_conclusion: str = ""


class PipelineFrame(BaseModel):
    sequence_id: int = Field(ge=0)
    eeg_features: List[BandPowerReading]
    orbital_states: List[SatellitePassState]
    ai_thought: Optional[AIThoughtAssessment] = None


# ---------------------------------------------------------------------------
# 2. Persistence Sink (.mccos + .db) with Schema Migration
# ---------------------------------------------------------------------------

class TelemetryStorage:
    """Persists main-loop frames to a .mccos JSONL stream and a SQLite .db file."""

    def __init__(self, mccos_path: Path, db_path: Path) -> None:
        self.mccos_path = mccos_path
        self.db_path = db_path
        self.mccos_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()

    def _ensure_columns(self, table: str, column_defs: Dict[str, str]) -> None:
        existing = {
            row[1] for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_type in column_defs.items():
            if col_name not in existing:
                self.conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type};"
                )

    def _init_db(self) -> None:
        with self.conn:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_frames (
                    sequence_id INTEGER PRIMARY KEY,
                    recorded_at_utc TEXT NOT NULL,
                    eeg_count INTEGER NOT NULL,
                    orbital_count INTEGER NOT NULL,
                    visible_sat_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._ensure_columns(
                "telemetry_frames",
                {"visible_sat_count": "INTEGER NOT NULL DEFAULT 0"},
            )

            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eeg_band_power (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sequence_id INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    theta_hz_4_7 REAL NOT NULL DEFAULT 0.0,
                    alpha_hz_8_12 REAL NOT NULL,
                    beta_hz_13_30 REAL NOT NULL,
                    gamma_hz_31_45 REAL NOT NULL DEFAULT 0.0,
                    alpha_beta_ratio REAL NOT NULL DEFAULT 0.0,
                    dominant_band TEXT NOT NULL,
                    FOREIGN KEY (sequence_id) REFERENCES telemetry_frames(sequence_id)
                )
                """
            )
            self._ensure_columns(
                "eeg_band_power",
                {
                    "theta_hz_4_7": "REAL NOT NULL DEFAULT 0.0",
                    "gamma_hz_31_45": "REAL NOT NULL DEFAULT 0.0",
                    "alpha_beta_ratio": "REAL NOT NULL DEFAULT 0.0",
                },
            )

            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS satellite_pass_states (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sequence_id INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    satellite_name TEXT NOT NULL,
                    altitude_deg REAL NOT NULL,
                    azimuth_deg REAL NOT NULL,
                    distance_km REAL NOT NULL,
                    range_rate_km_s REAL NOT NULL DEFAULT 0.0,
                    constellation_code TEXT NOT NULL,
                    constellation_name TEXT NOT NULL DEFAULT '',
                    above_horizon INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (sequence_id) REFERENCES telemetry_frames(sequence_id)
                )
                """
            )
            self._ensure_columns(
                "satellite_pass_states",
                {
                    "range_rate_km_s": "REAL NOT NULL DEFAULT 0.0",
                    "constellation_name": "TEXT NOT NULL DEFAULT ''",
                    "above_horizon": "INTEGER NOT NULL DEFAULT 0",
                },
            )

            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_thought_assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sequence_id INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    thinking_level TEXT NOT NULL,
                    thought_bought INTEGER NOT NULL DEFAULT 1,
                    thought_processed INTEGER NOT NULL DEFAULT 0,
                    processing_status TEXT NOT NULL,
                    alert_level TEXT NOT NULL,
                    anomaly_detected INTEGER NOT NULL DEFAULT 0,
                    confidence_score REAL NOT NULL DEFAULT 0.0,
                    recommended_action TEXT NOT NULL,
                    thought_summary TEXT NOT NULL,
                    processed_conclusion TEXT NOT NULL,
                    FOREIGN KEY (sequence_id) REFERENCES telemetry_frames(sequence_id)
                )
                """
            )
            self._ensure_columns(
                "ai_thought_assessments",
                {"confidence_score": "REAL NOT NULL DEFAULT 0.0"},
            )

    def get_next_sequence_id(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(sequence_id), -1) + 1 FROM telemetry_frames"
        ).fetchone()
        return int(row[0]) if row else 0

    def write_frame(self, frame: PipelineFrame) -> None:
        frame_ts = datetime.now(timezone.utc).isoformat()
        visible_count = sum(1 for s in frame.orbital_states if s.above_horizon)

        eeg_rows = [
            (
                frame.sequence_id,
                r.timestamp_utc.isoformat(),
                r.channel,
                r.theta_hz_4_7,
                r.alpha_hz_8_12,
                r.beta_hz_13_30,
                r.gamma_hz_31_45,
                r.alpha_beta_ratio,
                r.dominant_band,
            )
            for r in frame.eeg_features
        ]
        sat_rows = [
            (
                frame.sequence_id,
                s.timestamp_utc.isoformat(),
                s.satellite_name,
                s.altitude_deg,
                s.azimuth_deg,
                s.distance_km,
                s.range_rate_km_s,
                s.constellation_code,
                s.constellation_name,
                1 if s.above_horizon else 0,
            )
            for s in frame.orbital_states
        ]

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO telemetry_frames (
                    sequence_id, recorded_at_utc, eeg_count, orbital_count, visible_sat_count
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    frame.sequence_id,
                    frame_ts,
                    len(eeg_rows),
                    len(sat_rows),
                    visible_count,
                ),
            )
            if eeg_rows:
                self.conn.executemany(
                    """
                    INSERT INTO eeg_band_power (
                        sequence_id, timestamp_utc, channel, theta_hz_4_7, alpha_hz_8_12,
                        beta_hz_13_30, gamma_hz_31_45, alpha_beta_ratio, dominant_band
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    eeg_rows,
                )
            if sat_rows:
                self.conn.executemany(
                    """
                    INSERT INTO satellite_pass_states (
                        sequence_id, timestamp_utc, satellite_name, altitude_deg, azimuth_deg,
                        distance_km, range_rate_km_s, constellation_code, constellation_name,
                        above_horizon
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    sat_rows,
                )
            if frame.ai_thought is not None:
                t = frame.ai_thought
                self.conn.execute(
                    """
                    INSERT INTO ai_thought_assessments (
                        sequence_id, timestamp_utc, model_used, thinking_level,
                        thought_bought, thought_processed, processing_status,
                        alert_level, anomaly_detected, confidence_score,
                        recommended_action, thought_summary, processed_conclusion
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        frame.sequence_id,
                        t.timestamp_utc.isoformat(),
                        t.model_used,
                        t.thinking_level,
                        1 if t.thought_bought else 0,
                        1 if t.thought_processed else 0,
                        t.processing_status,
                        t.alert_level,
                        1 if t.anomaly_detected else 0,
                        t.confidence_score,
                        t.recommended_action,
                        t.thought_summary,
                        t.processed_conclusion,
                    ),
                )

        record = json.loads(frame.model_dump_json())
        with self.mccos_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self.conn.close()


# ---------------------------------------------------------------------------
# 3. EEG Signal Processing Module (MNE + SciPy)
# ---------------------------------------------------------------------------

class EEGFeatureExtractor:
    """Extracts multi-band spectral power from MNE Raw objects via Welch PSD."""

    def __init__(self, sfreq: float = 250.0, ch_names: List[str] | None = None) -> None:
        self.sfreq = sfreq
        self.ch_names = ch_names or ["Fp1", "Fp2", "C3", "C4", "Oz"]
        self.info = mne.create_info(ch_names=self.ch_names, sfreq=self.sfreq, ch_types="eeg")

    def build_synthetic_raw(self, duration_sec: float = 4.0, seed: int = 42) -> mne.io.RawArray:
        """Creates a synthetic multi-channel EEG recording with dynamic oscillatory components."""
        rng = np.random.default_rng(seed)
        n_samples = int(self.sfreq * duration_sec)
        times = np.arange(n_samples) / self.sfreq

        theta_amp = 3e-6 + 1e-6 * np.sin(seed * 0.2)
        alpha_amp = 12e-6 + 5e-6 * np.sin(seed * 0.4)
        beta_amp = 4e-6 + 2e-6 * np.cos(seed * 0.3)
        gamma_amp = 1.5e-6 + 0.5e-6 * np.cos(seed * 0.5)

        composite_signal = (
            theta_amp * np.sin(2.0 * np.pi * 6.0 * times)
            + alpha_amp * np.sin(2.0 * np.pi * 10.0 * times)
            + beta_amp * np.sin(2.0 * np.pi * 20.0 * times)
            + gamma_amp * np.sin(2.0 * np.pi * 38.0 * times)
        )
        noise = rng.normal(loc=0.0, scale=4e-6, size=(len(self.ch_names), n_samples))
        data = noise + composite_signal[None, :]

        raw = mne.io.RawArray(data, self.info, verbose="ERROR")
        raw.filter(l_freq=1.0, h_freq=45.0, verbose="ERROR")
        return raw

    @staticmethod
    def _band_mean_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
        mask = (freqs >= low) & (freqs <= high)
        if not np.any(mask):
            return 0.0
        return float(np.mean(psd[mask]))

    def extract_band_powers(self, raw: mne.io.RawArray) -> List[BandPowerReading]:
        data = raw.get_data()
        now = datetime.now(timezone.utc)
        readings: List[BandPowerReading] = []

        nperseg = min(int(self.sfreq * 2), data.shape[1])
        for idx, ch_name in enumerate(raw.ch_names):
            freqs, psd = welch(data[idx], fs=self.sfreq, nperseg=nperseg)
            theta_pwr = self._band_mean_power(freqs, psd, 4.0, 7.0)
            alpha_pwr = self._band_mean_power(freqs, psd, 8.0, 12.0)
            beta_pwr = self._band_mean_power(freqs, psd, 13.0, 30.0)
            gamma_pwr = self._band_mean_power(freqs, psd, 31.0, 45.0)
            ratio = alpha_pwr / beta_pwr if beta_pwr > 0.0 else 0.0

            candidates = {
                "theta (4-7 Hz)": theta_pwr,
                "alpha (8-12 Hz)": alpha_pwr,
                "beta (13-30 Hz)": beta_pwr,
                "gamma (31-45 Hz)": gamma_pwr,
            }
            dominant = max(candidates.items(), key=lambda kv: kv[1])[0]

            readings.append(
                BandPowerReading(
                    timestamp_utc=now,
                    channel=ch_name,
                    theta_hz_4_7=theta_pwr,
                    alpha_hz_8_12=alpha_pwr,
                    beta_hz_13_30=beta_pwr,
                    gamma_hz_31_45=gamma_pwr,
                    alpha_beta_ratio=ratio,
                    dominant_band=dominant,
                )
            )
        return readings


# ---------------------------------------------------------------------------
# 4. Orbital & Constellation Tracking Module (Skyfield)
# ---------------------------------------------------------------------------

class OrbitalTracker:
    """Computes satellite topocentric passes, range rate, and constellation lookups."""

    def __init__(
        self,
        lat_deg: float = 49.2827,
        lon_deg: float = -123.1207,
        elevation_m: float = 50.0,
        sat_limit: int = 5,
        data_dir: str = "./skyfield_data",
    ) -> None:
        self.sat_limit = max(1, sat_limit)
        self.loader = Loader(data_dir)
        self.ts = self.loader.timescale()
        self.observer = wgs84.latlon(
            latitude_degrees=lat_deg,
            longitude_degrees=lon_deg,
            elevation_m=elevation_m,
        )
        self.constellation_lookup = load_constellation_map()
        self.satellites = self._load_celestrak_stations()

    def _load_celestrak_stations(self) -> List:
        url = "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle"
        try:
            sats = self.loader.tle_file(url, filename="stations.tle", reload=False)
            logger.info(
                "Loaded %d TLE satellites from stations catalog (tracking up to %d).",
                len(sats),
                self.sat_limit,
            )
            return sats[: self.sat_limit]
        except Exception as exc:
            logger.warning("TLE load failed (%s); falling back to empty satellite list.", exc)
            return []

    def poll_orbital_states(self) -> List[SatellitePassState]:
        t_now = self.ts.now()
        dt_step_sec = 1.0
        t_next = self.ts.tt_jd(t_now.tt + dt_step_sec / 86400.0)
        dt_utc = datetime.now(timezone.utc)
        states: List[SatellitePassState] = []

        for sat in self.satellites:
            topocentric_now = (sat - self.observer).at(t_now)
            alt, az, distance = topocentric_now.altaz()
            ra, dec, _ = topocentric_now.radec()

            dist_next_km = float((sat - self.observer).at(t_next).altaz()[2].km)
            dist_now_km = float(distance.km)
            range_rate = (dist_next_km - dist_now_km) / dt_step_sec

            code = str(
                self.constellation_lookup(
                    position_of_radec(ra_hours=ra.hours, dec_degrees=dec.degrees)
                )
            )
            full_name = CONSTELLATION_NAMES.get(code, code)
            alt_deg = float(alt.degrees)

            states.append(
                SatellitePassState(
                    timestamp_utc=dt_utc,
                    satellite_name=sat.name,
                    altitude_deg=alt_deg,
                    azimuth_deg=float(az.degrees),
                    distance_km=dist_now_km,
                    range_rate_km_s=range_rate,
                    constellation_code=code,
                    constellation_name=full_name,
                    above_horizon=alt_deg > 0.0,
                )
            )
        return states


# ---------------------------------------------------------------------------
# 5. AI Thought Processor with Multi-Endpoint Permission Probing & Fallbacks
# ---------------------------------------------------------------------------

class AIThoughtProcessor:
    """Probes Gemini API versions (v1/v1beta), Vertex AI, and local LLM/heuristic fallbacks."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-4-hydrogen",
        thinking_level: str = "MEDIUM",
        fallback_models: Sequence[str] = PREFERRED_GEMINI_MODELS,
        use_vertexai: bool = False,
        gcp_project: Optional[str] = None,
        gcp_location: str = "us-central1",
        local_llm_url: Optional[str] = None,
        local_llm_model: str = "llama3.2",
        env_path: Path = DEFAULT_ENV_FILE,
        override_env: bool = True,
    ) -> None:
        self.api_key, self.key_source = resolve_api_key(
            explicit_key=api_key,
            env_path=env_path,
            override_env=override_env,
        )
        self.requested_model = model
        self.active_model = model
        self.thinking_level = thinking_level.upper()
        self.fallback_models = list(dict.fromkeys([model, *fallback_models]))
        self.use_vertexai = use_vertexai or (
            os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
        )
        self.gcp_project = gcp_project or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.gcp_location = gcp_location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        self.local_llm_url = local_llm_url or os.getenv("LOCAL_LLM_URL")
        self.local_llm_model = local_llm_model or os.getenv("LOCAL_LLM_MODEL", "llama3.2")

        self.active_api_version: str = "v1beta"
        self.client: Optional[genai.Client] = self._build_client(self.active_api_version)
        self._permission_blocked_until: float = 0.0
        self._permission_backoff_sec: float = 30.0
        self._last_permission_reason: str = ""
        self._discovered_models: Optional[List[str]] = None

    def _build_client(self, api_version: str) -> Optional[genai.Client]:
        http_opts = types.HttpOptions(api_version=api_version)
        if self.use_vertexai:
            if not self.gcp_project:
                logger.warning("Vertex AI mode enabled but GOOGLE_CLOUD_PROJECT is unset.")
                return None
            return genai.Client(
                vertexai=True,
                project=self.gcp_project,
                location=self.gcp_location,
                http_options=http_opts,
            )
        if not self.api_key:
            return None
        return genai.Client(api_key=self.api_key, http_options=http_opts)

    def diagnose_api_access(self) -> Tuple[bool, str]:
        """Tests v1beta, v1, and model generation access to pinpoint permission issues."""
        logger.info(
            "API key diagnostics: source=%s | key=%s | vertexai=%s",
            self.key_source,
            mask_secret(self.api_key),
            self.use_vertexai,
        )
        if not self.api_key and not self.use_vertexai:
            msg = "No API key found in --api-key, .env, or environment."
            logger.error(msg)
            return False, msg

        versions_to_try = ("v1",) if self.use_vertexai else API_VERSIONS_TO_PROBE
        last_err = "Unknown permission failure"

        for api_ver in versions_to_try:
            client = self._build_client(api_ver)
            if not client:
                continue
            try:
                models = []
                for m in client.models.list():
                    short_name = (getattr(m, "name", "") or "").removeprefix("models/")
                    if short_name:
                        models.append(short_name)
                self.active_api_version = api_ver
                self.client = client
                self._discovered_models = models
                msg = (
                    f"SUCCESS on api_version={api_ver}: {len(models)} models accessible "
                    f"(sample: {', '.join(models[:4]) or 'none'})."
                )
                logger.info(msg)
                return True, msg
            except Exception as exc:
                last_err = f"api_version={api_ver} -> {exc}"
                logger.warning("Probe failed on %s", last_err)

        remediation = (
            "PERMISSION_DENIED (403) confirmed across endpoints. Fix in Google Cloud Console: "
            "(1) Open https://console.cloud.google.com/apis/library/generativelanguage.googleapis.com "
            "for the key's project and click ENABLE; "
            "(2) Open Credentials -> Edit API key -> set Application restrictions to 'None' "
            "and API restrictions to 'Don't restrict key' or add 'Generative Language API'; "
            "(3) Or generate a fresh key at https://aistudio.google.com/apikey and put it in .env."
        )
        logger.error("%s | Last error: %s", remediation, last_err)
        return False, f"{remediation} ({last_err})"

    def _discover_permitted_models(self) -> List[str]:
        if self._discovered_models is not None:
            return self._discovered_models
        if not self.api_key and not self.use_vertexai:
            self._discovered_models = []
            return []

        versions_to_try = ("v1",) if self.use_vertexai else API_VERSIONS_TO_PROBE
        for api_ver in versions_to_try:
            candidate_client = self._build_client(api_ver)
            if not candidate_client:
                continue
            try:
                accessible: List[str] = []
                for m in candidate_client.models.list():
                    name = getattr(m, "name", "") or ""
                    short_name = name.removeprefix("models/")
                    methods = (
                        getattr(m, "supported_actions", None)
                        or getattr(m, "supported_generation_methods", None)
                        or []
                    )
                    if short_name and (not methods or "generateContent" in methods):
                        accessible.append(short_name)
                if accessible:
                    self.active_api_version = api_ver
                    self.client = candidate_client
                    self._discovered_models = accessible
                    logger.info(
                        "Discovered %d permitted models via %s (sample: %s).",
                        len(accessible),
                        api_ver,
                        ", ".join(accessible[:5]),
                    )
                    return accessible
            except Exception as exc:
                logger.warning("Model discovery failed on %s (%s).", api_ver, exc)

        self._discovered_models = []
        return []

    def _select_candidate_model(self) -> str:
        permitted = self._discover_permitted_models()
        if not permitted:
            return self.active_model
        if self.active_model in permitted:
            return self.active_model
        for candidate in self.fallback_models:
            if candidate in permitted:
                logger.info(
                    "Switching Gemini model from '%s' to permitted model '%s'.",
                    self.active_model,
                    candidate,
                )
                self.active_model = candidate
                return candidate
        for candidate in permitted:
            if "gemini" in candidate and "embedding" not in candidate:
                self.active_model = candidate
                return candidate
        return self.active_model

    def _build_thinking_config(self, model_name: str) -> types.ThinkingConfig:
        budget_map = {
            "LOW": 512,
            "MEDIUM": 2048,
            "HIGH": 8192,
            "XHIGH": 16384,
        }
        if "2.5" in model_name:
            return types.ThinkingConfig(
                include_thoughts=True,
                thinking_budget=budget_map.get(self.thinking_level, 2048),
            )
        return types.ThinkingConfig(
            include_thoughts=True,
            thinking_level=self.thinking_level,
        )

    @staticmethod
    def _extract_thought_and_answer(response: types.GenerateContentResponse) -> Tuple[str, str]:
        thought_parts: List[str] = []
        answer_parts: List[str] = []

        for cand in response.candidates or []:
            content = cand.content
            if not content or not content.parts:
                continue
            for part in content.parts:
                part_text = getattr(part, "text", None)
                if not part_text:
                    continue
                if getattr(part, "thought", False):
                    thought_parts.append(part_text.strip())
                else:
                    answer_parts.append(part_text.strip())

        return "\n".join(thought_parts).strip(), "\n".join(answer_parts).strip()

    def _try_local_openai_endpoint(
        self,
        now: datetime,
        prompt: str,
    ) -> Optional[AIThoughtAssessment]:
        """Optional fallback to local Ollama / llama.cpp / LM Studio OpenAI-compatible server."""
        if not self.local_llm_url:
            return None
        endpoint = self.local_llm_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/v1/chat/completions"

        payload = json.dumps(
            {
                "model": self.local_llm_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"].strip()
            parsed = json.loads(text) if text.startswith("{") else {}
            return AIThoughtAssessment(
                timestamp_utc=now,
                model_used=f"local-llm:{self.local_llm_model}",
                thinking_level=self.thinking_level,
                thought_bought=False,
                thought_processed=True,
                processing_status="local_llm_processed",
                alert_level=str(parsed.get("alert_level", "NORMAL")).upper(),
                anomaly_detected=bool(parsed.get("anomaly_detected", False)),
                confidence_score=float(parsed.get("confidence_score", 0.7)),
                recommended_action=str(parsed.get("recommended_action", "CONTINUE_MONITORING")),
                thought_summary=f"Processed via local OpenAI-compatible endpoint ({endpoint}).",
                processed_conclusion=str(parsed.get("conclusion", text)),
            )
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            logger.debug("Local LLM endpoint unavailable (%s).", exc)
            return None

    def _local_deterministic_fallback(
        self,
        now: datetime,
        frame_summary: dict,
        status: str,
        reason: str,
    ) -> AIThoughtAssessment:
        """Evaluates EEG alpha/beta ratios and satellite elevation locally when cloud API is denied."""
        eeg_list = frame_summary.get("eeg", [])
        sat_list = frame_summary.get("satellites", [])

        ratios = [float(item.get("ratio", 0.0)) for item in eeg_list]
        mean_ratio = float(np.mean(ratios)) if ratios else 0.0
        visible_sats = [s["name"] for s in sat_list if s.get("up")]

        anomaly = mean_ratio > 60.0 or mean_ratio < 0.2
        alert = "WATCH" if (anomaly or visible_sats) else "NORMAL"
        action = (
            "TRACK_OVERHEAD_PASS"
            if visible_sats
            else ("ENABLE_GENERATIVELANGUAGE_API" if "permission" in status else "CONTINUE_MONITORING")
        )
        thought_trace = (
            f"Local spectral-orbital check: mean alpha/beta={mean_ratio:.2f} across "
            f"{len(eeg_list)} channels; visible_sats={len(visible_sats)}. {reason}"
        )
        conclusion = (
            f"Local fallback active ({status}): mean a/b={mean_ratio:.2f}, "
            f"visible_satellites={len(visible_sats)}. {reason}"
        )

        return AIThoughtAssessment(
            timestamp_utc=now,
            model_used=f"{self.active_model} (local-fallback)",
            thinking_level=self.thinking_level,
            thought_bought=False,
            thought_processed=True,
            processing_status=status,
            alert_level=alert,
            anomaly_detected=anomaly,
            confidence_score=0.75,
            recommended_action=action,
            thought_summary=thought_trace,
            processed_conclusion=conclusion,
        )

    def _call_sync(self, frame_summary: dict) -> AIThoughtAssessment:
        now = datetime.now(timezone.utc)
        prompt = (
            "Evaluate this telemetry frame and return ONLY valid JSON with keys: "
            '{"alert_level": "NORMAL|WATCH|ALERT", "anomaly_detected": true|false, '
            '"confidence_score": 0.0, "recommended_action": "string", '
            '"conclusion": "concise 1-2 sentence synthesis"}.\n'
            f"Telemetry Frame:\n{json.dumps(frame_summary)}"
        )

        if not self.client:
            local_res = self._try_local_openai_endpoint(now, prompt)
            if local_res:
                return local_res
            return self._local_deterministic_fallback(
                now=now,
                frame_summary=frame_summary,
                status="missing_api_key",
                reason="Set GEMINI_API_KEY in .env or environment to enable cloud reasoning.",
            )

        now_mono = time.monotonic()
        if now_mono < self._permission_blocked_until:
            local_res = self._try_local_openai_endpoint(now, prompt)
            if local_res:
                return local_res
            remaining = int(self._permission_blocked_until - now_mono)
            return self._local_deterministic_fallback(
                now=now,
                frame_summary=frame_summary,
                status="permission_cooldown",
                reason=f"API permission blocked ({self._last_permission_reason}); retrying in {remaining}s.",
            )

        model_name = self._select_candidate_model()
        config = types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
            thinking_config=self._build_thinking_config(model_name),
        )

        try:
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            self._permission_backoff_sec = 30.0
            thought_summary, answer_text = self._extract_thought_and_answer(response)

            if not thought_summary:
                return AIThoughtAssessment(
                    timestamp_utc=now,
                    model_used=f"{model_name}@{self.active_api_version}",
                    thinking_level=self.thinking_level,
                    thought_bought=True,
                    thought_processed=False,
                    processing_status="no_thought_summary_emitted",
                    alert_level="NORMAL",
                    anomaly_detected=False,
                    confidence_score=0.5,
                    recommended_action="INSPECT_THINKING_CONFIG",
                    thought_summary="",
                    processed_conclusion=answer_text or "Model returned response without thought summary.",
                )

            parsed = json.loads(answer_text) if answer_text else {}
            conf_raw = parsed.get("confidence_score", 0.5)
            try:
                confidence = max(0.0, min(1.0, float(conf_raw)))
            except (TypeError, ValueError):
                confidence = 0.5

            return AIThoughtAssessment(
                timestamp_utc=now,
                model_used=f"{model_name}@{self.active_api_version}",
                thinking_level=self.thinking_level,
                thought_bought=True,
                thought_processed=True,
                processing_status="thought_captured_and_processed",
                alert_level=str(parsed.get("alert_level", "NORMAL")).upper(),
                anomaly_detected=bool(parsed.get("anomaly_detected", False)),
                confidence_score=confidence,
                recommended_action=str(parsed.get("recommended_action", "CONTINUE_MONITORING")),
                thought_summary=thought_summary,
                processed_conclusion=str(parsed.get("conclusion", answer_text)),
            )

        except genai_errors.ClientError as exc:
            status_code = getattr(exc, "code", None)
            if status_code in (403, 404):
                alt_ver = "v1" if self.active_api_version == "v1beta" else "v1beta"
                if not self.use_vertexai:
                    self.active_api_version = alt_ver
                    self.client = self._build_client(alt_ver)

                for alt_model in self.fallback_models:
                    if alt_model != model_name:
                        self.active_model = alt_model
                        break

                self._last_permission_reason = (
                    f"HTTP {status_code} on {model_name} (key={mask_secret(self.api_key)}, "
                    f"src={self.key_source}): enable generativelanguage.googleapis.com in GCP Console "
                    "or remove API/IP/referrer restrictions on the key"
                )
                self._permission_blocked_until = time.monotonic() + self._permission_backoff_sec
                self._permission_backoff_sec = min(300.0, self._permission_backoff_sec * 2.0)
                logger.warning("Gemini API permission/model error: %s", self._last_permission_reason)

                local_res = self._try_local_openai_endpoint(now, prompt)
                if local_res:
                    return local_res

                return self._local_deterministic_fallback(
                    now=now,
                    frame_summary=frame_summary,
                    status="permission_denied_fallback",
                    reason=self._last_permission_reason,
                )

            return AIThoughtAssessment(
                timestamp_utc=now,
                model_used=model_name,
                thinking_level=self.thinking_level,
                thought_bought=True,
                thought_processed=False,
                processing_status=f"client_error_{status_code or 'unknown'}",
                alert_level="WATCH",
                anomaly_detected=False,
                confidence_score=0.0,
                recommended_action="CHECK_QUOTA_OR_REQUEST",
                thought_summary="",
                processed_conclusion=f"Gemini ClientError: {exc}",
            )
        except Exception as exc:
            return AIThoughtAssessment(
                timestamp_utc=now,
                model_used=model_name,
                thinking_level=self.thinking_level,
                thought_bought=True,
                thought_processed=False,
                processing_status="api_error",
                alert_level="WATCH",
                anomaly_detected=False,
                confidence_score=0.0,
                recommended_action="RETRY_OR_FALLBACK_MODEL",
                thought_summary="",
                processed_conclusion=f"Thought processing failed: {exc}",
            )

    async def process_frame(self, frame: PipelineFrame) -> AIThoughtAssessment:
        compact_payload = {
            "sequence_id": frame.sequence_id,
            "eeg": [
                {
                    "ch": r.channel,
                    "theta": round(r.theta_hz_4_7, 14),
                    "alpha": round(r.alpha_hz_8_12, 14),
                    "beta": round(r.beta_hz_13_30, 14),
                    "gamma": round(r.gamma_hz_31_45, 14),
                    "ratio": round(r.alpha_beta_ratio, 3),
                    "dom": r.dominant_band,
                }
                for r in frame.eeg_features
            ],
            "satellites": [
                {
                    "name": s.satellite_name,
                    "up": s.above_horizon,
                    "alt_deg": round(s.altitude_deg, 2),
                    "az_deg": round(s.azimuth_deg, 2),
                    "dist_km": round(s.distance_km, 2),
                    "rr_km_s": round(s.range_rate_km_s, 3),
                    "const": s.constellation_code,
                }
                for s in frame.orbital_states
            ],
        }
        return await asyncio.to_thread(self._call_sync, compact_payload)


# ---------------------------------------------------------------------------
# 6. Terminal Display & Continuous Main Loop
# ---------------------------------------------------------------------------

def display_frame(frame: PipelineFrame) -> None:
    """Displays every EEG reading, satellite pass state, and AI thought assessment."""
    visible_sats = sum(1 for s in frame.orbital_states if s.above_horizon)
    logger.info(
        "=== Frame #%d | EEG ch: %d | Satellites: %d (above horizon: %d) ===",
        frame.sequence_id,
        len(frame.eeg_features),
        len(frame.orbital_states),
        visible_sats,
    )
    for r in frame.eeg_features:
        logger.info(
            "  [EEG] %-4s | alpha=%.3e | beta=%.3e | a/b=%.2f | dom=%s",
            r.channel,
            r.alpha_hz_8_12,
            r.beta_hz_13_30,
            r.alpha_beta_ratio,
            r.dominant_band,
        )
    if not frame.orbital_states:
        logger.info("  [SAT] No satellite pass states available.")
    else:
        for s in frame.orbital_states:
            vis_tag = "UP" if s.above_horizon else "DOWN"
            logger.info(
                "  [SAT] %-20s | %-4s | alt=%7.2f deg | az=%6.2f deg | dist=%9.2f km | rr=%+6.2f km/s | const=%s (%s)",
                s.satellite_name,
                vis_tag,
                s.altitude_deg,
                s.azimuth_deg,
                s.distance_km,
                s.range_rate_km_s,
                s.constellation_code,
                s.constellation_name,
            )
    if frame.ai_thought is not None:
        t = frame.ai_thought
        logger.info(
            "  [THOUGHT] model=%s | bought=%s | processed=%s | status=%s | alert=%s | conf=%.2f | action=%s",
            t.model_used,
            t.thought_bought,
            t.thought_processed,
            t.processing_status,
            t.alert_level,
            t.confidence_score,
            t.recommended_action,
        )
        if t.thought_summary:
            logger.info("  [THOUGHT_SUMMARY] %s", t.thought_summary.replace("\n", " "))
        logger.info("  [CONCLUSION] %s", t.processed_conclusion)


async def run_telemetry_loop(
    interval_sec: float = 1.0,
    lat_deg: float = 49.2827,
    lon_deg: float = -123.1207,
    elevation_m: float = 50.0,
    sat_limit: int = 5,
    api_key: Optional[str] = None,
    gemini_model: str = "gemini-4-hydrogen",
    thinking_level: str = "MEDIUM",
    use_vertexai: bool = False,
    gcp_project: Optional[str] = None,
    gcp_location: str = "us-central1",
    local_llm_url: Optional[str] = None,
    local_llm_model: str = "llama3.2",
    env_file: Path = DEFAULT_ENV_FILE,
    log_file: Path = DEFAULT_LOG_FILE,
    mccos_file: Path = DEFAULT_MCCOS_FILE,
    db_file: Path = DEFAULT_DB_FILE,
) -> None:
    configure_logging(log_file)
    thought_processor = AIThoughtProcessor(
        api_key=api_key,
        model=gemini_model,
        thinking_level=thinking_level,
        use_vertexai=use_vertexai,
        gcp_project=gcp_project,
        gcp_location=gcp_location,
        local_llm_url=local_llm_url,
        local_llm_model=local_llm_model,
        env_path=env_file,
        override_env=True,
    )
    thought_processor.diagnose_api_access()

    eeg_extractor = EEGFeatureExtractor(sfreq=250.0)
    orbital_tracker = OrbitalTracker(
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        elevation_m=elevation_m,
        sat_limit=sat_limit,
    )
    storage = TelemetryStorage(mccos_path=mccos_file, db_path=db_file)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, ValueError):
            pass

    seq_id = storage.get_next_sequence_id()
    written_frames = 0

    logger.info(
        "Starting continuous telemetry loop at seq_id=%d (interval=%.2fs, model=%s, thinking=%s, key=%s, src=%s)",
        seq_id,
        interval_sec,
        gemini_model,
        thinking_level,
        mask_secret(thought_processor.api_key),
        thought_processor.key_source,
    )

    try:
        while not stop_event.is_set():
            raw_eeg = eeg_extractor.build_synthetic_raw(duration_sec=4.0, seed=100 + seq_id)
            eeg_readings = eeg_extractor.extract_band_powers(raw_eeg)
            orbital_states = orbital_tracker.poll_orbital_states()

            frame = PipelineFrame(
                sequence_id=seq_id,
                eeg_features=eeg_readings,
                orbital_states=orbital_states,
            )
            frame.ai_thought = await thought_processor.process_frame(frame)

            display_frame(frame)
            await asyncio.to_thread(storage.write_frame, frame)

            written_frames += 1
            seq_id += 1

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
            except asyncio.TimeoutError:
                pass
    except asyncio.CancelledError:
        logger.info("Telemetry task cancelled; shutting down cleanly.")
    finally:
        storage.close()
        logger.info(
            "Telemetry loop stopped cleanly (%d new frames written; next seq_id=%d).",
            written_frames,
            seq_id,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continuous EEG + Orbital + AI Thought Telemetry Loop")
    parser.add_argument("--interval", type=float, default=1.0, help="Loop sleep interval in seconds")
    parser.add_argument("--lat", type=float, default=49.2827, help="Observer latitude in degrees")
    parser.add_argument("--lon", type=float, default=-123.1207, help="Observer longitude in degrees")
    parser.add_argument("--elev", type=float, default=50.0, help="Observer elevation in meters")
    parser.add_argument("--sat-limit", type=int, default=5, help="Max satellites polled per cycle")
    parser.add_argument("--api-key", type=str, default=None, help="Gemini API key (overrides .env and env)")
    parser.add_argument("--gemini-model", type=str, default="gemini-4-hydrogen", help="Gemini model name")
    parser.add_argument("--thinking-level", type=str, default="MEDIUM", help="LOW | MEDIUM | HIGH | XHIGH")
    parser.add_argument("--vertexai", action="store_true", help="Route calls through Google Cloud Vertex AI")
    parser.add_argument("--gcp-project", type=str, default=None, help="GCP Project ID for Vertex AI")
    parser.add_argument("--gcp-location", type=str, default="us-central1", help="GCP region for Vertex AI")
    parser.add_argument("--local-llm-url", type=str, default=None, help="Optional Ollama/LM Studio base URL fallback")
    parser.add_argument("--local-llm-model", type=str, default="llama3.2", help="Local LLM model name")
    parser.add_argument("--diagnose-only", action="store_true", help="Test API key permissions and exit")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--mccos-file", type=Path, default=DEFAULT_MCCOS_FILE)
    parser.add_argument("--db-file", type=Path, default=DEFAULT_DB_FILE)
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    cfg = parse_args()
    if cfg.diagnose_only:
        configure_logging(cfg.log_file)
        proc = AIThoughtProcessor(
            api_key=cfg.api_key,
            model=cfg.gemini_model,
            thinking_level=cfg.thinking_level,
            use_vertexai=cfg.vertexai,
            gcp_project=cfg.gcp_project,
            gcp_location=cfg.gcp_location,
            local_llm_url=cfg.local_llm_url,
            local_llm_model=cfg.local_llm_model,
            env_path=cfg.env_file,
            override_env=True,
        )
        ok, detail = proc.diagnose_api_access()
        raise SystemExit(0 if ok else 1)

    try:
        asyncio.run(
            run_telemetry_loop(
                interval_sec=cfg.interval,
                lat_deg=cfg.lat,
                lon_deg=cfg.lon,
                elevation_m=cfg.elev,
                sat_limit=cfg.sat_limit,
                api_key=cfg.api_key,
                gemini_model=cfg.gemini_model,
                thinking_level=cfg.thinking_level,
                use_vertexai=cfg.vertexai,
                gcp_project=cfg.gcp_project,
                gcp_location=cfg.gcp_location,
                local_llm_url=cfg.local_llm_url,
                local_llm_model=cfg.local_llm_model,
                env_file=cfg.env_file,
                log_file=cfg.log_file,
                mccos_file=cfg.mccos_file,
                db_file=cfg.db_file,
            )
        )
    except KeyboardInterrupt:
        pass
