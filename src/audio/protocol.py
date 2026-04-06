from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitData:
    files: list[str]
    labels: list[int]


@dataclass(frozen=True)
class OfficialProtocolSplits:
    train: SplitData
    dev: SplitData
    eval: SplitData


def _find_label(tokens: list[str]) -> str:
    for token in reversed(tokens):
        t = token.lower()
        if t in {"bonafide", "spoof"}:
            return t
    raise ValueError("Protocol line missing label bonafide/spoof")


def _find_sample_id(tokens: list[str]) -> str:
    for token in tokens:
        if token.startswith(("LA_T_", "LA_D_", "LA_E_")):
            return token
    for token in tokens:
        if "_T_" in token or "_D_" in token or "_E_" in token:
            return token
    raise ValueError("Protocol line missing sample id")


def _parse_protocol_line(line: str) -> tuple[str, int]:
    tokens = line.strip().split()
    if not tokens:
        raise ValueError("Empty protocol line")
    sample_id = _find_sample_id(tokens)
    label_name = _find_label(tokens)
    label = 0 if label_name == "bonafide" else 1
    return sample_id, label


def _resolve_audio_path(audio_dir: Path, sample_id: str, exts: tuple[str, ...]) -> str | None:
    for ext in exts:
        candidate = audio_dir / f"{sample_id}{ext}"
        if candidate.exists():
            return str(candidate.resolve())
    return None


def _load_split(protocol_file: Path, audio_dir: Path, exts: tuple[str, ...]) -> SplitData:
    if not protocol_file.exists():
        raise FileNotFoundError(f"Protocol file not found: {protocol_file}")
    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio dir not found: {audio_dir}")

    files: list[str] = []
    labels: list[int] = []
    missing = 0

    with protocol_file.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            sample_id, label = _parse_protocol_line(line)
            path = _resolve_audio_path(audio_dir, sample_id, exts)
            if path is None:
                missing += 1
                continue
            files.append(path)
            labels.append(label)

    if not files:
        raise RuntimeError(
            f"No matched audio from protocol {protocol_file} with audio_dir {audio_dir}"
        )

    if missing:
        print(f"[protocol] {protocol_file.name}: skipped missing audio {missing}")

    return SplitData(files=files, labels=labels)


def load_asvspoof2019_la_official(
    root_dir: str | Path,
    train_protocol: str = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
    dev_protocol: str = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
    eval_protocol: str = "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt",
    train_audio_dir: str = "ASVspoof2019_LA_train/flac",
    dev_audio_dir: str = "ASVspoof2019_LA_dev/flac",
    eval_audio_dir: str = "ASVspoof2019_LA_eval/flac",
    exts: tuple[str, ...] = (".flac", ".wav"),
) -> OfficialProtocolSplits:
    root = Path(root_dir)
    train = _load_split(root / train_protocol, root / train_audio_dir, exts)
    dev = _load_split(root / dev_protocol, root / dev_audio_dir, exts)
    eval_split = _load_split(root / eval_protocol, root / eval_audio_dir, exts)
    return OfficialProtocolSplits(train=train, dev=dev, eval=eval_split)
