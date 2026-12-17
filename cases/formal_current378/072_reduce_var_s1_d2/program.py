import json
from pathlib import Path
from tilesight import program_from_snapshot

def build_program():
    return program_from_snapshot(json.loads(Path(__file__).with_name("program_snapshot.json").read_bytes()))
