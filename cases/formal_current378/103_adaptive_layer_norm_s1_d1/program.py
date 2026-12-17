import json
from pathlib import Path
from tilesight import program_from_snapshot

def build_program():
    loc = Path(__file__).with_name("program_snapshot.json")
    return program_from_snapshot(json.loads(loc.read_bytes()))
