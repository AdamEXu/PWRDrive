"""Download the CC0 people and background assets and open fonts, and copy in the AdvantageScope field model.

    uv run --no-project scenes/fetch_assets.py

Sources and licences are listed in scenes/SOURCES.md. Everything lands in data/ (git-ignored).
"""

import json
import shutil
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
FIELD_CACHE = Path.home() / "Library/Application Support/AdvantageScope/autoAssets/Field3d_2025FRCFieldWeldedV3"
MH = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/"
MH_FILES = [
    "LICENSE.md",
    "LICENSE.ASSETS.md",
    "makehuman/data/3dobjs/base.obj",
    "makehuman/data/rigs/default.mhskel",
    "makehuman/data/rigs/default_weights.mhw",
    *(
        f"makehuman/data/targets/macrodetails/{e}-{g}-young.target"
        for e in ("caucasian", "african", "asian")
        for g in ("male", "female")
    ),
    *(
        f"makehuman/data/targets/macrodetails/universal-{g}-young-averagemuscle-{w}.target"
        for g in ("male", "female")
        for w in ("minweight", "averageweight", "maxweight")
    ),
]
HDRIS = [
    "events_hall_interior",
    "hangar_interior",
    "school_hall",
    "wrestling_gym",
    "crossfit_gym",
    "rostock_laage_airport",
    "squash_court",
    "climbing_gym",
    "machine_shop_02",
]
TEXTURES = ["wood_floor", "laminate_floor_02", "concrete_floor_02", "factory_wall", "whitewashed_brick"]

FONTS = [
    "alfaslabone/AlfaSlabOne-Regular",
    "anton/Anton-Regular",
    "archivoblack/ArchivoBlack-Regular",
    "barlow/Barlow-Bold",
    "barlowcondensed/BarlowCondensed-Bold",
    "bebasneue/BebasNeue-Regular",
    "blackopsone/BlackOpsOne-Regular",
    "comicneue/ComicNeue-Bold",
    "courierprime/CourierPrime-Bold",
    "firasans/FiraSans-ExtraBold",
    "graduate/Graduate-Regular",
    "poppins/Poppins-Bold",
    "poppins/Poppins-ExtraBoldItalic",
    "russoone/RussoOne-Regular",
    "sairastencilone/SairaStencilOne-Regular",
    "secularone/SecularOne-Regular",
    "squadaone/SquadaOne-Regular",
    "titilliumweb/TitilliumWeb-Black",
]


def get(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "asset-fetch/1.0"})).read()


def save(url: str, dst: Path) -> None:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(get(url))
        print(dst.relative_to(DATA), dst.stat().st_size)


def main() -> None:
    src = DATA / "field/src"
    if not (src / "model.glb").exists():
        if not FIELD_CACHE.exists():
            sys.exit(f"Open AdvantageScope once so it downloads {FIELD_CACHE.name}, or unzip that release asset into {src}")
        shutil.copytree(FIELD_CACHE, src, dirs_exist_ok=True)
    for f in MH_FILES:
        save(MH + f, DATA / "assets/makehuman" / Path(f).name)
    for h in HDRIS:
        save(f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/{h}_2k.hdr", DATA / f"assets/polyhaven/hdri/{h}.hdr")
    for t in TEXTURES:
        maps = json.loads(get(f"https://api.polyhaven.com/files/{t}"))
        save(maps["Diffuse"]["1k"]["jpg"]["url"], DATA / f"assets/polyhaven/tex/{t}_diff.jpg")

    for f in FONTS:
        save(f"https://raw.githubusercontent.com/google/fonts/main/ofl/{f}.ttf", DATA / "assets/fonts" / f"{Path(f).name}.ttf")


if __name__ == "__main__":
    main()
