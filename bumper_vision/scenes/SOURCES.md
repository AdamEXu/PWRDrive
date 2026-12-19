# Asset sources and licences

Nothing below is in git. `fetch_assets.py` puts it under the ignored `data/` folder.

| Asset | Source | Licence | Used for |
|---|---|---|---|
| 2025 REEFSCAPE field (welded) V3: `model.glb`, `model_0.glb` (CORAL), `model_1.glb` (ALGAE) | [AdvantageScopeAssets](https://github.com/Mechanical-Advantage/AdvantageScopeAssets/releases), release asset `Field3d_2025FRCFieldWeldedV3`, copied from the local AdvantageScope cache | Conversion: BSD 3-clause, Littleton Robotics. The underlying CAD (FE-2025) belongs to FIRST, whose [site terms](https://www.firstinspires.org/website-terms-of-use) allow personal, non-commercial use and not redistribution | All field geometry and game pieces |
| WPILib `k2025ReefscapeWelded` tag poses (four copied into `check_scene.py`) | WPILib allwpilib | BSD 3-clause | Scale and origin check |
| MakeHuman base mesh, default rig and weights, body targets | [makehumancommunity/makehuman](https://github.com/makehumancommunity/makehuman), `makehuman/data` | CC0 1.0 (`LICENSE.ASSETS.md`) | Crowd, drivers, referees, volunteers |
| HDRIs: events_hall_interior, hangar_interior, school_hall, wrestling_gym, crossfit_gym, rostock_laage_airport, squash_court, climbing_gym, machine_shop_02 | [Poly Haven](https://polyhaven.com/license) | CC0 1.0 | Photographed backdrops |
| Textures: wood_floor, laminate_floor_02, concrete_floor_02, factory_wall, whitewashed_brick | Poly Haven | CC0 1.0 | Hall floors and walls |
| Bumper number fonts, 18 families listed in `fetch_assets.py` | [google/fonts](https://github.com/google/fonts) `ofl/` | SIL OFL 1.1 | Team numbers on bumpers |
| Banner and sign lettering | Blender's bundled Inter font | SIL OFL 1.1 | Numbers and words on props |

Do not publish `field.blend`, the GLBs or meshes derived from them without FIRST's permission. Renders for
training this detector are private team use. No FIRST, sponsor or team logos are reproduced: banners and
the audience screen are generated at random. No footage from the T9 drive is used in any asset.
