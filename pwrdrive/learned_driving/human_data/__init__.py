"""How people drive robots, from recorded matches of 2022 to 2024.

    download   raw Zebra recordings from The Blue Alliance    -> raw/
    inventory  counts and quality per event                   -> inventory.json
    split      events for development and for testing         -> split.json, committed and fixed
    clean      tracks in the simulator's frame                -> processed/<split>/tracks/
    segments   labelled stretches of behaviour                -> processed/<split>/segments/
    review     contact sheets for judging the labels          -> label_review.json, committed
    stats      metrics per robot-match and their spread       -> processed/<split>/stats/
    figures, match_video   pictures of the above              -> processed/development/figures/

Everything lives under runs/learned_driving/human_data/. Metres, seconds, WPILib blue origin: x
from blue's wall toward red's, y left. Sample i of a track is i * 0.1 s after the match starts.
Robots 0-2 are red, 3-5 blue. There is no heading: the recorder only knew where a tag on each robot
was, up to 0.3 m from the robot's middle. Positions are good to a few centimetres from one sample
to the next, but structures may sit 0.2 to 0.4 m from where a track says, because every event was
surveyed by hand.

The rules and thresholds were fixed before the held-out events were processed.
"""
