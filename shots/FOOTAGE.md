# Which film each shot follows, and what runs without it

No film clip is part of this project. `footage.json` in a shot's folder says where the film is, which part was used, and the checksum of our cut.

| Shot | Film | License | Can it be drawn as it is? |
|---|---|---|---|
| apollo | none |  | Draws as it is. |
| avalanche | [Avalanche on Mount Rainier](https://commons.wikimedia.org/wiki/File:Avalanche_on_Mount_Rainier.webm), U.S. National Park Service | Public domain | Draws as it is. |
| bay12 | none |  | Only a set, which tests use: no shot file. |
| collapse | [Radio Network House implosion](https://commons.wikimedia.org/wiki/File:Radio_Network_House_implosion.ogv), Schwede66 | CC BY-SA 3.0 | Draws as it is: the set is our own, the film was only looked at. |
| dump | [Articulated hauler dump truck](https://commons.wikimedia.org/wiki/File:Articulated_hauler_dump_truck.webm), Wikideas1 | CC0 1.0 | Cannot be drawn until match/plates.py has made plates/ from the film; REFERENCE.md has the command. Missing: plates/0001.png. |
| fieldblast | [Disposal of an air-dropped bomb FAB-250 in Zaporizhzhia Oblast, 2024-09-27 (000)](https://commons.wikimedia.org/wiki/File:Disposal_of_an_air-dropped_bomb_FAB-250_in_Zaporizhzhia_Oblast,_2024-09-27_(000).webm), State Emergency Service of Ukraine | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Draws as it is. match/plate.png, match/front.png, match/front.npz, match/front_view.png, match/tracks.npz: made from the film by State Emergency Service of Ukraine and changed (combined, cut out, measured), under its licence, not ours. |
| flag | [POW MIA flag at half-staff in strong wind, Sugar Land, Texas, 2025](https://commons.wikimedia.org/wiki/File:POW_MIA_flag_at_half-staff_in_strong_wind,_Sugar_Land,_Texas,_2025.webm), Euthman | CC BY 4.0 | Draws as it is: the set is our own, the film was only looked at. |
| flume | [Debris-flow flume, 11 April 2024: water flood over bare bed (three views; the third is the pad)](https://pubs.usgs.gov/of/2007/1315/), U.S. Geological Survey | Public domain (work of the U.S. Geological Survey) | Draws as it is. |
| frameblast | [MSFC BLDG 4200 Implosion](https://images.nasa.gov/details/MSFC_BLDG_4200_Implosion), NASA Marshall Space Flight Center, 29 October 2022 | Public domain | Build the set once, `blender -b --python shots/frameblast/build_set.py`: it then takes the still plate, without the film's own mist at the left and right edge. With match/clip.mp4 there, run `python3 shots/frameblast/moving_plate.py` first: it makes match/plate/ (300 pictures, 1.4 GB). Missing: match/plate/plate_0001.png. |
| grains | none |  | Draws as it is. |
| grinder | none |  | Draws as it is. |
| implosion | [Radio Network House implosion](https://commons.wikimedia.org/wiki/File:Radio_Network_House_implosion.ogv), Schwede66 | CC BY-SA 3.0 | Draws as it is: the set is our own, the film was only looked at. |
| shopfire | smoketown.mpg, National Institute of Standards and Technology (NIST) | Work of the US government, but no statement for this film was found | Cannot be drawn: plate, wall colors and set are made from the film. REFERENCE.md says in which order. room.metal and roof.metal serve as examples of fire in a building. |
| snowstep | none |  | Draws as it is. |
| surge | [Crashing waves in the San Juan Islands (40007700135)](https://commons.wikimedia.org/wiki/File:Crashing_waves_in_the_San_Juan_Islands_(40007700135).webm), Bureau of Land Management Oregon and Washington | Public domain | Draws as it is. |
| ttower | [MSFC Demolition T Stand Dynamic Test Stand Broll](https://images.nasa.gov/details/MSFC_Demolition_T_Stand_Dynamic_Test_Stand_Broll_wsound), NASA Marshall Space Flight Center, 10 January 2026 | Public domain | Draws as it is. |

Pictures of the manual that show a film behind what Stoked drew:

- docs/pictures/rea-vfx.jpg: MSFC Demolition T Stand Dynamic Test Stand Broll, NASA Marshall Space Flight Center, 10 January 2026, Public domain.
- docs/pictures/tower.jpg: MSFC Demolition T Stand Dynamic Test Stand Broll, NASA Marshall Space Flight Center, 10 January 2026, Public domain.
- docs/pictures/surge.jpg: Crashing waves in the San Juan Islands (40007700135), Bureau of Land Management Oregon and Washington, Public domain.
