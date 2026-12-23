# BladePath on Windows

**Not proven on a machine. Compare paths and times on screen only. Do not run the G-code.**

## Install (once)
1. Python 3.10, 3.11 or 3.12, 64-bit, must be installed (`py -0` in a command window lists what is there). Python 3.13 and newer do not work yet.
2. Copy the whole folder to a local drive with a short path, for example `C:\BladePath`.
3. Double-click `SETUP_WINDOWS.bat`. It downloads the packages (about 0.5 GB, 2 GB installed) into this folder only.
4. Double-click `TEST_WINDOWS.bat`. It runs our own sample wheel from STEP to G-code and ends with `RESULT: PASS`. If it says FAIL, send `selftest_report.txt`; it contains no company data.

## Use
1. Double-click `START_WINDOWS.bat`. The first calculation is slower because the program prepares itself.
2. **Open STEP**: choose the file, part name, material and machine.
3. Check the coloured faces: blades red, hub grey-blue, root fillets purple. If they are wrong, stop there.
4. **Generate toolpath**, then **Verify**. G-code unlocks only after the check passes.

## Supported
Open bladed wheels (compressor, turbine, blisk), 15-400 mm, evenly spaced identical blades, none or one splitter per blade. The file may be in inch or mm, in any position, with several touching bodies or as closed surfaces. Keyways and balance holes are fine.

| Message | What to do |
|---|---|
| more than one body that does not touch / looks like an assembly | export only the wheel |
| closed impeller, covered channels | not supported |
| blades not evenly spaced, or drawn around another axis | correct the blade pattern in CAD |
| surface mesh is not closed | repair the solid in CAD, export again |

A refused part leaves no files behind. No root fillet in the model: the program says how much radius the ball leaves. No bore: it calculates, but you plan the clamping. Very narrow channels can fail the safety check; G-code then stays locked.

## Privacy
The program does not use the internet after setup. It copies the part into `ORTAK\parca`, `ORTAK\plan`, `YOL\veri` and `YOL\cikti` in its own folder. Delete those files to remove a part completely.

## Machines
Only the Liechti go-Mill 600 with Siemens 840D is offered. Its axis limits, directions and clamping height are not known to the program yet.
