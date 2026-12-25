# BladePath on Windows

**Not proven on a machine. Compare paths and times on screen only. Do not run the G-code.**

## Build the exe (once)
Python 3.10 to 3.14, 64-bit. Put this folder on a local drive with a short path, for example `C:\BladePath`. Open a command window in it (`cd C:\BladePath`) and run these one by one.

**1. Packages** (about 0.5 GB)
```
py -m pip install -r requirements.txt
```
**2. Test before building** (5 to 15 minutes, our own sample wheel, must end with `RESULT: PASS`)
```
py -X utf8 YOL\selftest.py
```
**3. Build** (one line, a few minutes)
```
py -m PyInstaller --noconfirm --onedir --console --name BladePath --python-option "X utf8" --collect-all OCP --collect-all pyvista --collect-all numba --collect-all llvmlite --collect-all manifold3d --collect-all pyclipr --collect-submodules scipy --collect-submodules vtkmodules bladepath_start.py
```
The program is `dist\BladePath\BladePath.exe`. Leave it there: it uses the files in this folder. For a desktop icon make a shortcut. `dist\BladePath\BladePath.exe --test` repeats the test with the exe.

**Updates:** close the program and copy the new files **over** this folder (Replace files). Do not delete the old folder first: your own parts are in `ORTAK\plan`, `ORTAK\parca`, `YOL\veri` and `YOL\cikti`. After an update press **Generate toolpath** again; old paths keep the old errors. Build again only if the update says so.

If a step fails, send its last lines, or `selftest_report.txt`. They contain no company data as long as only the sample wheel was used.

If the package `cadquery-ocp` (without `-novtk`) is installed in the same Python, it clashes with the 3D view.

## Use
1. Start `BladePath.exe`. A black window opens too; closing it closes the program. The first start and the first calculation are slower.
2. **Open STEP**: choose the file, part name, material and machine.
3. Check the coloured faces: blades red, hub grey-blue, root fillets purple. If they are wrong, stop there.
4. **Generate toolpath**, then **Verify**. G-code unlocks only after the check passes.

**If the path looks distorted:** choose Colour by > "Blade shape check, 20 sections" (or 30). Red means a bump or step in the CAD blade of roughly 0.2 mm or more on a small wheel, 0.4 mm on a 300 mm wheel. 20 sections see small bumps better. "Hub and root passes" can be set to go back and forth between two blades or around each blade; Automatic chooses for twisted blades whose tip hangs over the hub.

**Parts opened with 0.5.8 or older:** open the STEP file again. Since 0.5.9 large faces are read more accurately (on a 300 mm test wheel the largest error went from 0.057 mm to 0.005 mm); a part that is already in the list keeps its old surface.

Opening a STEP only reads the part and prepares the items. The path is calculated when you press **Generate toolpath**. The bottom line shows the step and the time.

**If opening takes long,** simplify a copy of the model in CAD: keep the hub, all blades (and splitters), the root fillets and the bore; remove bolt and balance holes, threads, text and small chamfers. Never export only the blades: without the hub no path can be calculated.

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
