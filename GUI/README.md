# CosmicWatch Observatory

A control-room version of the CosmicWatch GUI. It has the same functionality and the same
analysis as `../GUI/GUI.py` (the numbers are identical) in a new interface.

**To run it:** double-click `CosmicWatch.html`. There is nothing to install. It works offline.

**To record from a detector:**

- **Chrome or Edge:** pick the port and press Record. These browsers talk to USB serial
  ports directly.
- **Safari or Firefox:** these browsers can't open USB ports, so a small helper does it for
  them. Start it and leave its window open:
  - macOS: double-click `Start CosmicWatch Helper.command` (the first time, right-click →
    Open if macOS says it is from an unidentified developer).
  - Windows: double-click `Start CosmicWatch Helper (Windows).bat`.
  - Linux: run `./start_cosmicwatch_helper.sh` in a terminal. Opening the detector needs the
    `dialout` group: `sudo usermod -aG dialout $USER`, then log out and back in.
  - Or anywhere: `python3 cosmicwatch_helper.py`. The detector's port then
  appears in the page's port list, marked "helper". The helper needs Python 3 and
  `pyserial` (the launcher installs it if it's missing). It only accepts connections from
  this computer.

Loading and analysing files works in any browser, without the helper.

**What to give students:** `CosmicWatch.html` is all they need with Chrome or Edge (Windows,
macOS, Linux, ChromeOS). For Safari or Firefox, also give them `cosmicwatch_helper.py` and the
launcher for their system, in the same folder. Send the files in a .zip so the macOS launcher
keeps its permission to run. Recordings go to a `Data` folder created next to the helper.

**Saving recordings:** as in GUI.py, a recording saves itself from the moment the detector is
linked, to `CW_data_<date>_<time>.txt`. The panel shows where ("Saves to"):

1. a folder you chose with **Folder…** (Chrome/Edge; remembered between sessions),
2. otherwise, with the helper running, the `Data` folder next to the helper (any browser),
3. otherwise the browser's Downloads, when you press Stop.

Saving happens in real time (every 1–2 seconds), so a crash loses almost nothing. Uncheck
**Save data while recording** to record without saving; checking it again mid-recording
starts a new file with everything recorded so far. The setting is remembered.

## Layout

- **Top bar:** system status (Standby, Data loaded, Recording with an event count), the
  loaded file, the bin width and ADC window in use, local and UTC clocks, light/dark mode,
  keyboard help and full screen (F).
- **Sidebar:**
  1. Data source: load a file, or drop one anywhere on the page.
  2. Acquisition: port, Record, Stop. The last port used is remembered and preselected, so
     Record alone starts it. If the detector is unplugged mid-recording, the page waits for
     it and resumes (in a new file) as soon as it is plugged back in; Stop cancels the wait.
     **Boot log** shows everything the detector sent that was not an event: its start-up
     banner and the `#` settings lines (also printed in the system log). The detector prints
     these when it powers on, so to see them, plug it in while the port is linked.
  3. Binning.
  4. ADC window.
  5. Time window: analyse only part of the run (start and end in minutes, as on the time
     axis). "Use zoom" fills in the range shown on a time plot. Every plot, number and
     export then uses only that part. "Full run" removes it.
  6. Reference overlay: load other runs to compare against, as many as you like (select
     several files at once, or add more later; ✕ removes one, "Remove all" clears them). Each is
     drawn as one line in its own colour (the first grey) through its bin values (its coincident
     events when it has any, otherwise all its events; no uncertainties). On time plots all runs start at 0. Histograms of counts (rate distribution, Δt) are scaled to this run's
     total; the legend shows the factor. The ADC spectrum is in rate, so it is not scaled.
     It uses the same bin width and ADC window, but not the time window.
- **Main screen:** the plot, with zoom, pan, margins, axis options and export. Under it is a
  row of channel buttons for the ten plots (keys 1–0); ⌘-click (Ctrl-click) two channels to
  plot one against the other. The cursor position and the system log are below.
- **Right column:**
  - **Detector:** a holographic detector. While recording, each event draws a muon track
    through it, in the plot's colours: faint light-yellow tracks from all directions for
    single events, bright red tracks from above (cos²θ, like cosmic-ray muons) for coincidences. The directions are for
    show; the detector does not measure them.
    Drag to rotate, scroll to zoom, double-click to stop the turning.
  - **Telemetry:** count rate and coincidence rate (± uncertainty), events, run time, live
    time, deadtime, temperature and pressure.
  - **Run info:** file, origin (SD card or computer), detector name, start and end times
    (computer recordings), duration, number of rows, size and columns.

## Differences from GUI.py

- **Export data:** the table button next to Export (or the D key) saves the numbers behind
  the current plot as tab-separated text: x, then one y column per series (for example
  All Events, Non-Coincident, Coincident). Histograms give bin centres. Fit curves, which
  have their own x values, follow in a separate table after a blank line.
  The file includes the full data, even when the plot is zoomed in.
- **Exports:** besides "as on screen", there is a *Paper* style (white background, print
  colours) for PDF, PNG and SVG. The figure size is set in inches or cm ("Match screen" uses
  the plot's size on screen), and PNGs at 150, 300 or 600 dpi. Text stays 10 pt, as in
  matplotlib, so a smaller figure has relatively larger text. The *LaTeX* font exports in
  Computer Modern (CMU Serif, embedded in the PDF and SVG). These choices are remembered.
  *Plots: All plots* exports every plot the file has data for (skipping, e.g., pressure when
  there is none), all at the same size, font, style and format, as `<name>_<plot>.<format>`, in one
  download, `<name>_Figures.zip`, which opens to the folder `<name>_Figures`;
  each is drawn in full (not zoomed), and the plot on screen is put back afterwards.
  Figures are downloaded to the browser's download folder.
- **Live plot:** while recording, a countdown shows over the plot until 10 s of data are in;
  the plot then starts with 10 s bins and switches to coarser bins (the usual automatic
  choice: the bin button closest to run length / 200) as the run grows. It is redrawn with every event, together with
  the telemetry, whose rates come from the same analysis (so the two always agree). Zooming in
  is kept across redraws. Choosing a bin width yourself turns the
  automatic binning off for that recording. The smallest bin width is 10 s.
- **Plot font:** plots use DejaVu Sans instead of the serif font.

## Changing it

The source is in `source/`. After editing, rebuild with `cd source && npm install && npm run build`.
